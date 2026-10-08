import os
import sys
import uuid
import json
import tempfile
import yaml
from contextlib import nullcontext
from kubernetes.client.rest import ApiException
from urllib3.exceptions import MaxRetryError
from krkn_ai.constants import STATUS_CANCELLED, STATUS_STARTED, STATUS_FAILED

import click
from pydantic import ValidationError
from krkn_ai.utils.logger import init_logger, get_logger

from krkn_ai.algorithm.genetic import GeneticAlgorithm
from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.config import AlgorithmType, ConfigFile, GeneticAlgorithmConfig
from krkn_ai.dashboard.manager import DashboardManager
from krkn_ai.models.custom_errors import (
    FitnessFunctionCalculationError,
    MissingScenarioError,
    PrometheusConnectionError,
    UniqueScenariosError,
)
from krkn_ai.utils.fs import read_config_from_file, save_discovery
from krkn_ai.utils.prometheus import create_prometheus_client
from krkn_ai.utils.mock import enable_dry_run
from krkn_ai.utils.catalog import recommend_fitness_queries
from krkn_ai.utils.ga_sizing import recommend_genetic_params
from krkn_ai.utils.weight_learning import load_learned_weights
from krkn_ai.templates.generator import create_krkn_ai_template
from krkn_ai.cluster import ClusterManager
from krkn_ai.models.scenario.factory import ScenarioFactory
from krkn_ai.image_requirements import filter_discovery_scenarios
from krkn_ai.registry import RegistryContext, registry_context_from_sources
from krkn_ai.chaos_engines.cancellation import (
    cancellation_requested,
    handle_cancellation_signals,
)
from krkn_ai.utils.atomic import atomic_write_text
from krkn_ai.chaos_engines.operator_runner import OperatorInfrastructureError


class DiscoveryError(RuntimeError):
    """Raised when cluster discovery cannot produce a configuration."""


@click.group(context_settings={"show_default": True})
def main():
    pass


@main.command(help="Run Krkn-AI tests")
@click.option(
    "--kubeconfig",
    "-k",
    help="Path to cluster kubeconfig file. Setting this will override value in config file.",
    envvar="KUBECONFIG",
)
@click.option("--config", "-c", help="Path to krkn-ai config file.")
@click.option("--output", "-o", help="Directory to save results.", default="./")
@click.option(
    "--format",
    "-f",
    help="Format of the output file.",
    type=click.Choice(["json", "yaml"], case_sensitive=False),
    default="yaml",
)
@click.option(
    "--runner-type",
    "-r",
    type=click.Choice(["krknctl", "krknhub", "operator"], case_sensitive=False),
    help="Type of chaos engine to use.",
    default=None,
)
@click.option(
    "--param",
    "-p",
    multiple=True,
    help="Additional parameters for config file in key=value format.",
)
@click.option(
    "--seed",
    "-s",
    type=int,
    help="Random seed for reproducible runs. Overrides seed in config file.",
    default=None,
)
@click.option("-v", "--verbose", count=True, help="Increase verbosity of output.")
@click.option(
    "--monitoring",
    "-m",
    is_flag=True,
    help="Launch live monitoring dashboard in the background.",
)
@click.option(
    "--port",
    type=int,
    help="Port to run Streamlit server on when monitoring is enabled.",
    default=8501,
)
@click.option(
    "--allow-dangerous-scenarios",
    is_flag=True,
    help="Allow scenarios with a cluster-critical blast radius (e.g. service disruption).",
)
@click.option(
    "--run-uuid",
    type=click.UUID,
    default=None,
    help="Run UUID used for the output directory name.",
)
@click.option(
    "--operator-registry-name",
    default=None,
    help="Managed private registry name (operator runner only).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help=(
        "Validate the config and simulate the whole run with the cluster, "
        "Prometheus and chaos execution mocked. No scenario is executed and "
        "nothing is written to the output directory."
    ),
)
@click.pass_context
def run(
    ctx,
    kubeconfig: str,
    config: str,
    output: str = "./",
    format: str = "yaml",
    runner_type: str = None,
    param: tuple[str, ...] = (),
    seed: int = None,
    verbose: int = 0,  # Default to INFO level
    monitoring: bool = False,
    port: int = 8501,
    allow_dangerous_scenarios: bool = False,
    run_uuid: uuid.UUID = None,
    operator_registry_name: str = None,
    dry_run: bool = False,
):
    if dry_run:
        enable_dry_run()

    run_uuid_str = str(run_uuid) if run_uuid is not None else str(uuid.uuid4())
    new_output_path = os.path.join(output, run_uuid_str)
    # A dry run logs to the console only, so --output stays untouched.
    init_logger(None if dry_run else new_output_path, verbose >= 2)
    logger = get_logger(__name__)

    if dry_run:
        logger.info(
            "Dry run: cluster, Prometheus and chaos execution are mocked. "
            "No scenario is executed and nothing is written to '%s'.",
            output,
        )
    else:
        logger.info("Krkn-AI run UUID: %s", run_uuid_str)

    if config == "" or config is None:
        logger.error("Config file invalid.")
        sys.exit(1)
    if not os.path.exists(config):
        logger.error("Config file not found.")
        sys.exit(1)
    if kubeconfig and not os.path.exists(kubeconfig):
        # read_config_from_file() keeps the config's own path when the
        # override is missing; say so instead of switching files silently.
        logger.warning(
            "Kubeconfig '%s' not found, using 'kubeconfig_file_path' from the config file.",
            kubeconfig,
        )

    parsed_config = _load_config_or_exit(config, param, kubeconfig, logger)
    logger.info("Initialized config: %s", config)

    # Override seed from CLI if provided
    if seed is not None:
        parsed_config.seed = seed

    # CLI flag overrides config file (flag is additive, never disables)
    if allow_dangerous_scenarios:
        parsed_config.allow_dangerous_scenarios = True

    # Convert user-friendly string to enum if provided
    enum_runner_type = None
    if runner_type:
        if runner_type.lower() == "krknctl":
            enum_runner_type = KrknRunnerType.CLI_RUNNER
        elif runner_type.lower() == "krknhub":
            enum_runner_type = KrknRunnerType.HUB_RUNNER
        elif runner_type.lower() == "operator":
            enum_runner_type = KrknRunnerType.OPERATOR_RUNNER

    try:
        registry_context = registry_context_from_sources(operator_registry_name)
        if (
            registry_context is not None
            and enum_runner_type != KrknRunnerType.OPERATOR_RUNNER
        ):
            raise ValueError(
                "managed private registries require --runner-type operator"
            )
    except ValueError as error:
        logger.error("%s", error)
        sys.exit(1)
    if dry_run:
        _apply_dry_run_overrides(parsed_config, monitoring, logger)
        monitoring = False

    # Mock results go to a scratch directory that is removed afterwards. The
    # dashboard never starts in a dry run, so it can keep the real path.
    output_scope = (
        tempfile.TemporaryDirectory(prefix="krkn-ai-dry-run-")
        if dry_run
        else nullcontext(new_output_path)
    )
    dashboard = DashboardManager(new_output_path, port) if monitoring else nullcontext()

    with output_scope as run_output_path, handle_cancellation_signals(), dashboard:
        if (
            monitoring
            and isinstance(dashboard, DashboardManager)
            and not dashboard.is_running
        ):
            logger.warning(
                "Dashboard did not start. Continuing run without monitoring."
            )

        run_success = False
        engine = None
        try:
            os.makedirs(run_output_path, exist_ok=True)
            with open(os.path.join(run_output_path, "results.json"), "w") as f:
                json.dump({"status": STATUS_STARTED}, f)

            # Dispatch to the selected algorithm engine
            if parsed_config.algorithm == AlgorithmType.genetic:
                engine = GeneticAlgorithm(
                    run_uuid=run_uuid_str,
                    config=parsed_config,
                    output_dir=run_output_path,
                    format=format,
                    runner_type=enum_runner_type,
                    registry_context=registry_context,
                )
            else:
                logger.error("Unknown algorithm type: %s", parsed_config.algorithm)
                sys.exit(1)

            engine.start_cancellation_monitor()
            try:
                engine.simulate()
                if cancellation_requested() and not engine.cancelled:
                    engine.mark_cancelled(engine.current_generation)

                engine.save()
            finally:
                engine.stop_cancellation_monitor()
            if cancellation_requested() and not engine.cancelled:
                engine.mark_cancelled(engine.current_generation)
                engine.save()
            run_success = True
            if dry_run:
                _log_dry_run_summary(config, parsed_config, engine, logger)
        except (
            MissingScenarioError,
            PrometheusConnectionError,
            UniqueScenariosError,
        ) as e:
            logger.error("%s", e)
            sys.exit(1)
        except OperatorInfrastructureError as e:
            logger.error("%s", e)
            if engine is not None:
                try:
                    engine.save()
                except Exception:
                    logger.exception("Failed to save reports after operator failure")
            sys.exit(1)
        except FitnessFunctionCalculationError as e:
            logger.error("Unable to calculate fitness function score: %s", e)
            sys.exit(1)
        except Exception as e:
            logger.exception("Something went wrong: %s", e)
            sys.exit(1)
        finally:
            if not run_success:
                try:
                    results_path = os.path.join(run_output_path, "results.json")
                    cancelled = engine is not None and engine.cancelled
                    if (
                        cancellation_requested()
                        and engine is not None
                        and not cancelled
                    ):
                        engine.mark_cancelled(engine.current_generation)
                        cancelled = True
                    try:
                        with open(results_path, encoding="utf-8") as result_file:
                            summary = json.load(result_file)
                    except (OSError, json.JSONDecodeError):
                        summary = {}
                    summary["status"] = STATUS_CANCELLED if cancelled else STATUS_FAILED
                    atomic_write_text(results_path, json.dumps(summary))
                except Exception as e:
                    logger.exception("Failed to write results.json: %s", e)
            if not dry_run:
                logger.info(
                    "Check run.log file in '%s' for more details.", run_output_path
                )
                logger.info(
                    "To inspect results interactively, run:\n\n  krkn_ai monitor -o %s\n",
                    run_output_path,
                )


def _format_validation_error(error: ValidationError) -> str:
    """Render a pydantic ValidationError as one line per failing field."""
    lines = []
    for error_detail in error.errors():
        field_path = (
            ".".join(str(part) for part in error_detail.get("loc", ())) or "<root>"
        )
        lines.append(f"  {field_path}: {error_detail.get('msg')}")
    return "\n".join(lines)


def _load_config_or_exit(
    config: str, param: tuple[str, ...], kubeconfig: str, logger
) -> ConfigFile:
    """Parse the config file, logging one actionable error per failure class."""
    try:
        return read_config_from_file(config, param, kubeconfig)
    except yaml.YAMLError as err:
        logger.error("Config file is not valid YAML: %s", err)
    except OSError as err:
        logger.error("Unable to read config file: %s", err)
    except KeyError as err:
        logger.error("Unable to parse config file due to missing key: %s", err)
    except ValidationError as err:
        logger.error(
            "Unable to parse config file, %d validation error(s):\n%s",
            err.error_count(),
            _format_validation_error(err),
        )
    except ValueError as err:
        logger.error("Unable to parse config file: %s", err)
    sys.exit(1)


def _apply_dry_run_overrides(parsed_config: ConfigFile, monitoring: bool, logger):
    """Drop the parts of a run that leave the process or need real time."""
    if monitoring:
        logger.info("Dry run: the monitoring dashboard is not started.")
    if parsed_config.elastic is not None:
        parsed_config.elastic = None
        logger.info("Dry run: Elasticsearch indexing is disabled.")
    genetic = parsed_config.genetic
    if genetic.duration is not None:
        # Mock scenarios finish instantly, so a wall-clock limit would spin
        # through thousands of generations; stop on a generation count instead.
        genetic.duration = None
        if genetic.generations is None:
            genetic.generations = GeneticAlgorithmConfig.model_fields[
                "generations"
            ].default
        logger.info(
            "Dry run: ignoring 'duration' and simulating %d generations instead.",
            genetic.generations,
        )


def _log_dry_run_summary(
    config_path: str, parsed_config: ConfigFile, engine: GeneticAlgorithm, logger
):
    valid_scenarios = ", ".join(name for name, _ in engine.valid_scenarios)
    logger.info(
        "Dry run complete: config '%s' is valid.\n"
        "  Scenarios: %s\n"
        "  Simulated %d generation(s) with population size %d (%d unique scenarios).\n"
        "  No chaos was executed and the mock results were discarded.",
        config_path,
        valid_scenarios,
        engine.completed_generations,
        parsed_config.genetic.population_size,
        len(engine.seen_population),
    )


@main.command(help="Monitor results from previous completed runs")
@click.option("--output", "-o", help="Directory where results are saved.", default="./")
@click.option("--port", "-p", help="Port to run Streamlit server on.", default=8501)
@click.pass_context
def monitor(ctx, output: str, port: int):
    init_logger(None, False)
    logger = get_logger(__name__)
    logger.info(
        "Starting monitoring dashboard on port %s for output directory: %s",
        port,
        output,
    )

    with DashboardManager(output, port) as dashboard:
        if not dashboard.is_running:
            logger.error("Unable to start dashboard monitor.")
            sys.exit(1)
        try:
            dashboard.wait()
        except KeyboardInterrupt:
            logger.info("Monitoring dashboard stopped.")


@main.command(help="Discover components for Krkn-AI tests")
@click.option(
    "--kubeconfig",
    "-k",
    help="Path to cluster kubeconfig file.",
    envvar="KUBECONFIG",
)
@click.option(
    "--output", "-o", help="Path to save config file.", default="./krkn-ai.yaml"
)
@click.option(
    "--namespace",
    "-n",
    help="Namespace(s) to discover components in. Supports Regex and comma separated values.",
    default=".*",
)
@click.option(
    "--pod-label",
    "-pl",
    help="Pod Label Keys(s) to filter. Supports Regex and comma separated values.",
    default=".*",
    required=False,
)
@click.option(
    "--node-label",
    "-nl",
    help="Node Label Keys(s) to filter. Supports Regex and comma separated values.",
    default=".*",
    required=False,
)
@click.option("-v", "--verbose", count=True, help="Increase verbosity of output.")
@click.option(
    "--skip-pod-name",
    help="Pod name to skip. Supports comma separated values with regex.",
    default=None,
    required=False,
)
@click.option(
    "--save-strategy",
    "-S",
    type=click.Choice(["skip", "overwrite", "merge"], case_sensitive=False),
    default="skip",
    help="How to save: skip, overwrite (replace), or merge (add new components, keep your edits). Note: merge does not preserve comments.",
)
@click.option(
    "--learned-weights",
    help="Path to a learned_weights.json from a previous run, to prioritize fitness queries.",
    default=None,
)
@click.option(
    "--operator-registry-name",
    default=None,
    help="Managed private registry name for image-aware discovery.",
)
@click.pass_context
def discover(
    ctx,
    kubeconfig: str,
    output: str = "./krkn-ai.yaml",
    namespace: str = ".*",
    pod_label: str = ".*",
    node_label: str = ".*",
    verbose: int = 0,
    skip_pod_name: str = None,
    save_strategy: str = "skip",
    learned_weights: str = None,
    operator_registry_name: str = None,
):
    init_logger(None, verbose >= 2)
    logger = get_logger(__name__)
    fresh_write = not os.path.exists(output) or save_strategy.lower() == "overwrite"
    try:
        registry_context = registry_context_from_sources(operator_registry_name)
        (
            cluster_components,
            scenario_enables,
            fitness_queries,
            health_checks,
            genetic,
        ) = _discover_data(
            kubeconfig,
            namespace,
            pod_label,
            node_label,
            skip_pod_name,
            fresh_write=fresh_write,
            recommend_fitness=fresh_write or save_strategy.lower() == "merge",
            strict_prometheus=False,
            learned_weights=learned_weights,
            registry_context=registry_context,
        )
    except (DiscoveryError, ValueError) as error:
        logger.error("%s", error)
        sys.exit(1)
    save_discovery(
        output,
        save_strategy,
        cluster_components,
        kubeconfig,
        scenario_enables=scenario_enables,
        fitness_queries=fitness_queries,
        health_checks=health_checks,
        genetic=genetic,
    )


def _discover_data(
    kubeconfig: str,
    namespace: str,
    pod_label: str,
    node_label: str,
    skip_pod_name: str | None,
    *,
    fresh_write: bool,
    recommend_fitness: bool,
    strict_prometheus: bool,
    learned_weights: str | None,
    warnings: list[str] | None = None,
    registry_context: RegistryContext | None = None,
):
    if not kubeconfig or not os.path.exists(kubeconfig):
        raise DiscoveryError("Kubeconfig file not found.")

    try:
        cluster_manager = ClusterManager(kubeconfig)
        cluster_components = cluster_manager.discover_components(
            namespace_pattern=namespace,
            pod_label_pattern=pod_label,
            node_label_pattern=node_label,
            skip_pod_name=skip_pod_name,
        )
    except ApiException as error:
        raise DiscoveryError(f"Kubernetes API error: {error}") from error
    except MaxRetryError as error:
        raise DiscoveryError(
            f"Failed to connect to Kubernetes cluster: {error}"
        ) from error
    except Exception as error:
        raise DiscoveryError(
            f"An unexpected error occurred during discovery: {error}"
        ) from error

    scenario_enables = (
        ScenarioFactory.recommend_enabled_scenarios(cluster_components, kubeconfig)
        if fresh_write or registry_context is not None
        else None
    )
    if registry_context is not None and scenario_enables is not None:
        try:
            scenario_enables, image_warnings = filter_discovery_scenarios(
                scenario_enables,
                registry_context,
            )
        except ValueError as error:
            raise DiscoveryError(str(error)) from error
        for message in image_warnings:
            get_logger(__name__).warning(message)
            if warnings is not None:
                warnings.append(message)
    health_checks = (
        cluster_manager.recommend_health_checks(cluster_components)
        if fresh_write
        else None
    )
    genetic = (
        recommend_genetic_params(cluster_components, kubeconfig)
        if fresh_write
        else None
    )
    fitness_queries = None
    if recommend_fitness:
        try:
            prom_client = create_prometheus_client(kubeconfig, discovery_timeout=30)
            fitness_queries = recommend_fitness_queries(
                cluster_components,
                prom_client,
                load_learned_weights(learned_weights),
            )
        except PrometheusConnectionError:
            if strict_prometheus:
                raise
            message = "Prometheus unavailable; generated configuration omits fitness recommendations."
            get_logger(__name__).info(message)
            if warnings is not None:
                warnings.append(message)
        except Exception as error:
            get_logger(__name__).warning(
                "Fitness query recommendation failed: %s", error
            )
    return (
        cluster_components,
        scenario_enables,
        fitness_queries,
        health_checks,
        genetic,
    )


def discover_config(
    kubeconfig: str,
    *,
    namespace: str = ".*",
    pod_label: str = ".*",
    node_label: str = ".*",
    skip_pod_name: str | None = None,
    rendered_kubeconfig: str | None = None,
    warnings: list[str] | None = None,
    registry_context: RegistryContext | None = None,
) -> str:
    """Discover a fresh configuration without writing it to disk."""
    (
        cluster_components,
        scenario_enables,
        fitness_queries,
        health_checks,
        genetic,
    ) = _discover_data(
        kubeconfig,
        namespace,
        pod_label,
        node_label,
        skip_pod_name,
        fresh_write=True,
        recommend_fitness=True,
        strict_prometheus=False,
        learned_weights=None,
        warnings=warnings,
        registry_context=registry_context,
    )
    return create_krkn_ai_template(
        rendered_kubeconfig or kubeconfig,
        cluster_components.model_dump(
            mode="json", warnings="none", exclude_defaults=True
        ),
        scenario_enables,
        health_checks=health_checks,
        fitness_queries=fitness_queries,
        genetic=genetic,
    )
