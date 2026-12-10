import os
import shlex

from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.config import ConfigFile
from krkn_ai.models.scenario.base import Scenario

PODMAN_TEMPLATE = 'podman run -e PUBLISH_KRAKEN_STATUS="False" -e TELEMETRY_PROMETHEUS_BACKUP="False" -e WAIT_DURATION={wait_duration} {scenario_args}'

PODMAN_ES_TEMPLATE = ' -e ENABLE_ES="True" -e ES_SERVER={server} -e ES_PORT={port} -e ES_USERNAME={username} -e ES_PASSWORD={password} -e ES_VERIFY_CERTS={verify_certs}'

KRKNCTL_TEMPLATE = "krknctl run {name} --telemetry-prometheus-backup False --wait-duration {wait_duration} --kubeconfig {kubeconfig} {scenario_args}"

KRKNCTL_ES_TEMPLATE = " --enable-es True --es-server {server} --es-port {port} --es-username {username} --es-password {password} --es-verify-certs {verify_certs}"


def _format_scenario_parameters(scenario: Scenario, runner_type: KrknRunnerType) -> str:
    """Serialize scenario arguments for run_shell()'s shlex.split()."""
    is_hub = runner_type == KrknRunnerType.HUB_RUNNER
    args: list[str] = []
    for parameter in scenario.parameters:
        param_name = parameter.get_name(return_krknhub_name=is_hub)
        param_value = str(parameter.get_value(return_krknhub_name=is_hub))
        if is_hub:
            args.extend(("-e", f"{param_name}={param_value}"))
        elif runner_type == KrknRunnerType.CLI_RUNNER:
            args.extend((f"--{param_name}", param_value))
    return shlex.join(args)


def build_scenario_commands(
    scenario: Scenario, config: ConfigFile, runner_type: KrknRunnerType
) -> tuple[str, str]:
    """Return the execution command and its Elasticsearch-free report variant."""
    if runner_type not in (KrknRunnerType.HUB_RUNNER, KrknRunnerType.CLI_RUNNER):
        raise Exception("Unsupported runner type")

    scenario_args = _format_scenario_parameters(scenario, runner_type)
    if runner_type == KrknRunnerType.HUB_RUNNER:
        command = PODMAN_TEMPLATE.format(
            wait_duration=scenario.scenario_wait_duration(config.wait_duration),
            scenario_args=scenario_args,
        )
        # Resolve symlinks before collapsing '..' to mount the file we validated.
        kubeconfig = os.path.realpath(config.kubeconfig_file_path)
        if ":" in kubeconfig:
            raise ValueError("Podman cannot mount a kubeconfig path containing ':'.")
        suffix = (
            f" --net=host -v {shlex.quote(kubeconfig)}:/home/krkn/.kube/config:Z "
            f"{scenario.krknhub_image}"
        )
        es_template = PODMAN_ES_TEMPLATE
    elif runner_type == KrknRunnerType.CLI_RUNNER:
        command = KRKNCTL_TEMPLATE.format(
            wait_duration=scenario.scenario_wait_duration(config.wait_duration),
            scenario_args=scenario_args,
            kubeconfig=shlex.quote(config.kubeconfig_file_path),
            name=scenario.krknctl_name,
        )
        suffix = ""
        es_template = KRKNCTL_ES_TEMPLATE

    reported_command = command + suffix
    elastic = config.elastic
    if elastic is None or not elastic.enable:
        return reported_command, reported_command

    # Quote each value for run_shell()'s shlex.split().
    es_args = es_template.format(
        server=shlex.quote(str(elastic.server)),
        port=shlex.quote(str(elastic.port)),
        username=shlex.quote(elastic.username),
        password=shlex.quote(elastic.password),
        verify_certs=shlex.quote(str(elastic.verify_certs)),
    )
    return command + es_args + suffix, reported_command
