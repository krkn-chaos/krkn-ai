import json
import os
import re
import yaml
from collections.abc import Sequence
from typing import Union, List, Dict

from pydantic import ValidationError

from krkn_ai.models.config import ConfigFile, FitnessFunction, ParameterValue
from krkn_ai.models.cluster_components import (
    ClusterComponents,
    Container,
    Node,
    Pod,
)
from krkn_ai.templates.generator import create_krkn_ai_template
from krkn_ai.utils.logger import get_logger

logger = get_logger(__name__)


_PARAM_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def preprocess_param_string(data: str, params: dict) -> str:
    """
    Preprocess the health check url to replace the parameters with the values.
    """
    return _PARAM_RE.sub(lambda m: params.get(m.group(1), m.group(0)), str(data))


def validate_kubeconfig_path(kubeconfig: object, *, source: str | None = None) -> str:
    """Return the expanded path to a single existing kubeconfig file."""
    path = os.path.expanduser(kubeconfig) if isinstance(kubeconfig, str) else ""
    if os.pathsep in path or not os.path.isfile(path):
        label = f"Kubeconfig [{source}]" if source else "Kubeconfig"
        raise ValueError(f"{label} must be a single existing file path.")
    return path


def read_config_from_file(
    file_path: str,
    param: Union[Sequence[str], None] = None,
    kubeconfig: Union[str, None] = None,
) -> ConfigFile:
    """Read config file from local
    Args:
        file_path: Path to config file
        param: Additional parameters for config file in key=value format.
        kubeconfig: Override the configured kubeconfig path. If neither
            is set, use KUBECONFIG.
    Returns:
        ConfigFile: Config file object
    """
    with open(file_path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config is None:
        config = {}

    if not isinstance(config, dict):
        raise ValueError(
            f"Config file {file_path} must be a mapping (dictionary), "
            f"but found {type(config).__name__}."
        )

    source = "--kubeconfig"
    if kubeconfig is None:
        source = "kubeconfig_file_path"
        kubeconfig = config.get(source)
        if kubeconfig in (None, ""):
            source = "KUBECONFIG"
            kubeconfig = os.getenv(source)
    config["kubeconfig_file_path"] = validate_kubeconfig_path(kubeconfig, source=source)
    return parse_config(config, param)


def parse_config(
    config: dict,
    param: Union[Sequence[str], None] = None,
) -> ConfigFile:
    """Resolve runtime parameters and validate an already-loaded configuration."""

    # param refers to Key-value passed with -p flag during krkn-ai test run.
    # Parameters from the config file apply even when no -p is passed.
    existing = config.get("parameters")
    if param or (isinstance(existing, dict) and existing):
        # Apply CLI values before validation, preserving file privacy metadata.
        values = (
            {str(k): v for k, v in existing.items()}
            if isinstance(existing, dict)
            else {}
        )
        for p in param or ():
            if "=" in p:
                key, value = p.split("=", 1)
            else:
                key, value = p, ""
            previous = values.get(key)
            values[key] = (
                {**previous, "value": value} if isinstance(previous, dict) else value
            )

        params = {}
        for k, v in values.items():
            if v is None:
                raise ValueError(f"Parameter '{k}' in the config file has no value")
            if isinstance(v, dict):
                pv = ParameterValue.model_validate(v)
                # __ keys are private, as they are for -p
                pv.is_private = pv.is_private or k.startswith("__")
                params[k] = pv
            else:
                params[k] = ParameterValue.from_cli(k, str(v))

        raw = {k: v.value for k, v in params.items()}

        # Replace parameter in health check url string
        # Leave malformed sections untouched so pydantic reports them by field.
        health_checks = config.get("health_checks")
        applications = (
            health_checks.get("applications")
            if isinstance(health_checks, dict)
            else None
        )
        for app in applications if isinstance(applications, list) else []:
            if isinstance(app, dict) and "url" in app:
                app["url"] = preprocess_param_string(app["url"], raw)

        # Replace parameters in elastic configuration without forcing optional keys.
        # Boolean fields are left to pydantic, so an invalid value fails validation.
        if isinstance(config.get("elastic"), dict):
            for key, value in config["elastic"].items():
                if isinstance(value, str):
                    config["elastic"][key] = preprocess_param_string(value, raw)

        config["parameters"] = params

    return ConfigFile.model_validate(config)


def env_is_truthy(var: str) -> bool:
    """
    Checks whether a environment variable is set to truthy value.
    """
    value = os.getenv(var, "false")
    return is_truthy(value)


def is_truthy(value: Union[str, bool, int]) -> bool:
    """
    Checks whether a value is set to truthy value.
    """
    value = str(value).lower().strip()
    return value in ["yes", "y", "true", "1"]


def save_data_to_file(data: Union[Dict, List], file_path: str):
    format = file_path.split(".")[-1]
    if format == "yaml":
        with open(file_path, "w") as f:
            yaml.dump(data, f)
    elif format == "json":
        with open(file_path, "w") as f:
            json.dump(data, f, indent=4)
    else:
        raise ValueError(f"Unsupported format: {format}")


def _union_by_name(existing: list, discovered: list) -> list:
    """Union two lists by name, keep existing items.

    The user's edits (such as ``disabled``) stay as they are. ``status`` is read
    from the cluster, not edited, so an existing node, pod or container takes
    the status that was just discovered. Otherwise a ``status: false`` written
    by an earlier discovery would stay after the component recovered.
    """
    by_name = {item.name: item for item in existing}
    found = {item.name for item in discovered}
    for name in [n for n, item in by_name.items() if n not in found]:
        if _is_stale_down(by_name[name]):
            del by_name[name]
    for item in discovered:
        current = by_name.get(item.name)
        if current is None:
            by_name[item.name] = item
        elif isinstance(current, (Node, Pod)):
            recovered = isinstance(current, Node) and item.status and not current.status
            current.status = item.status
            if recovered:
                # A node discovered while down was saved with no interfaces and
                # no free cpu or memory, because none are read from a node that
                # is down. Take the fresh values now that it is up.
                current.interfaces = item.interfaces
                current.free_cpu = item.free_cpu
                current.free_mem = item.free_mem
            if isinstance(current, Pod):
                fresh = {c.name: c.status for c in item.containers}
                current.containers = [
                    c
                    for c in current.containers
                    if c.name in fresh or not _is_stale_down(c)
                ]
                for container in current.containers:
                    container.status = fresh.get(container.name, container.status)
    return list(by_name.values())


def _is_stale_down(item) -> bool:
    """Whether a saved item that discovery no longer returns should be dropped.

    An item that was down when it was saved and is now gone, for example a pod
    replaced by a rollout or a node replaced by a new one, would otherwise keep
    its ``status: false`` for good. Its labels are shared with the healthy items
    that replaced it, so it would keep those labels out of every run. Items the
    user edited with ``disabled`` are kept.
    """
    if isinstance(item, Pod):
        if item.disabled or any(c.disabled for c in item.containers):
            return False
        return not item.status or any(not c.status for c in item.containers)
    if isinstance(item, (Node, Container)):
        return not item.disabled and not item.status
    return False


def merge_components(
    existing: ClusterComponents, discovered: ClusterComponents
) -> ClusterComponents:
    """Merge existing and discovered components, preserving edits."""
    namespaces = {ns.name: ns for ns in existing.namespaces}
    for ns in discovered.namespaces:
        current = namespaces.get(ns.name)
        if current is None:
            namespaces[ns.name] = ns
            continue
        current.pods = _union_by_name(current.pods, ns.pods)
        current.services = _union_by_name(current.services, ns.services)
        current.pvcs = _union_by_name(current.pvcs, ns.pvcs)
        current.vmis = _union_by_name(current.vmis, ns.vmis)
    nodes = _union_by_name(existing.nodes, discovered.nodes)
    return ClusterComponents(namespaces=list(namespaces.values()), nodes=nodes)


def _merge_fitness_items(raw: dict, fitness_queries: list = None) -> None:
    """Add newly recommended enabled fitness items, keeping the user's existing ones."""
    ff = raw.get("fitness_function") or {}
    items = ff.get("items") or []
    query = ff.get("query")
    seen = {item.get("query") for item in items}
    new_items = []
    for f in fitness_queries or []:
        if f.get("enabled") and f["query"] not in seen | {query}:
            new_items.append(
                {"query": f["query"], "type": f["type"], "weight": f["weight"]}
            )
            seen.add(f["query"])
    if not new_items:
        # With nothing to add, scoring stays as it is: items next to a query may
        # be left over from an earlier merge or inactive on purpose.
        if query is not None and items:
            logger.warning(
                "fitness_function.query is set, so fitness_function.items are "
                "not scored. Remove query to score them."
            )
        return
    # query wins over items at run time, so it moves to items for them to count
    if query is not None:
        query_type = ff.pop("type", "point")
        for item in items:
            if item.get("query") == query:
                item["type"] = query_type
                break
        else:
            items.append({"query": query, "type": query_type, "weight": 1.0})
        del ff["query"]
        logger.warning(
            "Moved fitness_function.query into fitness_function.items so that "
            "all of them are scored."
        )
    ff["items"] = items + new_items
    raw["fitness_function"] = ff


def _build_merged_config(
    output: str,
    discovered: ClusterComponents,
    fitness_queries: list = None,
    scenario_enables: dict | None = None,
) -> Union[str, None]:
    """Merge discovered components into the existing config, keeping the user's
    edits."""
    # Only the sections merge writes into are validated: other values may
    # hold $PARAM placeholders that are only filled in with -p at run time.
    try:
        with open(output, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict) or "cluster_components" not in raw:
            raise ValueError("no cluster_components section")
        existing = ClusterComponents.model_validate(raw["cluster_components"])
        FitnessFunction.model_validate(raw.get("fitness_function"))
    except (yaml.YAMLError, ValueError, ValidationError) as e:
        logger.warning(
            "Could not read existing config %s (%s); leaving file unchanged.",
            output,
            e,
        )
        return None
    # edit the raw file so user fields aren't dropped on a model dump
    merged = merge_components(existing, discovered)
    raw["cluster_components"] = merged.model_dump(
        mode="json", warnings="none", exclude_defaults=True
    )
    _merge_fitness_items(raw, fitness_queries)
    if scenario_enables is not None and isinstance(raw.get("scenario"), dict):
        for name, eligible in scenario_enables.items():
            if not eligible:
                for key in (name, name.replace("_", "-")):
                    block = raw["scenario"].get(key)
                    if isinstance(block, dict):
                        block["enable"] = False
    return yaml.safe_dump(
        raw, default_flow_style=False, sort_keys=False, allow_unicode=True
    )


def _write_fresh(
    output: str,
    components: ClusterComponents,
    kubeconfig: str,
    scenario_enables: dict = None,
    fitness_queries: list = None,
    health_checks: list = None,
    genetic: dict = None,
):
    """Write fresh config from discovered components."""
    data = components.model_dump(mode="json", warnings="none", exclude_defaults=True)
    template = create_krkn_ai_template(
        kubeconfig,
        data,
        scenario_enables,
        health_checks=health_checks,
        fitness_queries=fitness_queries,
        genetic=genetic,
    )
    with open(output, "w", encoding="utf-8") as f:
        f.write(template)
    logger.info("Saved component configuration to %s", output)


def save_discovery(
    output: str,
    strategy: str,
    components: ClusterComponents,
    kubeconfig: str,
    scenario_enables: dict = None,
    fitness_queries: list = None,
    health_checks: list = None,
    genetic: dict = None,
):
    """Save discovered components per strategy: skip (do nothing), overwrite (replace), or merge (add new)."""
    strategy = strategy.lower()
    exists = os.path.exists(output)

    if exists and strategy == "skip":
        logger.warning(
            "%s already exists; skipping write "
            "(use --save-strategy overwrite or merge to change this).",
            output,
        )
        return

    if exists and strategy == "merge":
        text = _build_merged_config(
            output, components, fitness_queries, scenario_enables
        )
        if text is None:
            return
        with open(output, "w", encoding="utf-8") as f:
            f.write(text)
        logger.info("Merged discovered components into %s", output)
        return

    if exists and strategy == "overwrite":
        logger.warning("Overwriting existing %s", output)

    _write_fresh(
        output,
        components,
        kubeconfig,
        scenario_enables,
        fitness_queries,
        health_checks,
        genetic,
    )
