import json
import os
import shlex
import tempfile

from krkn_ai.models.scenario.base import (
    BaseScenario,
    CompositeDependency,
    CompositeScenario,
    Scenario,
)
from krkn_ai.models.scenario.factory import ScenarioFactory
from krkn_ai.utils.logger import get_logger

logger = get_logger(__name__)

KRKNCTL_GRAPH_RUN_TEMPLATE = "krknctl graph run {path} --kubeconfig {kubeconfig}"


def build_graph_command(
    scenario: CompositeScenario, kubeconfig_path: str, output_dir: str
) -> str:
    graph_json_directory = os.path.join(output_dir, "graphs")
    os.makedirs(graph_json_directory, exist_ok=True)

    scenario_json = _expand_composite_json(scenario)
    with tempfile.NamedTemporaryFile(
        suffix=".json",
        dir=graph_json_directory,
        delete=False,
        mode="w",
        encoding="utf-8",
    ) as f:
        json_file = f.name
        json.dump(scenario_json, f, ensure_ascii=False, indent=4)
    logger.info("Created scenario json in path: %s", json_file)

    command = KRKNCTL_GRAPH_RUN_TEMPLATE.format(
        path=shlex.quote(json_file),
        kubeconfig=shlex.quote(kubeconfig_path),
    )
    return command


def _expand_composite_json(
    scenario: CompositeScenario, root: str = "root", depends_on: str = None
):
    """Expand a CompositeScenario tree into a krknctl graph dict."""
    result, _ = _expand_composite_node(scenario, root=root, depends_on=depends_on)
    return result


def _expand_composite_node(
    scenario: BaseScenario,
    root: str = "root",
    depends_on: str | None = None,
) -> tuple[dict, str]:
    """Return (graph_dict, terminal_node_id) for a Scenario or CompositeScenario."""
    # krknctl puts these keys in container names, which only allow [a-zA-Z0-9_.-]
    if not isinstance(scenario, CompositeScenario):
        if not isinstance(scenario, Scenario):
            raise TypeError(f"Unsupported scenario type: {type(scenario).__name__}")
        return {root: _generate_scenario_json(scenario, depends_on=depends_on)}, root

    key_root = root
    key_a = root + "l"
    key_b = root + "r"

    if scenario.dependency == CompositeDependency.A_ON_B:
        graph_b, b_terminal = _expand_composite_node(
            scenario.scenario_b, root=key_b, depends_on=depends_on
        )
        graph_a, a_terminal = _expand_composite_node(
            scenario.scenario_a, root=key_a, depends_on=b_terminal
        )
        return {**graph_b, **graph_a}, a_terminal

    if scenario.dependency == CompositeDependency.B_ON_A:
        graph_a, a_terminal = _expand_composite_node(
            scenario.scenario_a, root=key_a, depends_on=depends_on
        )
        graph_b, b_terminal = _expand_composite_node(
            scenario.scenario_b, root=key_b, depends_on=a_terminal
        )
        return {**graph_a, **graph_b}, b_terminal

    result = {
        key_root: _generate_scenario_json(
            ScenarioFactory.create_dummy_scenario(), depends_on=depends_on
        )
    }
    graph_a, _ = _expand_composite_node(
        scenario.scenario_a, root=key_a, depends_on=key_root
    )
    graph_b, _ = _expand_composite_node(
        scenario.scenario_b, root=key_b, depends_on=key_root
    )
    result.update(graph_a)
    result.update(graph_b)
    return result, key_root


def _generate_scenario_json(scenario: Scenario, depends_on: str = None):
    env = {
        param.get_name(return_krknhub_name=True): str(
            param.get_value(return_krknhub_name=True)
        )
        for param in scenario.parameters
    }
    result = {
        "image": scenario.krknhub_image,
        "name": scenario.krknctl_name,
        "env": env,
    }
    if depends_on is not None:
        result["depends_on"] = depends_on
    return result
