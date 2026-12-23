"""Tests for krkn_ai.chaos_engines.composite"""

import json
import os
import re
import shlex

import pytest

from krkn_ai.chaos_engines.composite import build_graph_command
from krkn_ai.models.cluster_components import ClusterComponents
from krkn_ai.models.scenario.base import CompositeDependency, CompositeScenario
from krkn_ai.models.scenario.scenario_dummy import DummyScenario

# krknctl names a node's container krknctl-<node id>-<n>. Docker rejects any
# other name: "Invalid container name, only [a-zA-Z0-9][a-zA-Z0-9_.-] are allowed"
CONTAINER_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")


def _dummy():
    return DummyScenario(cluster_components=ClusterComponents())


def _composite(dependency, a=None, b=None):
    return CompositeScenario(
        scenario_a=a or _dummy(), scenario_b=b or _dummy(), dependency=dependency
    )


def _graph(scenario, output_dir):
    command = build_graph_command(scenario, "/tmp/kubeconfig", str(output_dir))
    graph_dir = os.path.join(str(output_dir), "graphs")
    path = next(os.path.join(graph_dir, name) for name in os.listdir(graph_dir))
    assert path in command
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_graph_command_preserves_paths_with_spaces(tmp_path):
    kubeconfig = str(tmp_path / "team config.yaml")
    scenario = _composite(CompositeDependency.NONE)
    command = build_graph_command(scenario, kubeconfig, str(tmp_path / "graph output"))
    argv = shlex.split(command)

    assert os.path.isfile(argv[3])
    assert argv[4:] == ["--kubeconfig", kubeconfig]


@pytest.mark.parametrize(
    "scenario",
    [
        _composite(dependency)
        for dependency in (
            CompositeDependency.NONE,
            CompositeDependency.A_ON_B,
            CompositeDependency.B_ON_A,
        )
    ]
    + [
        _composite(
            CompositeDependency.NONE,
            a=_composite(CompositeDependency.A_ON_B),
            b=_composite(
                CompositeDependency.NONE, a=_composite(CompositeDependency.B_ON_A)
            ),
        )
    ],
    ids=["none", "a_on_b", "b_on_a", "nested"],
)
class TestGraphNodeIds:
    def test_node_ids_are_valid_in_a_container_name(self, scenario, tmp_path):
        graph = _graph(scenario, tmp_path)
        assert graph
        for node_id in graph:
            assert CONTAINER_NAME_RE.match(f"krknctl-{node_id}-123"), node_id

    def test_depends_on_refers_to_a_node_in_the_graph(self, scenario, tmp_path):
        graph = _graph(scenario, tmp_path)
        for node in graph.values():
            if node.get("depends_on") is not None:
                assert node["depends_on"] in graph


@pytest.mark.parametrize(
    "parent_dep",
    [
        CompositeDependency.NONE,
        CompositeDependency.A_ON_B,
        CompositeDependency.B_ON_A,
    ],
)
@pytest.mark.parametrize(
    "child_dep",
    [
        CompositeDependency.NONE,
        CompositeDependency.A_ON_B,
        CompositeDependency.B_ON_A,
    ],
)
@pytest.mark.parametrize("nest_side", ["a", "b", "both"])
def test_nested_composite_graphs_are_acyclic_with_valid_dependencies(
    parent_dep, child_dep, nest_side, tmp_path
):
    """Nested composites with any dependency combination must form a valid DAG."""
    child_a = _composite(child_dep) if nest_side in ("a", "both") else _dummy()
    child_b = _composite(child_dep) if nest_side in ("b", "both") else _dummy()
    scenario = _composite(parent_dep, a=child_a, b=child_b)

    graph = _graph(scenario, tmp_path)
    assert graph

    for node_id, node in graph.items():
        assert CONTAINER_NAME_RE.match(f"krknctl-{node_id}-123"), node_id
        dep = node.get("depends_on")
        if dep is not None:
            assert dep != node_id, f"self-dependency on {node_id}"
            assert dep in graph, f"dangling dependency {dep} on {node_id}"

    # Verify the graph has no cycles via ancestor walk.
    for node_id in graph:
        seen = set()
        curr = node_id
        while curr is not None:
            assert curr not in seen, f"cycle detected involving {curr}"
            seen.add(curr)
            curr = graph[curr].get("depends_on")


def test_b_on_a_nested_composite_execution_order(tmp_path):
    """In B_ON_A, B must depend on A's terminal node rather than itself."""
    scenario = _composite(
        CompositeDependency.B_ON_A,
        a=_composite(CompositeDependency.B_ON_A),
        b=_composite(CompositeDependency.NONE),
    )
    graph = _graph(scenario, tmp_path)

    # A is B_ON_A: rootll runs first, then rootlr (terminal of A)
    assert graph["rootll"].get("depends_on") is None
    assert graph["rootlr"]["depends_on"] == "rootll"
    # B's entry (rootr) must wait for A's terminal (rootlr), not itself
    assert graph["rootr"]["depends_on"] == "rootlr"
    assert graph["rootrl"]["depends_on"] == "rootr"
    assert graph["rootrr"]["depends_on"] == "rootr"
