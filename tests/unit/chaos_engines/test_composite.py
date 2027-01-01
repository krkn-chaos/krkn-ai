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


def _graph(scenario, output_dir, wait_duration=0):
    command = build_graph_command(
        scenario, "/tmp/kubeconfig", str(output_dir), wait_duration=wait_duration
    )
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


class TestGraphNodeEnv:
    def test_nodes_include_operational_env_vars(self, tmp_path):
        scenario = _composite(CompositeDependency.B_ON_A)
        graph = _graph(scenario, tmp_path, wait_duration=45)
        for node_id, node in graph.items():
            env = node["env"]
            assert "PUBLISH_KRAKEN_STATUS" not in env, node_id
            assert env["TELEMETRY_PROMETHEUS_BACKUP"] == "False", node_id
            assert env["WAIT_DURATION"] == "45", node_id

    def test_wait_duration_zero_is_explicit(self, tmp_path):
        scenario = _composite(CompositeDependency.NONE)
        graph = _graph(scenario, tmp_path, wait_duration=0)
        for node in graph.values():
            assert node["env"]["WAIT_DURATION"] == "0"
            assert node["env"]["TELEMETRY_PROMETHEUS_BACKUP"] == "False"

    def test_nested_composite_propagates_env(self, tmp_path):
        inner = _composite(CompositeDependency.A_ON_B)
        outer = _composite(CompositeDependency.NONE, a=inner)
        graph = _graph(outer, tmp_path, wait_duration=90)
        for node_id, node in graph.items():
            env = node["env"]
            assert env["WAIT_DURATION"] == "90", node_id
            assert env["TELEMETRY_PROMETHEUS_BACKUP"] == "False", node_id
