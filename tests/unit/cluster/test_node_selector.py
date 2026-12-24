import json
from unittest.mock import patch

import pytest

from krkn_ai.cluster import select_nodes
from krkn_ai.cluster.node_selector import node_label_choices
from krkn_ai.models.cluster_components import ClusterComponents, Node

CONTROL_PLANE_TAINT = "node-role.kubernetes.io/control-plane:NoSchedule"


@pytest.fixture
def nodes():
    common = {"kubernetes.io/os": "linux"}
    return [
        Node(
            name="control-plane",
            labels={**common, "kubernetes.io/hostname": "control-plane"},
            taints=[CONTROL_PLANE_TAINT],
        ),
        Node(name="worker-1", labels={**common, "kubernetes.io/hostname": "worker-1"}),
        Node(name="worker-2", labels={**common, "kubernetes.io/hostname": "worker-2"}),
    ]


def _select_by_label(nodes, label, count, sample):
    """Force the label strategy with a given label, count and sampled nodes."""
    with patch("krkn_ai.cluster.node_selector.rng") as rng:
        rng.random.return_value = 0.9
        rng.choice.return_value = label
        rng.randint.return_value = count
        rng.sample.return_value = sample
        return select_nodes(ClusterComponents(nodes=nodes))


class TestSelectNodesTaints:
    def test_label_subset_tolerates_taints_of_every_matching_node(self, nodes):
        """krkn picks its own subset of matching nodes, so a sampled subset
        without the tainted node must still pass that node's taint."""
        result = _select_by_label(nodes, "kubernetes.io/os=linux", 1, [nodes[1]])

        assert result.node_selector == "kubernetes.io/os=linux"
        assert result.number_of_nodes == 1
        assert json.loads(result.taints_json) == [CONTROL_PLANE_TAINT]

    def test_label_only_collects_taints_of_matching_nodes(self, nodes):
        nodes[1].labels["disktype"] = "ssd"
        nodes[2].labels["disktype"] = "ssd"

        result = _select_by_label(nodes, "disktype=ssd", 1, [nodes[1]])

        assert json.loads(result.taints_json) == []

    def test_single_node_uses_that_node_taints(self, nodes):
        with patch("krkn_ai.cluster.node_selector.rng") as rng:
            rng.random.return_value = 0.1
            rng.choice.return_value = nodes[0]
            result = select_nodes(ClusterComponents(nodes=nodes))

        assert result.node_selector == "kubernetes.io/hostname=control-plane"
        assert json.loads(result.taints_json) == [CONTROL_PLANE_TAINT]


class TestNodesThatAreDown:
    """krkn matches a label selector against every node in the cluster, so a
    label shared with a node that is down could still reach it."""

    def test_node_that_is_down_makes_selection_hostname_only(self, nodes):
        nodes[2].status = False  # worker-2 is not Ready
        components = ClusterComponents(nodes=nodes).get_active_components()

        for _ in range(30):
            result = select_nodes(components)
            assert result.node_selector.startswith("kubernetes.io/hostname=")
            assert result.node_selector != "kubernetes.io/hostname=worker-2"
            assert result.number_of_nodes == 1

    def test_node_label_choices_use_every_label_when_all_nodes_are_up(self, nodes):
        choices = node_label_choices(ClusterComponents(nodes=nodes))

        assert "kubernetes.io/os=linux" in choices
        assert "kubernetes.io/hostname=worker-1" in choices

    def test_node_label_choices_are_hostnames_only_when_a_node_is_down(self, nodes):
        nodes[2].status = False
        components = ClusterComponents(nodes=nodes).get_active_components()

        assert node_label_choices(components) == {
            "kubernetes.io/hostname=control-plane",
            "kubernetes.io/hostname=worker-1",
        }

    def test_node_label_choices_skip_a_node_without_a_hostname_label(self, nodes):
        """A node with no hostname label has no selector krkn can resolve, so it
        is not offered, rather than building one from the node name."""
        nodes[2].status = False
        del nodes[1].labels["kubernetes.io/hostname"]
        components = ClusterComponents(nodes=nodes).get_active_components()

        assert node_label_choices(components) == {
            "kubernetes.io/hostname=control-plane",
        }
