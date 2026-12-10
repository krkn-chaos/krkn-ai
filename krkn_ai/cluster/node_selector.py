"""
Node selection utilities for chaos scenarios.

Provides helper functions for selecting nodes based on labels and collecting
their metadata.
"""

import json
from collections import Counter
from dataclasses import dataclass
from typing import List, Set, Optional
from krkn_ai.models.cluster_components import ClusterComponents, Node
from krkn_ai.models.custom_errors import ScenarioParameterInitError
from krkn_ai.utils.rng import rng
from krkn_ai.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class NodeSelectionResult:
    """Result of node selection operation."""

    node_selector: str  # e.g., "kubernetes.io/hostname=node-1" or "disktype=ssd"
    number_of_nodes: int
    taints_json: str  # JSON string of taint list
    matching_nodes: List[Node]  # Actual nodes matching the selector


def hostname_selector(node: Node) -> str:
    """The label selector that matches only this node."""
    hostname = node.labels.get("kubernetes.io/hostname", node.name)
    return f"kubernetes.io/hostname={hostname}"


def node_label_choices(components: ClusterComponents) -> Set[str]:
    """
    The ``label=value`` selectors a scenario may use to target nodes.

    krkn matches a selector against every node in the cluster, including the
    nodes left out of the run (``disabled``, or ``status`` false). When there
    are any, only each node's own hostname selector is safe to use, because a
    label shared with a left-out node could reach it.
    """
    nodes = [node for node in components.nodes if not node.disabled and node.status]
    if components.has_disabled_nodes:
        # A node without the hostname label has no selector krkn can resolve.
        return {
            hostname_selector(node)
            for node in nodes
            if "kubernetes.io/hostname" in node.labels
        }
    return {f"{key}={value}" for node in nodes for key, value in node.labels.items()}


def select_nodes(components: ClusterComponents) -> NodeSelectionResult:
    """Avoid shared selectors when they could match a node that is left out
    of the run (``disabled``, or ``status`` false)."""
    hostname_only = components.has_disabled_nodes
    nodes = (
        [node for node in components.nodes if not node.disabled and node.status]
        if hostname_only
        else components.nodes
    )
    if not nodes:
        raise ScenarioParameterInitError("No nodes found in cluster components")

    all_labels: Counter[str] = Counter()
    if not hostname_only:
        for node in nodes:
            for label_key, label_value in node.labels.items():
                all_labels[f"{label_key}={label_value}"] += 1

    logger.debug(
        f"Found {len(all_labels)} unique label combinations across {len(nodes)} nodes"
    )

    if rng.random() < 0.5 or not all_labels:
        selected_node = rng.choice(nodes)
        node_selector = hostname_selector(selected_node)
        number_of_nodes = 1
        taints_json = _serialize_taints(selected_node.taints)
        matching_nodes = [selected_node]

        logger.debug(f"Selected random node: {selected_node.name}")
    else:
        # Strategy 2: Label/value selection
        selected_label = rng.choice(list(all_labels.keys()))
        node_selector = selected_label
        label_key, label_value = selected_label.split("=", 1)

        all_matching_nodes = [
            n for n in nodes if n.labels.get(label_key) == label_value
        ]

        count = rng.randint(1, len(all_matching_nodes))
        selected_nodes = rng.sample(all_matching_nodes, k=count)

        # krkn only receives the selector and the count, and picks its own
        # `count` nodes from every node matching the selector. Tolerate the
        # taints of all of them, or a hog pod can land on a tainted node it
        # has no toleration for.
        taints_json = _collect_taints_from_nodes(all_matching_nodes)

        logger.debug(
            f"Selected label {selected_label}: "
            f"found {len(all_matching_nodes)} matching nodes, "
            f"selecting {count}"
        )

        matching_nodes = selected_nodes
        number_of_nodes = count

    return NodeSelectionResult(
        node_selector=node_selector,
        number_of_nodes=number_of_nodes,
        taints_json=taints_json,
        matching_nodes=matching_nodes,
    )


def _serialize_taints(taints: Optional[List[str]]) -> str:
    """Convert taints list to JSON string."""
    return json.dumps(taints if taints else [])


def _collect_taints_from_nodes(nodes: List[Node]) -> str:
    """
    Collect unique taints from multiple nodes.

    Args:
        nodes: List of nodes to collect taints from

    Returns:
        JSON string representation of deduplicated taints
    """
    seen_taints_json: Set[str] = set()
    all_taints: List = []

    for node in nodes:
        if node.taints:
            for taint in node.taints:
                taint_json = json.dumps(taint, sort_keys=True)
                if taint_json not in seen_taints_json:
                    seen_taints_json.add(taint_json)
                    all_taints.append(taint)

    return json.dumps(all_taints)
