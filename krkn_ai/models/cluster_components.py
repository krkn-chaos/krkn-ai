"""
Cluster components found by ``krkn_ai discover`` and stored in the config.

Two independent flags decide whether a node, pod or container is used in a run:

``disabled``
    Chosen by the user, to keep a component out of chaos testing. A component
    with ``disabled: true`` is never used, whatever its ``status``.

``status``
    Read from the cluster by discovery: ``true`` when the component is up. A
    component with ``status: false`` is not used while it is down, but it is
    kept in the config so it can be used again once it has recovered. It
    defaults to ``true``, so configs written before this field existed behave
    as before.

How ``status`` is set for each kind of Kubernetes object
(see ``ClusterManager.list_nodes``, ``list_pods`` and ``list_containers``):

======================  ==========================================  ==========================================
Object                  ``status: true`` when                       Read from
======================  ==========================================  ==========================================
Node                    the ``Ready`` condition is ``True`` and     ``node.status.conditions``,
                        the node is not cordoned                    ``node.spec.unschedulable``
Pod                     the pod phase is ``Running``                ``pod.status.phase``
Container               its entry in the pod's container statuses   ``pod.status.container_statuses[].state``
                        is in the ``running`` state
======================  ==========================================  ==========================================

A node that is ``Ready`` but cordoned counts as ``status: false``, because a
pod can't be scheduled on it. Only running pods are discovered: a pod in any
other phase (``Pending``, ``Succeeded``, ``Failed``) is left out.
"""

from typing import Dict, List, Optional, Set, Tuple, Union
from pydantic import BaseModel, PrivateAttr


class Container(BaseModel):
    name: str
    disabled: bool = False
    # True while the container is running (see the module docstring).
    status: bool = True


class OwnerReference(BaseModel):
    kind: str
    name: str


class Pod(BaseModel):
    name: str
    labels: Dict[str, str] = {}
    containers: List[Container] = []
    owner: Optional[OwnerReference] = None
    disabled: bool = False
    # True while the pod phase is Running (see the module docstring).
    status: bool = True


class PVC(BaseModel):
    name: str
    labels: Dict[str, str] = {}
    current_usage_percentage: Optional[float] = None
    disabled: bool = False


class ServicePort(BaseModel):
    port: int
    target_port: Optional[Union[int, str]] = None
    protocol: str = "TCP"


class Service(BaseModel):
    name: str
    labels: Dict[str, str] = {}
    ports: List[ServicePort] = []
    disabled: bool = False


class VMI(BaseModel):
    name: str
    disabled: bool = False


class Namespace(BaseModel):
    name: str
    pods: List[Pod] = []
    services: List[Service] = []
    pvcs: List[PVC] = []
    vmis: List[VMI] = []
    disabled: bool = False
    # (label, value, container) of the containers left out by get_active_components,
    # because they or their pod are disabled or not running
    _disabled_containers: Set[Tuple[str, str, str]] = PrivateAttr(default_factory=set)

    def can_target_container(self, pod: Pod, label: str, container: str) -> bool:
        """Whether no pod sharing this label has the container disabled. Krkn
        picks among all the pods matching the label."""
        return (label, pod.labels[label], container) not in self._disabled_containers


class Node(BaseModel):
    name: str
    labels: Dict[str, str] = {}
    free_cpu: float = 0
    free_mem: float = 0
    interfaces: List[str] = []
    taints: List[str] = []
    disabled: bool = False
    # True while the node is Ready and not cordoned (see the module docstring).
    status: bool = True


class ClusterComponents(BaseModel):
    namespaces: List[Namespace] = []
    nodes: List[Node] = []
    _has_disabled_nodes: bool = PrivateAttr(default=False)

    @property
    def has_disabled_nodes(self) -> bool:
        """Whether any node is left out of the run, because it is ``disabled``
        or its ``status`` is ``false``. Scenarios then avoid label selectors
        shared with other nodes, since krkn matches those against every node
        in the cluster, including the ones left out."""
        return self._has_disabled_nodes or any(
            node.disabled or not node.status for node in self.nodes
        )

    def get_active_components(self) -> "ClusterComponents":
        """
        Returns a new ClusterComponents instance with the components that can
        be used in a run: ``disabled`` items are filtered out, and so are nodes,
        pods and containers whose ``status`` is ``false``.
        This provides a centralized way to filter components for all scenarios.
        """
        active_namespaces = []
        for ns in self.namespaces:
            if ns.disabled:
                continue
            # Create a copy of namespace with filtered sub-components
            active_ns = Namespace(
                name=ns.name,
                pods=[
                    p.model_copy(
                        update={
                            "containers": [
                                c for c in p.containers if not c.disabled and c.status
                            ]
                        }
                    )
                    if any(c.disabled or not c.status for c in p.containers)
                    else p
                    for p in ns.pods
                    if not p.disabled and p.status
                ],
                services=[s for s in ns.services if not s.disabled],
                pvcs=[pvc for pvc in ns.pvcs if not pvc.disabled],
                vmis=[vmi for vmi in ns.vmis if not vmi.disabled],
                disabled=ns.disabled,
            )
            active_ns._disabled_containers = ns._disabled_containers | {
                (label, value, c.name)
                for p in ns.pods
                for c in p.containers
                if c.disabled or p.disabled or not c.status or not p.status
                for label, value in p.labels.items()
            }
            active_namespaces.append(active_ns)

        active_nodes = [n for n in self.nodes if not n.disabled and n.status]

        active = ClusterComponents(namespaces=active_namespaces, nodes=active_nodes)
        active._has_disabled_nodes = self._has_disabled_nodes or len(
            active_nodes
        ) < len(self.nodes)
        return active
