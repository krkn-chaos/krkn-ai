from krkn_ai.cluster.node_selector import node_label_choices
from krkn_ai.models.custom_errors import ScenarioParameterInitError
from krkn_ai.utils.rng import rng
from krkn_ai.models.scenario.base import Scenario
from krkn_ai.models.scenario.parameters import (
    ActionTimeParameter,
    ContainerNameParameter,
    LabelSelectorParameter,
    NamespaceParameter,
    ObjectTypeParameter,
)


class TimeScenario(Scenario):
    name: str = "time-scenarios"
    krknctl_name: str = "time-scenarios"
    krknhub_image: str = "containers.krkn-chaos.dev/krkn-chaos/krkn-hub:time-scenarios"
    crossover_parameter_groups = (
        (
            ObjectTypeParameter,
            NamespaceParameter,
            LabelSelectorParameter,
            ContainerNameParameter,
        ),
    )

    object_type: ObjectTypeParameter = ObjectTypeParameter()
    label_selector: LabelSelectorParameter = LabelSelectorParameter()
    action_time: ActionTimeParameter = ActionTimeParameter()
    container_name: ContainerNameParameter = ContainerNameParameter()
    namespace: NamespaceParameter = NamespaceParameter()

    def __init__(self, **data):
        super().__init__(**data)
        self.mutate()

    @property
    def parameters(self):
        return [
            self.object_type,
            self.label_selector,
            self.action_time,
            self.container_name,
            self.namespace,
        ]

    def mutate(self):
        # Pre-check if data is available for scenario. Without any pods the
        # scenario can still target nodes, so only pick a namespace if one has pods.
        namespaces_with_pods = [
            namespace
            for namespace in self._cluster_components.namespaces
            if len(namespace.pods) > 0
        ]
        all_pod_labels = set()
        if namespaces_with_pods:
            namespace = rng.choice(namespaces_with_pods)
            for p in namespace.pods:
                for label, value in p.labels.items():
                    all_pod_labels.add(f"{label}={value}")

        # Only hostname selectors when a node is left out of the run, since krkn
        # matches the selector against every node in the cluster.
        all_node_labels = node_label_choices(self._cluster_components)

        if len(all_pod_labels) == 0 and len(all_node_labels) == 0:
            raise ScenarioParameterInitError(
                "No labels found for pods and nodes in cluster components"
            )

        if len(all_node_labels) == 0:
            self.object_type.value = "pod"
        elif len(all_pod_labels) == 0:
            self.object_type.value = "node"
        else:
            self.object_type.mutate()

        self.action_time.mutate()

        # Select a random label from the available labels
        if self.object_type.value == "pod":
            self.label_selector.value = rng.choice(sorted(all_pod_labels))
            self.namespace.value = namespace.name
        else:
            self.label_selector.value = rng.choice(sorted(all_node_labels))
            self.namespace.value = ""
