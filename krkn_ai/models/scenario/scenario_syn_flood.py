from krkn_ai.utils.rng import rng
from krkn_ai.models.scenario.base import Scenario
from krkn_ai.models.scenario.parameters import (
    NamespaceParameter,
    SynFloodImageParameter,
    SynFloodNodeSelectorsParameter,
    SynFloodNumberOfPodsParameter,
    SynFloodPacketSizeParameter,
    SynFloodTargetPortParameter,
    SynFloodTargetServiceLabelParameter,
    SynFloodTargetServiceParameter,
    SynFloodWindowSizeParameter,
    TotalChaosDurationParameter,
)
from krkn_ai.models.custom_errors import ScenarioParameterInitError


class SynFloodScenario(Scenario):
    name: str = "syn-flood"
    krknctl_name: str = "syn-flood"
    krknhub_image: str = "containers.krkn-chaos.dev/krkn-chaos/krkn-hub:syn-flood"
    crossover_parameter_groups = (
        (
            NamespaceParameter,
            SynFloodTargetServiceParameter,
            SynFloodTargetPortParameter,
        ),
    )

    packet_size: SynFloodPacketSizeParameter = SynFloodPacketSizeParameter()
    window_size: SynFloodWindowSizeParameter = SynFloodWindowSizeParameter()
    chaos_duration: TotalChaosDurationParameter = TotalChaosDurationParameter()
    namespace: NamespaceParameter = NamespaceParameter()
    target_service: SynFloodTargetServiceParameter = SynFloodTargetServiceParameter()
    target_port: SynFloodTargetPortParameter = SynFloodTargetPortParameter()
    target_service_label: SynFloodTargetServiceLabelParameter = (
        SynFloodTargetServiceLabelParameter()
    )
    number_of_pods: SynFloodNumberOfPodsParameter = SynFloodNumberOfPodsParameter()
    image: SynFloodImageParameter = SynFloodImageParameter()
    node_selectors: SynFloodNodeSelectorsParameter = SynFloodNodeSelectorsParameter()

    def __init__(self, **data):
        super().__init__(**data)
        self.mutate()

    @property
    def parameters(self):
        return [
            self.packet_size,
            self.window_size,
            self.chaos_duration,
            self.namespace,
            self.target_service,
            self.target_port,
            self.target_service_label,
            self.number_of_pods,
            self.image,
            self.node_selectors,
        ]

    def mutate(self):
        # A SYN flood only affects TCP, so ports of other protocols are not targets.
        namespace_candidates = [
            ns
            for ns in self._cluster_components.namespaces
            if getattr(ns, "services", None)
            and any(service.tcp_ports for service in ns.services)
        ]

        if len(namespace_candidates) == 0:
            raise ScenarioParameterInitError(
                "No services with TCP ports found in cluster components for syn-flood scenario"
            )

        namespace = rng.choice(namespace_candidates)
        self.namespace.value = namespace.name

        services_with_tcp_ports = [
            service for service in namespace.services if service.tcp_ports
        ]

        service = rng.choice(services_with_tcp_ports)
        self.target_service.value = service.name

        self.target_port.value = rng.choice(service.tcp_ports)
        self.target_service_label.value = ""
