"""
Scenario classes tests (PodScenario, ContainerScenario, etc.)
"""

import shlex

import pytest
from unittest.mock import patch
from krkn_ai.models.scenario.scenario_dummy import DummyScenario
from krkn_ai.models.scenario.scenario_pod import PodScenario
from krkn_ai.models.scenario.scenario_container import ContainerScenario
from krkn_ai.models.scenario.scenario_cpu_hog import NodeCPUHogScenario
from krkn_ai.models.scenario.scenario_app_outage import AppOutageScenario
from krkn_ai.models.scenario.scenario_memory_hog import NodeMemoryHogScenario
from krkn_ai.models.scenario.scenario_io_hog import NodeIOHogScenario
from krkn_ai.models.scenario.scenario_time import TimeScenario
from krkn_ai.models.scenario.scenario_network import NetworkScenario
from krkn_ai.models.scenario.scenario_dns_outage import DnsOutageScenario
from krkn_ai.models.scenario.scenario_syn_flood import SynFloodScenario
from krkn_ai.models.scenario.scenario_pvc import PVCScenario
from krkn_ai.models.scenario.scenario_storage_throttle import StorageThrottleScenario
from krkn_ai.models.scenario.scenario_service_disruption import (
    ServiceDisruptionScenario,
)
from krkn_ai.models.cluster_components import (
    ClusterComponents,
    Namespace,
    Pod,
    Container,
    Node,
    Service,
    ServicePort,
    PVC,
)
from krkn_ai.models.custom_errors import ScenarioParameterInitError
from krkn_ai.chaos_engines.commands import build_scenario_commands
from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.config import ConfigFile, FitnessFunction
from krkn_ai.utils.rng import RNG
from krkn_ai.utils import ga_sizing


class TestDummyScenario:
    """Test DummyScenario class"""

    def test_dummy_scenario_initialization(self):
        """Test that DummyScenario initializes with default parameters"""
        cluster = ClusterComponents(namespaces=[], nodes=[])
        scenario = DummyScenario(cluster_components=cluster)
        assert scenario.name == "dummy-scenario"
        assert scenario.krknctl_name == "dummy-scenario"
        assert len(scenario.parameters) == 2
        assert scenario.end.value == 10
        assert scenario.exit_status.value == 0


class TestPodScenario:
    """Test PodScenario class"""

    def test_pod_scenario_initialization_with_valid_pods(self):
        """Test that PodScenario initializes when pods with labels exist"""
        pod = Pod(
            name="test-pod",
            labels={"app": "web", "version": "1.0"},
            containers=[Container(name="container1")],
        )
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = PodScenario(cluster_components=cluster)
        assert scenario.name == "pod-scenarios"
        assert scenario.namespace.value == "test-ns"
        assert (
            "app=" in scenario.pod_label.value or "version=" in scenario.pod_label.value
        )

    def test_pod_scenario_raises_error_when_no_pods_with_labels(self):
        """Test that PodScenario raises ScenarioParameterInitError when no pods have labels"""
        pod = Pod(name="test-pod", labels={}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        with pytest.raises(
            ScenarioParameterInitError, match="No pods found with labels"
        ):
            PodScenario(cluster_components=cluster)

    def test_pod_scenario_avoids_selectors_of_disabled_pod(self):
        """PodScenario must not pick a label=value shared with a disabled pod in the same namespace."""
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(
                            name="web-active",
                            labels={"env": "prod", "role": "web"},
                            containers=[Container(name="api")],
                        ),
                        Pod(
                            name="db-disabled",
                            labels={"env": "prod", "role": "db"},
                            containers=[],
                            disabled=True,
                        ),
                    ],
                ),
                Namespace(
                    name="other",
                    pods=[Pod(name="worker", labels={"env": "prod"})],
                ),
            ]
        )
        active = cluster.get_active_components()
        picked = set()
        for seed in range(50):
            with patch("krkn_ai.models.scenario.scenario_pod.rng", RNG(seed)):
                scenario = PodScenario(cluster_components=active)
            picked.add((scenario.namespace.value, scenario.pod_label.value))

        assert picked == {("shop", "role=web"), ("other", "env=prod")}

    def test_pod_scenario_raises_when_all_labels_match_disabled_pod(self):
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web-1", labels={"env": "prod"}),
                        Pod(name="web-2", labels={"env": "prod"}, disabled=True),
                    ],
                )
            ]
        )
        active = cluster.get_active_components()
        with pytest.raises(
            ScenarioParameterInitError, match="No pods found with labels"
        ):
            PodScenario(cluster_components=active)


class TestContainerScenario:
    """Test ContainerScenario class"""

    def test_container_scenario_initialization_with_valid_pods(self):
        """Test that ContainerScenario initializes when pods with labels exist"""
        pod = Pod(
            name="test-pod",
            labels={"app": "web"},
            containers=[Container(name="container1"), Container(name="container2")],
        )
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = ContainerScenario(cluster_components=cluster)
        assert scenario.name == "container-scenarios"
        assert scenario.namespace.value == "test-ns"
        # Only one pod matches the label, so disruption_count (number of pods
        # to disrupt) is 1 regardless of how many containers the pod has (#277).
        assert scenario.disruption_count.value == 1

    def test_container_scenario_disruption_count_bounded_by_matching_pods(self):
        """disruption_count counts matching pods, not one pod's containers (#277).

        Each pod has a single container, so the old logic
        (``rng.randint(1, len(pod.containers))``) could only ever produce 1.
        With three pods sharing the label, the count must be able to exceed 1.
        """
        pods = [
            Pod(
                name=f"web-{i}",
                labels={"app": "web"},
                containers=[Container(name="c1")],
            )
            for i in range(3)
        ]
        namespace = Namespace(name="test-ns", pods=pods)
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        seen_counts = set()
        for _ in range(100):
            scenario = ContainerScenario(cluster_components=cluster)
            assert 1 <= scenario.disruption_count.value <= 3
            seen_counts.add(scenario.disruption_count.value)
        assert max(seen_counts) > 1  # bounded by pods (3), not the single container

    def test_container_scenario_disruption_count_excludes_containerless_pods(self):
        """Label-matching pods without containers don't inflate the count (#277).

        Three pods share the label but only one has a container, so only one pod
        is a disruptable target and disruption_count must always be 1.
        """
        pods = [
            Pod(name="web-0", labels={"app": "web"}, containers=[Container(name="c1")]),
            Pod(name="web-1", labels={"app": "web"}, containers=[]),
            Pod(name="web-2", labels={"app": "web"}, containers=[]),
        ]
        namespace = Namespace(name="test-ns", pods=pods)
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        for _ in range(50):
            scenario = ContainerScenario(cluster_components=cluster)
            assert scenario.disruption_count.value == 1

    @pytest.mark.parametrize("pod_index, expected_count", [(0, 1), (1, 2)])
    def test_container_scenario_count_excludes_pods_without_target_container(
        self, pod_index, expected_count
    ):
        """Only label-matching pods with the exact container name count."""
        pods = [
            Pod(
                name="nginx-0",
                labels={"env": "prod"},
                containers=[Container(name="nginx")],
            ),
            Pod(
                name="redis-0",
                labels={"env": "prod"},
                containers=[Container(name="redis")],
            ),
            Pod(
                name="redis-1",
                labels={"env": "prod"},
                containers=[Container(name="redis")],
            ),
        ]
        namespace = Namespace(name="test-ns", pods=pods)
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        selected_pod = pods[pod_index]
        target = selected_pod.containers[0].name
        with (
            patch(
                "krkn_ai.models.scenario.scenario_container.rng.choice",
                side_effect=[(namespace, selected_pod), "env", target, "9"],
            ),
            patch(
                "krkn_ai.models.scenario.scenario_container.rng.randint",
                side_effect=lambda low, high: high,
            ),
        ):
            scenario = ContainerScenario(cluster_components=cluster)

        assert scenario.container_name.value == target
        assert scenario.disruption_count.value == expected_count

    def test_container_targets_remain_real_names_after_mutation(self, monkeypatch):
        monkeypatch.setattr(
            "krkn_ai.models.scenario.scenario_container.rng", RNG(seed=0)
        )
        pod = Pod(
            name="web",
            labels={"app": "web"},
            containers=[Container(name="web"), Container(name="sidecar")],
        )
        cluster = ClusterComponents(namespaces=[Namespace(name="app", pods=[pod])])

        scenario = ContainerScenario(cluster_components=cluster)
        assert scenario.container_name.value in {"web", "sidecar"}
        for _ in range(10):
            scenario.mutate()
            assert scenario.container_name.value in {"web", "sidecar"}

    def test_container_scenario_raises_error_when_no_pods_with_labels(self):
        """Test that ContainerScenario raises error when no pods have labels"""
        pod = Pod(name="test-pod", labels={}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        with pytest.raises(
            ScenarioParameterInitError, match="No pods found with labels"
        ):
            ContainerScenario(cluster_components=cluster)

    def test_container_scenario_raises_error_when_pod_has_no_containers(self):
        """Regression test for #237.

        A labeled pod with an empty ``containers`` list must not crash with
        ``ValueError: low >= high`` (from ``rng.randint(1, 0)``); it should raise the
        graceful ``ScenarioParameterInitError`` instead.
        """
        pod = Pod(name="test-pod", labels={"app": "web"}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        with pytest.raises(
            ScenarioParameterInitError,
            match="No pods found with labels and containers",
        ):
            ContainerScenario(cluster_components=cluster)

    def test_container_scenario_skips_pods_without_containers(self):
        """A labeled pod without containers is skipped in favour of a valid one."""
        empty = Pod(name="empty", labels={"app": "web"}, containers=[])
        good = Pod(name="good", labels={"app": "db"}, containers=[Container(name="c1")])
        namespace = Namespace(name="test-ns", pods=[empty, good])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        for _ in range(50):
            scenario = ContainerScenario(cluster_components=cluster)
            assert scenario.label_selector.value == "app=db"

    def test_container_scenario_never_targets_disabled_container(self):
        """A container marked disabled is not picked (#495)."""
        pod = Pod(
            name="web",
            labels={"app": "web"},
            containers=[
                Container(name="web"),
                Container(name="sidecar", disabled=True),
            ],
        )
        cluster = ClusterComponents(namespaces=[Namespace(name="app", pods=[pod])])
        active = cluster.get_active_components()
        assert [c.name for c in active.namespaces[0].pods[0].containers] == ["web"]
        assert (
            ContainerScenario(cluster_components=active).container_name.value == "web"
        )

    def test_container_scenario_raises_when_every_container_disabled(self):
        """With every container disabled there is nothing to target."""
        pod = Pod(
            name="web",
            labels={"app": "web"},
            containers=[Container(name="web", disabled=True)],
        )
        cluster = ClusterComponents(namespaces=[Namespace(name="app", pods=[pod])])
        with pytest.raises(ScenarioParameterInitError):
            ContainerScenario(cluster_components=cluster.get_active_components())

    @staticmethod
    def _container_targets(cluster, runs=100):
        """(namespace, label selector, container) picked over many scenarios."""
        targets = set()
        for seed in range(runs):
            with patch("krkn_ai.models.scenario.scenario_container.rng", RNG(seed)):
                scenario = ContainerScenario(cluster_components=cluster)
            targets.add(
                (
                    scenario.namespace.value,
                    scenario.label_selector.value,
                    scenario.container_name.value,
                )
            )
        return targets

    @pytest.mark.parametrize("pod_disabled", [False, True])
    def test_container_scenario_avoids_selectors_of_a_disabled_container(
        self, pod_disabled
    ):
        """Krkn picks among all pods matching the label, so a pair is only used
        if no pod in the namespace with that label has the container disabled."""

        def pod(name, off=False, **labels):
            return Pod(
                name=name,
                labels={"service": "cart", **labels},
                containers=[
                    Container(name="cart"),
                    Container(name="proxy", disabled=off),
                ],
            )

        protected = pod("cart-1", off=True)
        protected.disabled = pod_disabled
        cluster = ClusterComponents(
            namespaces=[
                Namespace(name="shop", pods=[protected, pod("cart-2", pod="two")]),
                Namespace(name="other", pods=[pod("cart-3")]),
            ]
        )
        expected = {
            ("shop", "service=cart", "cart"),
            ("shop", "pod=two", "cart"),
            ("shop", "pod=two", "proxy"),
            ("other", "service=cart", "cart"),
            ("other", "service=cart", "proxy"),
        }
        if pod_disabled:
            # every container of a disabled pod is protected
            expected.remove(("shop", "service=cart", "cart"))
        active = cluster.get_active_components()
        assert self._container_targets(active) == expected
        assert self._container_targets(active.get_active_components()) == expected
        assert self._container_targets(active.model_copy(deep=True)) == expected

    def test_container_scenario_skips_pod_without_a_usable_selector(self):
        """A pod whose only container shares every label with a disabled one is
        skipped, and with no other pod the scenario can't be created."""
        shared = {"app": "web"}
        off = Pod(
            name="a", labels=shared, containers=[Container(name="c", disabled=True)]
        )
        on = Pod(name="b", labels=shared, containers=[Container(name="c")])
        other = Pod(name="x", labels={"app": "db"}, containers=[Container(name="c")])

        cluster = ClusterComponents(
            namespaces=[Namespace(name="ns", pods=[off, on, other])]
        )
        assert self._container_targets(cluster.get_active_components()) == {
            ("ns", "app=db", "c")
        }

        cluster = ClusterComponents(namespaces=[Namespace(name="ns", pods=[off, on])])
        with pytest.raises(ScenarioParameterInitError):
            ContainerScenario(cluster_components=cluster.get_active_components())

        on.labels = {"app": "web", "pod": "b"}
        assert self._container_targets(cluster.get_active_components()) == {
            ("ns", "pod=b", "c")
        }

    def test_container_scenario_avoids_selectors_of_a_disabled_pod(self):
        """The containers of a disabled pod are protected too, even when the
        containers themselves are not marked disabled."""
        off = Pod(
            name="a",
            labels={"app": "web"},
            containers=[Container(name="c")],
            disabled=True,
        )
        on = Pod(
            name="b",
            labels={"app": "web", "pod": "b"},
            containers=[Container(name="c")],
        )
        active = ClusterComponents(
            namespaces=[Namespace(name="ns", pods=[off, on])]
        ).get_active_components()
        assert self._container_targets(active) == {("ns", "pod=b", "c")}
        assert ga_sizing.TARGET_SPACE_COUNTERS["container_scenarios"](active) == 1


@pytest.mark.parametrize(
    "scenario_cls", [NodeCPUHogScenario, NodeMemoryHogScenario, NodeIOHogScenario]
)
def test_hog_selector_excludes_disabled_nodes(scenario_cls):
    cluster = ClusterComponents(
        nodes=[
            Node(name="excluded", disabled=True),
            Node(name="worker-1", labels={"kubernetes.io/os": "linux"}),
            Node(name="worker-2", labels={"kubernetes.io/os": "linux"}),
        ]
    )
    with patch("krkn_ai.cluster.node_selector.rng", RNG(seed=5)):
        scenario = scenario_cls(cluster_components=cluster.get_active_components())

    assert scenario.node_selector.value in {
        "kubernetes.io/hostname=worker-1",
        "kubernetes.io/hostname=worker-2",
    }
    assert scenario.number_of_nodes.value == 1


class TestNodeCPUHogScenario:
    """Test NodeCPUHogScenario class"""

    def test_node_cpu_hog_scenario_initialization_with_nodes(self):
        """Test that NodeCPUHogScenario initializes when nodes exist"""
        node = Node(
            name="test-node",
            labels={"kubernetes.io/os": "linux"},
            free_cpu=4.0,
            free_mem=8.0,
            interfaces=["eth0"],
            taints=[],
        )
        cluster = ClusterComponents(namespaces=[], nodes=[node])

        scenario = NodeCPUHogScenario(cluster_components=cluster)
        assert scenario.name == "node-cpu-hog"
        assert scenario.node_cpu_percentage.value >= 20
        assert scenario.node_cpu_percentage.value <= 100
        assert scenario.number_of_nodes.value >= 1


class TestAppOutageScenario:
    """Test AppOutageScenario class"""

    def test_app_outage_scenario_initialization_with_valid_pods(self):
        """Test that AppOutageScenario initializes when pods with labels exist"""
        pod = Pod(name="test-pod", labels={"app": "web"}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = AppOutageScenario(cluster_components=cluster)
        assert scenario.name == "application-outages"
        assert scenario.namespace.value == "test-ns"
        assert "{" in scenario.pod_selector.value and "}" in scenario.pod_selector.value

    def test_app_outage_scenario_raises_error_when_no_pods_with_labels(self):
        """Test that AppOutageScenario raises error when no pods have labels"""
        pod = Pod(name="test-pod", labels={}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        with pytest.raises(
            ScenarioParameterInitError, match="No pods found with labels"
        ):
            AppOutageScenario(cluster_components=cluster)

    def test_app_outage_avoids_selectors_of_disabled_pod(self):
        """AppOutageScenario must not pick a selector matching a disabled pod in the same namespace."""
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web-active", labels={"env": "prod", "role": "web"}),
                        Pod(
                            name="db-disabled",
                            labels={"env": "prod"},
                            disabled=True,
                        ),
                    ],
                ),
                Namespace(
                    name="other",
                    pods=[Pod(name="worker", labels={"env": "prod"})],
                ),
            ]
        )
        active = cluster.get_active_components()
        picked = set()
        for seed in range(50):
            with patch("krkn_ai.models.scenario.scenario_app_outage.rng", RNG(seed)):
                scenario = AppOutageScenario(cluster_components=active)
            picked.add((scenario.namespace.value, scenario.pod_selector.value))

        assert picked == {("shop", "{role: web}"), ("other", "{env: prod}")}

    def test_app_outage_raises_when_all_labels_match_disabled_pod(self):
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web-1", labels={"env": "prod"}),
                        Pod(name="web-2", labels={"env": "prod"}, disabled=True),
                    ],
                )
            ]
        )
        active = cluster.get_active_components()
        with pytest.raises(
            ScenarioParameterInitError, match="No pods found with labels"
        ):
            AppOutageScenario(cluster_components=active)


class TestNodeMemoryHogScenario:
    """Test NodeMemoryHogScenario class"""

    def test_node_memory_hog_scenario_initialization_with_nodes(self):
        """Test that NodeMemoryHogScenario initializes when nodes exist"""
        node = Node(name="test-node", free_cpu=4.0, free_mem=8.0)
        cluster = ClusterComponents(namespaces=[], nodes=[node])

        scenario = NodeMemoryHogScenario(cluster_components=cluster)
        assert scenario.name == "node-memory-hog"
        assert scenario.node_memory_percentage.value >= 20
        assert scenario.node_memory_percentage.value <= 100
        assert scenario.number_of_nodes.value >= 1

    def test_node_memory_hog_scenario_raises_error_when_no_nodes(self):
        """Test that NodeMemoryHogScenario raises error when no nodes exist"""
        cluster = ClusterComponents(namespaces=[], nodes=[])

        with pytest.raises(ScenarioParameterInitError, match="No nodes found"):
            NodeMemoryHogScenario(cluster_components=cluster)

    def test_node_memory_percentage_parameter_value_formatting_for_runners(self):
        """Test NodeMemoryPercentageParameter get_value formatting for krknhub vs krknctl (#446)"""
        node = Node(name="test-node", free_cpu=4.0, free_mem=8.0)
        cluster = ClusterComponents(namespaces=[], nodes=[node])

        scenario = NodeMemoryHogScenario(cluster_components=cluster)
        param = scenario.node_memory_percentage

        # Both runners return the value with % suffix
        assert param.get_value(return_krknhub_name=False) == f"{param.value}%"
        assert param.get_value(return_krknhub_name=True) == f"{param.value}%"

    def test_node_memory_hog_command_building_runner_formatting(self):
        """Check that both runners receive a percentage string (#446)."""
        node = Node(name="test-node", free_cpu=4.0, free_mem=8.0)
        cluster = ClusterComponents(namespaces=[], nodes=[node])
        scenario = NodeMemoryHogScenario(cluster_components=cluster)
        config = ConfigFile(
            kubeconfig_file_path="/tmp/kubeconfig",
            fitness_function=FitnessFunction(query="dummy"),
            cluster_components=cluster,
        )

        cli_cmd, _ = build_scenario_commands(
            scenario, config, KrknRunnerType.CLI_RUNNER
        )
        cli_tokens = shlex.split(cli_cmd)
        assert (
            cli_tokens[cli_tokens.index("--memory-consumption") + 1]
            == f"{scenario.node_memory_percentage.value}%"
        )

        hub_cmd, _ = build_scenario_commands(
            scenario, config, KrknRunnerType.HUB_RUNNER
        )
        assert (
            f"MEMORY_CONSUMPTION_PERCENTAGE={scenario.node_memory_percentage.value}%"
            in shlex.split(hub_cmd)
        )


class TestNodeIOHogScenario:
    """Test NodeIOHogScenario class"""

    def test_node_io_hog_scenario_initialization_with_nodes(self):
        """Test that NodeIOHogScenario initializes when nodes exist"""
        node = Node(name="test-node", free_cpu=4.0, free_mem=8.0)
        cluster = ClusterComponents(namespaces=[], nodes=[node])

        scenario = NodeIOHogScenario(cluster_components=cluster)
        assert scenario.name == "node-io-hog"
        assert scenario.io_workers.value >= 1
        assert scenario.io_write_bytes.value >= 1
        assert scenario.io_write_bytes.value <= 100

    def test_node_io_hog_scenario_raises_error_when_no_nodes(self):
        """Test that NodeIOHogScenario raises error when no nodes exist"""
        cluster = ClusterComponents(namespaces=[], nodes=[])

        with pytest.raises(ScenarioParameterInitError, match="No nodes found"):
            NodeIOHogScenario(cluster_components=cluster)


class TestTimeScenario:
    """Test TimeScenario class"""

    def test_time_scenario_initialization_with_pods(self):
        """Test that TimeScenario initializes when pods with labels exist"""
        pod = Pod(name="test-pod", labels={"app": "web"}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        node = Node(name="test-node", labels={"os": "linux"})
        cluster = ClusterComponents(namespaces=[namespace], nodes=[node])

        scenario = TimeScenario(cluster_components=cluster)
        assert scenario.name == "time-scenarios"
        assert scenario.object_type.value in ["pod", "node"]
        assert scenario.label_selector.value != ""

    def test_time_scenario_raises_error_when_no_labels(self):
        """Test that TimeScenario raises error when no labels exist"""
        pod = Pod(name="test-pod", labels={}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        node = Node(name="test-node", labels={})
        cluster = ClusterComponents(namespaces=[namespace], nodes=[node])

        with pytest.raises(ScenarioParameterInitError, match="No labels found"):
            TimeScenario(cluster_components=cluster)

    def test_time_scenario_avoids_disabled_pod_labels(self):
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="blocked-only",
                    pods=[
                        Pod(name="a", labels={"env": "prod"}),
                        Pod(name="b", labels={"env": "prod"}, disabled=True),
                    ],
                ),
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web", labels={"env": "prod", "role": "web"}),
                        Pod(name="db", labels={"env": "prod"}, disabled=True),
                    ],
                ),
            ],
            nodes=[],
        )
        active = cluster.get_active_components()
        for seed in range(30):
            with patch("krkn_ai.models.scenario.scenario_time.rng", RNG(seed)):
                scenario = TimeScenario(cluster_components=active)
            assert scenario.object_type.value == "pod"
            assert scenario.namespace.value == "shop"
            assert scenario.label_selector.value == "role=web"

    def test_time_scenario_falls_back_to_node_when_pod_labels_all_blocked(self):
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web", labels={"env": "prod"}),
                        Pod(name="db", labels={"env": "prod"}, disabled=True),
                    ],
                )
            ],
            nodes=[Node(name="worker-1", labels={"os": "linux"})],
        )
        active = cluster.get_active_components()
        scenario = TimeScenario(cluster_components=active)
        assert scenario.object_type.value == "node"
        assert scenario.label_selector.value == "os=linux"

    @pytest.mark.parametrize(
        "namespaces",
        [[], [Namespace(name="empty-ns", pods=[])]],
        ids=["no-namespaces", "namespace-without-pods"],
    )
    def test_time_scenario_targets_nodes_when_no_pods(self, namespaces):
        """Test that TimeScenario falls back to node labels when no namespace has pods"""
        node = Node(name="test-node", labels={"os": "linux"})
        cluster = ClusterComponents(namespaces=namespaces, nodes=[node])

        scenario = TimeScenario(cluster_components=cluster)
        assert scenario.object_type.value == "node"
        assert scenario.label_selector.value == "os=linux"
        assert scenario.namespace.value == ""

    def test_time_scenario_raises_error_when_no_pods_or_node_labels(self):
        """Test that TimeScenario raises a clear error when there is nothing to target"""
        cluster = ClusterComponents(nodes=[Node(name="test-node", labels={})])

        with pytest.raises(ScenarioParameterInitError, match="No labels found"):
            TimeScenario(cluster_components=cluster)

    def test_time_scenario_avoids_disabled_pod_labels(self):
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="blocked-only",
                    pods=[
                        Pod(name="a", labels={"env": "prod"}),
                        Pod(name="b", labels={"env": "prod"}, disabled=True),
                    ],
                ),
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web", labels={"env": "prod", "role": "web"}),
                        Pod(name="db", labels={"env": "prod"}, disabled=True),
                    ],
                ),
            ],
            nodes=[],
        )
        active = cluster.get_active_components()
        for seed in range(30):
            with patch("krkn_ai.models.scenario.scenario_time.rng", RNG(seed)):
                scenario = TimeScenario(cluster_components=active)
            assert scenario.object_type.value == "pod"
            assert scenario.namespace.value == "shop"
            assert scenario.label_selector.value == "role=web"

    def test_time_scenario_falls_back_to_node_when_pod_labels_all_blocked(self):
        cluster = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="web", labels={"env": "prod"}),
                        Pod(name="db", labels={"env": "prod"}, disabled=True),
                    ],
                )
            ],
            nodes=[Node(name="worker-1", labels={"os": "linux"})],
        )
        active = cluster.get_active_components()
        scenario = TimeScenario(cluster_components=active)
        assert scenario.object_type.value == "node"
        assert scenario.label_selector.value == "os=linux"


class TestNetworkScenario:
    """Test NetworkScenario class"""

    def test_network_scenario_initialization_with_nodes_with_interfaces(self):
        """Test that NetworkScenario initializes when nodes with interfaces exist"""
        node = Node(name="test-node", interfaces=["eth0", "eth1"])
        cluster = ClusterComponents(namespaces=[], nodes=[node])

        scenario = NetworkScenario(cluster_components=cluster)
        assert scenario.name == "network-chaos"
        assert scenario.traffic_type.value in ["ingress", "egress"]
        assert scenario.node_name.value == "test-node"
        assert scenario.interfaces.value != ""

    def test_network_scenario_raises_error_when_no_nodes_with_interfaces(self):
        """Test that NetworkScenario raises error when no nodes have interfaces"""
        node = Node(name="test-node", interfaces=[])
        cluster = ClusterComponents(namespaces=[], nodes=[node])

        with pytest.raises(
            ScenarioParameterInitError, match="No nodes found with interfaces"
        ):
            NetworkScenario(cluster_components=cluster)


class TestDnsOutageScenario:
    """Test DnsOutageScenario class"""

    def test_dns_outage_scenario_initialization_with_pods(self):
        """Test that DnsOutageScenario initializes when pods exist"""
        pod = Pod(name="test-pod", labels={}, containers=[])
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = DnsOutageScenario(cluster_components=cluster)
        assert scenario.name == "dns-outage"
        assert scenario.namespace.value == "test-ns"
        assert scenario.pod_name.value == "test-pod"
        assert scenario.egress.value == "true"

    def test_dns_outage_scenario_raises_error_when_no_pods(self):
        """Test that DnsOutageScenario raises error when no pods exist"""
        cluster = ClusterComponents(namespaces=[], nodes=[])

        with pytest.raises(ScenarioParameterInitError, match="No pods found"):
            DnsOutageScenario(cluster_components=cluster)


class TestSynFloodScenario:
    """Test SynFloodScenario class"""

    def test_syn_flood_scenario_initialization_with_services(self):
        """Test that SynFloodScenario initializes when services with ports exist"""
        service = Service(
            name="test-service", ports=[ServicePort(port=80, target_port=8080)]
        )
        namespace = Namespace(name="test-ns", services=[service])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = SynFloodScenario(cluster_components=cluster)
        assert scenario.name == "syn-flood"
        assert scenario.namespace.value == "test-ns"
        assert scenario.target_service.value == "test-service"
        assert scenario.target_port.value == 80

    def test_syn_flood_scenario_raises_error_when_no_services_with_ports(self):
        """Test that SynFloodScenario raises error when no services with ports exist"""
        namespace = Namespace(name="test-ns", services=[])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        with pytest.raises(
            ScenarioParameterInitError, match="No services with ports found"
        ):
            SynFloodScenario(cluster_components=cluster)


class TestPVCScenario:
    """Test PVCScenario class"""

    @patch("krkn_ai.models.scenario.scenario_pvc.get_pvc_usage_percentage")
    def test_pvc_scenario_initialization_with_pvcs(self, mock_get_usage):
        """Test that PVCScenario initializes when PVCs exist"""
        mock_get_usage.return_value = None
        pvc = PVC(name="test-pvc", labels={})
        namespace = Namespace(name="test-ns", pvcs=[pvc])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = PVCScenario(cluster_components=cluster)
        assert scenario.name == "pvc-scenarios"
        assert scenario.namespace.value == "test-ns"
        assert scenario.pvc_name.value == "test-pvc"
        assert scenario.fill_percentage.value >= 1
        assert scenario.fill_percentage.value <= 99

    def test_pvc_scenario_raises_error_when_no_pvcs_or_pods(self):
        """Test that PVCScenario raises error when no PVCs or pods exist"""
        cluster = ClusterComponents(namespaces=[], nodes=[])

        with pytest.raises(ScenarioParameterInitError, match="No namespaces found"):
            PVCScenario(cluster_components=cluster)


class TestStorageThrottleScenario:
    """Test StorageThrottleScenario class"""

    def test_storage_throttle_scenario_initialization_with_pvcs(self):
        """Test that StorageThrottleScenario initializes when PVCs exist"""
        pvc = PVC(name="test-pvc", labels={})
        namespace = Namespace(name="test-ns", pvcs=[pvc])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = StorageThrottleScenario(cluster_components=cluster)
        assert scenario.name == "storage-throttle"
        assert scenario.namespace.value == "test-ns"
        assert scenario.pvc_name.value == "test-pvc"
        assert scenario.pod_name.value == ""
        assert scenario.throttle_type.value in ["iops", "bandwidth", "both"]

    def test_storage_throttle_scenario_initialization_with_pods_only(self):
        """Test that StorageThrottleScenario falls back to pods when no PVCs exist"""
        pod = Pod(
            name="test-pod",
            labels={"app": "web"},
            containers=[Container(name="c1")],
        )
        namespace = Namespace(name="test-ns", pods=[pod])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = StorageThrottleScenario(cluster_components=cluster)
        assert scenario.name == "storage-throttle"
        assert scenario.namespace.value == "test-ns"
        assert scenario.pod_name.value == "test-pod"
        assert scenario.pvc_name.value == ""

    def test_storage_throttle_scenario_raises_error_when_no_pvcs_or_pods(self):
        """Test that StorageThrottleScenario raises error when no PVCs or pods exist"""
        cluster = ClusterComponents(namespaces=[], nodes=[])

        with pytest.raises(ScenarioParameterInitError, match="No namespaces found"):
            StorageThrottleScenario(cluster_components=cluster)

    def test_storage_throttle_scenario_raises_error_empty_namespace(self):
        """Test that StorageThrottleScenario raises error when namespace has no PVCs or pods"""
        namespace = Namespace(name="test-ns")
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        with pytest.raises(ScenarioParameterInitError, match="No PVCs or pods found"):
            StorageThrottleScenario(cluster_components=cluster)

    def test_storage_throttle_scenario_conditional_parameters_iops(self):
        """Test that parameters list includes IOPS params when throttle_type is iops"""
        pvc = PVC(name="test-pvc", labels={})
        namespace = Namespace(name="test-ns", pvcs=[pvc])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = StorageThrottleScenario(cluster_components=cluster)
        scenario.throttle_type.value = "iops"
        param_names = [p.krknctl_name for p in scenario.parameters]
        assert "read-iops" in param_names
        assert "write-iops" in param_names
        assert "read-bps" not in param_names
        assert "write-bps" not in param_names

    def test_storage_throttle_scenario_conditional_parameters_bandwidth(self):
        """Test that parameters list includes BPS params when throttle_type is bandwidth"""
        pvc = PVC(name="test-pvc", labels={})
        namespace = Namespace(name="test-ns", pvcs=[pvc])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = StorageThrottleScenario(cluster_components=cluster)
        scenario.throttle_type.value = "bandwidth"
        param_names = [p.krknctl_name for p in scenario.parameters]
        assert "read-bps" in param_names
        assert "write-bps" in param_names
        assert "read-iops" not in param_names
        assert "write-iops" not in param_names

    def test_storage_throttle_scenario_conditional_parameters_both(self):
        """Test that parameters list includes all throttle params when type is both"""
        pvc = PVC(name="test-pvc", labels={})
        namespace = Namespace(name="test-ns", pvcs=[pvc])
        cluster = ClusterComponents(namespaces=[namespace], nodes=[])

        scenario = StorageThrottleScenario(cluster_components=cluster)
        scenario.throttle_type.value = "both"
        param_names = [p.krknctl_name for p in scenario.parameters]
        assert "read-iops" in param_names
        assert "write-iops" in param_names
        assert "read-bps" in param_names
        assert "write-bps" in param_names


class TestServiceDisruptionScenario:
    """Test ServiceDisruptionScenario class (#13)."""

    @staticmethod
    def _namespace_with_service(name="robot-shop"):
        return Namespace(
            name=name,
            services=[Service(name="rs", ports=[ServicePort(port=80)])],
        )

    def test_service_disruption_initialization_with_namespaces(self):
        """Initializes against a discovered namespace with valid krkn parameters."""
        cluster = ClusterComponents(
            namespaces=[self._namespace_with_service()], nodes=[]
        )

        scenario = ServiceDisruptionScenario(cluster_components=cluster)

        assert scenario.name == "service-disruption"
        assert scenario.krknctl_name == "service-disruption-scenarios"
        assert scenario.namespace.value == "robot-shop"
        # NAMESPACE and LABEL_SELECTOR are mutually exclusive; target by name.
        assert scenario.label_selector.value == ""
        # One named namespace matches, so delete exactly one; runs stays small.
        assert scenario.delete_count.value == 1
        assert 1 <= scenario.runs.value <= 3

    def test_service_disruption_omits_empty_label_selector(self):
        """An empty label_selector is not emitted alongside NAMESPACE (#13 review)."""
        cluster = ClusterComponents(
            namespaces=[self._namespace_with_service()], nodes=[]
        )

        scenario = ServiceDisruptionScenario(cluster_components=cluster)

        krknctl_flags = [
            p.get_name(return_krknhub_name=False) for p in scenario.parameters
        ]
        krknhub_vars = [
            p.get_name(return_krknhub_name=True) for p in scenario.parameters
        ]
        assert krknctl_flags == ["namespace", "delete-count", "runs"]
        assert krknhub_vars == ["NAMESPACE", "DELETE_COUNT", "RUNS"]
        assert "label-selector" not in krknctl_flags

    def test_service_disruption_raises_error_when_no_namespaces(self):
        """With no namespaces the scenario cannot initialize and raises cleanly."""
        cluster = ClusterComponents(namespaces=[], nodes=[])
        with pytest.raises(
            ScenarioParameterInitError, match="No namespaces with services"
        ):
            ServiceDisruptionScenario(cluster_components=cluster)

    def test_service_disruption_raises_when_namespace_has_no_services(self):
        """A namespace without services is not a valid target."""
        cluster = ClusterComponents(namespaces=[Namespace(name="empty-ns")], nodes=[])
        with pytest.raises(
            ScenarioParameterInitError, match="No namespaces with services"
        ):
            ServiceDisruptionScenario(cluster_components=cluster)


class TestWorkloadImageSerialization:
    @pytest.mark.parametrize(
        ("scenario_type", "default_image"),
        [
            (
                NodeCPUHogScenario,
                "quay.io/krkn-chaos/krkn-hub-multiarch:workload-krkn-hog",
            ),
            (
                NodeMemoryHogScenario,
                "quay.io/krkn-chaos/krkn-hub-multiarch:workload-krkn-hog",
            ),
            (
                NodeIOHogScenario,
                "quay.io/krkn-chaos/krkn-hub-multiarch:workload-krkn-hog",
            ),
            (
                SynFloodScenario,
                "quay.io/krkn-chaos/krkn-hub-multiarch:workload-krkn-syn-flood",
            ),
        ],
    )
    def test_cli_and_hub_serialize_default_and_custom_images(
        self, scenario_type, default_image
    ):
        if scenario_type is SynFloodScenario:
            service = Service(
                name="test-service", ports=[ServicePort(port=80, target_port=8080)]
            )
            cluster = ClusterComponents(
                namespaces=[Namespace(name="test-ns", services=[service])], nodes=[]
            )
        else:
            cluster = ClusterComponents(
                namespaces=[],
                nodes=[Node(name="worker-0", free_cpu=4.0, free_mem=8.0)],
            )

        scenario = scenario_type(cluster_components=cluster)
        image_parameter = next(
            parameter
            for parameter in scenario.parameters
            if parameter.get_name(return_krknhub_name=True) == "IMAGE"
        )
        assert image_parameter.value == default_image
        config = ConfigFile(
            kubeconfig_file_path="/tmp/kubeconfig",
            fitness_function=FitnessFunction(query="dummy"),
            cluster_components=cluster,
        )

        for image in (default_image, "quay.io/custom/workload:test"):
            image_parameter.value = image
            cli_cmd, _ = build_scenario_commands(
                scenario, config, KrknRunnerType.CLI_RUNNER
            )
            cli_tokens = shlex.split(cli_cmd)
            assert cli_tokens[cli_tokens.index("--image") + 1] == image

            hub_cmd, _ = build_scenario_commands(
                scenario, config, KrknRunnerType.HUB_RUNNER
            )
            hub_tokens = shlex.split(hub_cmd)
            assert f"IMAGE={image}" in hub_tokens
