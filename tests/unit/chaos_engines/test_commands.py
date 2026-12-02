"""
Scenario command construction and Elasticsearch settings injection
"""

import json
import shlex
from typing import List

import pytest

from krkn_ai.chaos_engines.commands import build_scenario_command, inject_es_config
from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.cluster_components import ClusterComponents, Node
from krkn_ai.models.config import ConfigFile, ElasticConfig, FitnessFunction
from krkn_ai.models.scenario.base import BaseParameter, Scenario
from krkn_ai.models.scenario.parameters import (
    BlockTrafficType,
    DurationParameter,
    IOBlockSizeParameter,
    NetworkScenarioNetworkParamsParameter,
    NodeCPUCoreParameter,
    NodeMemoryPercentageParameter,
    PodLabelParameter,
    PodSelectorParameter,
    RunsParameter,
    TaintParameter,
)
from krkn_ai.models.scenario.scenario_cpu_hog import NodeCPUHogScenario


class _ParamScenario(Scenario):
    """Minimal Scenario wrapper for exercising build_scenario_command."""

    name: str = "param-scenario"
    krknctl_name: str = "param-scenario"
    krknhub_image: str = "quay.io/krkn-chaos/krkn-hub:param-scenario"
    params: List[BaseParameter]

    @property
    def parameters(self):
        return self.params


def _plain_config() -> ConfigFile:
    return ConfigFile(
        kubeconfig_file_path="/tmp/kubeconfig",
        fitness_function=FitnessFunction(query="up"),
        cluster_components=ClusterComponents(),
    )


def _extract_scenario_params(
    command: str, runner_type: KrknRunnerType, krknhub_names: List[str]
) -> dict[str, str]:
    """Parse command with shlex.split (like run_shell) and collect scenario params."""
    argv = shlex.split(command)
    if runner_type == KrknRunnerType.CLI_RUNNER:
        return {
            argv[i].removeprefix("--"): argv[i + 1]
            for i in range(len(argv) - 1)
            if argv[i].startswith("--")
            and argv[i]
            not in ("--telemetry-prometheus-backup", "--wait-duration", "--kubeconfig")
            and not argv[i].startswith(("--es-", "--enable-es"))
        }
    return dict(
        argv[i + 1].split("=", 1)
        for i in range(len(argv) - 1)
        if argv[i] == "-e" and argv[i + 1].split("=", 1)[0] in krknhub_names
    )


def _config(username: str = "krkn", password: str = "s3cret") -> ConfigFile:
    return ConfigFile(
        kubeconfig_file_path="/tmp/kubeconfig",
        fitness_function=FitnessFunction(query="up"),
        cluster_components=ClusterComponents(),
        elastic=ElasticConfig(
            enable=True,
            server="https://es.example.com",
            username=username,
            password=password,
        ),
    )


def _es_settings(command: str, runner_type: KrknRunnerType) -> dict:
    """Parse the command the way run_shell does and collect the ES values."""
    argv = shlex.split(command)
    if runner_type == KrknRunnerType.CLI_RUNNER:
        return {
            flag: argv[i + 1]
            for i, flag in enumerate(argv)
            if flag.startswith("--es-") or flag == "--enable-es"
        }
    return dict(
        argv[i + 1].split("=", 1)
        for i, flag in enumerate(argv)
        if flag == "-e" and argv[i + 1].startswith(("ES_", "ENABLE_ES"))
    )


RUNNERS = [KrknRunnerType.CLI_RUNNER, KrknRunnerType.HUB_RUNNER]


@pytest.mark.parametrize("runner_type", RUNNERS)
@pytest.mark.parametrize(
    "password",
    ["it's", "$HOME", "with space", "a;b&c|d", "`id`", "'"],
)
def test_es_credentials_reach_runner_unchanged(runner_type, password):
    """Shell-special characters in credentials survive shlex.split"""
    command = inject_es_config(
        "krknctl run pod-scenarios {es_env_list}",
        _config(username=password, password=password),
        runner_type,
        True,
    )

    settings = _es_settings(command, runner_type)

    if runner_type == KrknRunnerType.CLI_RUNNER:
        assert settings["--es-password"] == password
        assert settings["--es-username"] == password
    else:
        assert settings["ES_PASSWORD"] == password
        assert settings["ES_USERNAME"] == password


@pytest.mark.parametrize(
    "runner_type, expected",
    [
        (
            KrknRunnerType.CLI_RUNNER,
            {
                "--enable-es": "True",
                "--es-server": "https://es.example.com/",
                "--es-port": "9200",
                "--es-username": "krkn",
                "--es-password": "s3cret",
                "--es-verify-certs": "True",
            },
        ),
        (
            KrknRunnerType.HUB_RUNNER,
            {
                "ENABLE_ES": "True",
                "ES_SERVER": "https://es.example.com/",
                "ES_PORT": "9200",
                "ES_USERNAME": "krkn",
                "ES_PASSWORD": "s3cret",
                "ES_VERIFY_CERTS": "True",
            },
        ),
    ],
)
def test_es_settings_for_plain_credentials(runner_type, expected):
    """Every ES setting is passed through for each runner"""
    command = inject_es_config(
        "krknctl run {es_env_list}", _config(), runner_type, True
    )

    assert _es_settings(command, runner_type) == expected


def test_es_settings_omitted_when_disabled():
    """With injection disabled the placeholder is removed and no ES values leak"""
    command = inject_es_config(
        "krknctl run pod-scenarios {es_env_list}",
        _config(),
        KrknRunnerType.CLI_RUNNER,
        False,
    )

    assert shlex.split(command) == ["krknctl", "run", "pod-scenarios"]


@pytest.mark.parametrize("runner_type", RUNNERS)
@pytest.mark.parametrize(
    "raw_json",
    [
        '["node-role.kubernetes.io/master:NoSchedule"]',
        '["key=value:NoSchedule", "node-role.kubernetes.io/control-plane:NoExecute"]',
        '{"node-a": ["eth0", "eth1"], "note": "a \\"b\\" c"}',
        "[]",
        "{}",
    ],
)
def test_json_parameter_values_survive_shlex_split(runner_type, raw_json):
    """JSON parameter values with embedded quotes remain intact after shlex.split."""
    scenario = _ParamScenario(
        cluster_components=ClusterComponents(),
        params=[TaintParameter(value=raw_json), DurationParameter(value=60)],
    )

    command = build_scenario_command(scenario, _plain_config(), runner_type)
    params = _extract_scenario_params(command, runner_type, ["TAINTS", "DURATION"])

    key = "taints" if runner_type == KrknRunnerType.CLI_RUNNER else "TAINTS"
    duration_key = (
        "chaos-duration" if runner_type == KrknRunnerType.CLI_RUNNER else "DURATION"
    )
    assert params[key] == raw_json
    assert json.loads(params[key]) == json.loads(raw_json)
    assert params[duration_key] == "60"


@pytest.mark.parametrize("runner_type", RUNNERS)
def test_tainted_node_cpu_hog_command_preserves_json_taints(runner_type):
    """End-to-end NodeCPUHogScenario preserves serialized JSON taints."""
    taint = "node-role.kubernetes.io/master:NoSchedule"
    node = Node(
        name="master-0",
        labels={"node-role.kubernetes.io/master": ""},
        taints=[taint],
        free_cpu=4.0,
        free_mem=8.0,
    )
    cluster = ClusterComponents(namespaces=[], nodes=[node])
    scenario = NodeCPUHogScenario(cluster_components=cluster)
    config = ConfigFile(
        kubeconfig_file_path="/tmp/kubeconfig",
        fitness_function=FitnessFunction(query="up"),
        cluster_components=cluster,
    )

    command = build_scenario_command(scenario, config, runner_type)
    params = _extract_scenario_params(
        command,
        runner_type,
        [p.get_name(return_krknhub_name=True) for p in scenario.parameters],
    )

    key = "taints" if runner_type == KrknRunnerType.CLI_RUNNER else "TAINTS"
    assert params[key] == json.dumps([taint])
    assert json.loads(params[key]) == [taint]


@pytest.mark.parametrize("runner_type", RUNNERS)
@pytest.mark.parametrize(
    "parameter, expected_value",
    [
        (PodLabelParameter(value="app=web"), "app=web"),
        (PodLabelParameter(value=""), ""),
        (DurationParameter(value=60), "60"),
        (NodeCPUCoreParameter(value=2.5), "2.5"),
        (NodeMemoryPercentageParameter(value=75), "75%"),
        (IOBlockSizeParameter(value=1048576), "1m"),
        (
            NetworkScenarioNetworkParamsParameter(),
            "{latency: 50ms,bandwidth: 100mbit}",
        ),
        (PodSelectorParameter(value="{app: foo}"), "{app: foo}"),
        (BlockTrafficType(value="[Ingress, Egress]"), "[Ingress, Egress]"),
        (PodLabelParameter(value="it's"), "it's"),
        (PodLabelParameter(value="with space"), "with space"),
        (PodLabelParameter(value="$HOME"), "$HOME"),
        (PodLabelParameter(value="`id`"), "`id`"),
        (PodLabelParameter(value="$(whoami)"), "$(whoami)"),
        (PodLabelParameter(value="a;b&c|d"), "a;b&c|d"),
        (PodLabelParameter(value="trailing\\"), "trailing\\"),
        (PodLabelParameter(value="mixed\"and'quotes"), "mixed\"and'quotes"),
    ],
)
def test_parameter_values_and_edge_cases_survive_shlex_split(
    runner_type, parameter, expected_value
):
    """Ordinary, formatted, empty, and shell-special parameter values stay single tokens."""
    trailing = RunsParameter(value=3)
    scenario = _ParamScenario(
        cluster_components=ClusterComponents(),
        params=[parameter, trailing],
    )

    command = build_scenario_command(scenario, _plain_config(), runner_type)
    is_hub = runner_type == KrknRunnerType.HUB_RUNNER
    params = _extract_scenario_params(
        command,
        runner_type,
        [parameter.get_name(return_krknhub_name=is_hub), "RUNS"],
    )

    key = parameter.get_name(return_krknhub_name=is_hub)
    trailing_key = trailing.get_name(return_krknhub_name=is_hub)
    assert params[key] == expected_value
    assert params[trailing_key] == "3"


@pytest.mark.parametrize("runner_type", RUNNERS)
def test_scenario_and_es_parameters_together_survive_shlex_split(runner_type):
    """Scenario params and injected ES credentials both survive shlex.split."""
    raw_taints = '["node-role.kubernetes.io/master:NoSchedule"]'
    scenario = _ParamScenario(
        cluster_components=ClusterComponents(),
        params=[TaintParameter(value=raw_taints)],
    )
    config = _config(username="krkn", password="it's $HOME")

    base_command = build_scenario_command(scenario, config, runner_type)
    full_command = inject_es_config(base_command, config, runner_type, True)

    params = _extract_scenario_params(full_command, runner_type, ["TAINTS"])
    es_settings = _es_settings(full_command, runner_type)

    taint_key = "taints" if runner_type == KrknRunnerType.CLI_RUNNER else "TAINTS"
    assert params[taint_key] == raw_taints
    assert json.loads(params[taint_key]) == [
        "node-role.kubernetes.io/master:NoSchedule"
    ]
    if runner_type == KrknRunnerType.CLI_RUNNER:
        assert es_settings["--es-password"] == "it's $HOME"
    else:
        assert es_settings["ES_PASSWORD"] == "it's $HOME"


def test_build_scenario_command_rejects_unsupported_runner_type():
    """Unsupported runner types raise an exception."""
    scenario = _ParamScenario(cluster_components=ClusterComponents(), params=[])

    with pytest.raises(Exception, match="Unsupported runner type"):
        build_scenario_command(
            scenario, _plain_config(), KrknRunnerType.OPERATOR_RUNNER
        )
