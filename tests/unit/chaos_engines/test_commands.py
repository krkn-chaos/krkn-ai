"""Tests for scenario runner command construction and Elasticsearch settings."""

import json
import os
import shlex
from typing import List

import pytest

from krkn_ai.chaos_engines.commands import build_scenario_commands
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
from krkn_ai.models.scenario.scenario_dummy import DummyScenario


class _ParamScenario(Scenario):
    """Minimal Scenario wrapper for exercising build_scenario_commands."""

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


RUNNERS = [KrknRunnerType.CLI_RUNNER, KrknRunnerType.HUB_RUNNER]


@pytest.mark.parametrize("runner_type", RUNNERS)
@pytest.mark.parametrize("enable_es", [False, True])
def test_scenario_command_preserves_kubeconfig_path(
    tmp_path, monkeypatch, runner_type, enable_es
):
    monkeypatch.chdir(tmp_path)
    config = _config()
    assert config.elastic is not None
    config.elastic.enable = enable_es
    config.kubeconfig_file_path = "team {es_env_list} config.yaml"
    scenario = DummyScenario(cluster_components=config.cluster_components)
    execution, report = build_scenario_commands(scenario, config, runner_type)

    for argv in map(shlex.split, (execution, report)):
        if runner_type == KrknRunnerType.HUB_RUNNER:
            assert argv[:2] == ["podman", "run"]
            assert argv[-1] == scenario.krknhub_image
            mount = argv[argv.index("-v") + 1]
            kubeconfig = tmp_path.resolve() / config.kubeconfig_file_path
            assert mount == f"{kubeconfig}:/home/krkn/.kube/config:Z"
        else:
            assert argv[:3] == ["krknctl", "run", scenario.krknctl_name]
            assert argv[argv.index("--kubeconfig") + 1] == config.kubeconfig_file_path
    assert bool(_es_settings(execution, runner_type)) == enable_es
    assert not _es_settings(report, runner_type)


def test_podman_mount_preserves_kubeconfig_selected_through_symlink(
    tmp_path, monkeypatch
):
    work_dir = tmp_path / "work"
    target_dir = tmp_path / "target"
    work_dir.mkdir()
    (target_dir / "child").mkdir(parents=True)
    (work_dir / "link").symlink_to(target_dir / "child", target_is_directory=True)
    (work_dir / "kubeconfig").touch()
    (target_dir / "kubeconfig").touch()
    monkeypatch.chdir(work_dir)
    config = _config()
    config.kubeconfig_file_path = "./link/../kubeconfig"
    scenario = DummyScenario(cluster_components=config.cluster_components)

    execution, _ = build_scenario_commands(scenario, config, KrknRunnerType.HUB_RUNNER)

    argv = shlex.split(execution)
    mount_source = argv[argv.index("-v") + 1].split(":", 1)[0]
    assert os.path.samefile(mount_source, config.kubeconfig_file_path)


def test_podman_rejects_colon_in_resolved_mount_source(tmp_path):
    kubeconfig_file = tmp_path / "kube:config"
    kubeconfig_file.touch()
    alias = tmp_path / "alias"
    alias.symlink_to(kubeconfig_file)
    config = _config()
    config.kubeconfig_file_path = str(alias)
    scenario = DummyScenario(cluster_components=config.cluster_components)

    with pytest.raises(ValueError, match="Podman cannot mount a kubeconfig path"):
        build_scenario_commands(scenario, config, KrknRunnerType.HUB_RUNNER)


@pytest.mark.parametrize("runner_type", RUNNERS)
@pytest.mark.parametrize(
    "password",
    ["it's", "$HOME", "with space", "a;b&c|d", "`id`", "'"],
)
def test_es_credentials_reach_runner_unchanged(runner_type, password):
    """Shell-special characters in credentials survive shlex.split"""
    config = _config(username=password, password=password)
    scenario = DummyScenario(cluster_components=config.cluster_components)
    command, _ = build_scenario_commands(scenario, config, runner_type)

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
    config = _config()
    scenario = DummyScenario(cluster_components=config.cluster_components)
    command, _ = build_scenario_commands(scenario, config, runner_type)

    assert _es_settings(command, runner_type) == expected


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
    """JSON parameter values survive shlex.split in both run and report commands."""
    scenario = _ParamScenario(
        cluster_components=ClusterComponents(),
        params=[TaintParameter(value=raw_json), DurationParameter(value=60)],
    )

    execution, report = build_scenario_commands(scenario, _config(), runner_type)
    assert execution != report

    key = "taints" if runner_type == KrknRunnerType.CLI_RUNNER else "TAINTS"
    duration_key = (
        "chaos-duration" if runner_type == KrknRunnerType.CLI_RUNNER else "DURATION"
    )
    for command in (execution, report):
        params = _extract_scenario_params(command, runner_type, ["TAINTS", "DURATION"])
        assert params[key] == raw_json
        assert json.loads(params[key]) == json.loads(raw_json)
        assert params[duration_key] == "60"


@pytest.mark.parametrize("runner_type", RUNNERS)
def test_tainted_node_cpu_hog_command_preserves_json_taints(runner_type):
    """End-to-end NodeCPUHogScenario preserves JSON taints in run and report."""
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
        elastic=ElasticConfig(
            enable=True,
            server="https://es.example.com",
            username="krkn",
            password="s3cret",
        ),
    )

    execution, report = build_scenario_commands(scenario, config, runner_type)
    assert execution != report

    key = "taints" if runner_type == KrknRunnerType.CLI_RUNNER else "TAINTS"
    krknhub_names = [p.get_name(return_krknhub_name=True) for p in scenario.parameters]
    for command in (execution, report):
        params = _extract_scenario_params(command, runner_type, krknhub_names)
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
        (PodLabelParameter(value="app=web,tier=api"), "app=web,tier=api"),
        (PodLabelParameter(value="it's"), "it's"),
        (PodLabelParameter(value="with space"), "with space"),
        (PodLabelParameter(value="$HOME"), "$HOME"),
        (PodLabelParameter(value="`id`"), "`id`"),
        (PodLabelParameter(value="$(whoami)"), "$(whoami)"),
        (PodLabelParameter(value="a;b&c|d"), "a;b&c|d"),
        (PodLabelParameter(value="trailing\\"), "trailing\\"),
        (PodLabelParameter(value="app=web-café-🚀"), "app=web-café-🚀"),
        (PodLabelParameter(value='a"b"c'), 'a"b"c'),
        (PodLabelParameter(value='"already-quoted"'), '"already-quoted"'),
        (PodLabelParameter(value="mixed\"and'quotes"), "mixed\"and'quotes"),
        (
            PodLabelParameter(value='{"key": "value", "count": 2}'),
            '{"key": "value", "count": 2}',
        ),
        (
            TaintParameter(value='["node-role.kubernetes.io/master:NoSchedule"]'),
            '["node-role.kubernetes.io/master:NoSchedule"]',
        ),
    ],
)
def test_parameter_values_and_edge_cases_survive_shlex_split(
    runner_type, parameter, expected_value
):
    """Parameter values survive shlex.split unchanged in both run and report commands."""
    trailing = RunsParameter(value=3)
    scenario = _ParamScenario(
        cluster_components=ClusterComponents(),
        params=[parameter, trailing],
    )

    execution, report = build_scenario_commands(scenario, _config(), runner_type)
    assert execution != report
    assert _es_settings(execution, runner_type)
    assert not _es_settings(report, runner_type)

    is_hub = runner_type == KrknRunnerType.HUB_RUNNER
    key = parameter.get_name(return_krknhub_name=is_hub)
    trailing_key = trailing.get_name(return_krknhub_name=is_hub)

    for command in (execution, report):
        params = _extract_scenario_params(command, runner_type, [key, "RUNS"])
        assert params[key] == expected_value
        assert params[trailing_key] == "3"


@pytest.mark.parametrize("runner_type", RUNNERS)
def test_scenario_and_es_parameters_together_survive_shlex_split(runner_type):
    """Scenario params and ES credentials both survive shlex.split; report omits ES."""
    raw_taints = '["node-role.kubernetes.io/master:NoSchedule"]'
    scenario = _ParamScenario(
        cluster_components=ClusterComponents(),
        params=[TaintParameter(value=raw_taints)],
    )
    config = _config(username="krkn", password="it's $HOME")

    execution, report = build_scenario_commands(scenario, config, runner_type)

    taint_key = "taints" if runner_type == KrknRunnerType.CLI_RUNNER else "TAINTS"
    for command in (execution, report):
        params = _extract_scenario_params(command, runner_type, ["TAINTS"])
        assert params[taint_key] == raw_taints
        assert json.loads(params[taint_key]) == [
            "node-role.kubernetes.io/master:NoSchedule"
        ]

    es_settings = _es_settings(execution, runner_type)
    if runner_type == KrknRunnerType.CLI_RUNNER:
        assert es_settings["--es-password"] == "it's $HOME"
    else:
        assert es_settings["ES_PASSWORD"] == "it's $HOME"
    assert not _es_settings(report, runner_type)


def test_build_scenario_commands_rejects_unsupported_runner_type():
    """Unsupported runner types raise an exception."""
    scenario = _ParamScenario(cluster_components=ClusterComponents(), params=[])

    with pytest.raises(Exception, match="Unsupported runner type"):
        build_scenario_commands(
            scenario, _plain_config(), KrknRunnerType.OPERATOR_RUNNER
        )
