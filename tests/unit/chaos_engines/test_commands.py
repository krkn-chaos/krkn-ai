"""Tests for scenario runner command construction and Elasticsearch settings."""

import json
import os
import shlex

import pytest

from krkn_ai.chaos_engines.commands import build_scenario_commands
from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.cluster_components import ClusterComponents, Node
from krkn_ai.models.config import ConfigFile, ElasticConfig, FitnessFunction
from krkn_ai.models.scenario.base import Scenario
from krkn_ai.models.scenario.parameters import PodLabelParameter
from krkn_ai.models.scenario.scenario_cpu_hog import NodeCPUHogScenario
from krkn_ai.models.scenario.scenario_dummy import DummyScenario


class _PodLabelScenario(Scenario):
    name: str = "param-scenario"
    krknctl_name: str = "param-scenario"
    krknhub_image: str = "quay.io/krkn-chaos/krkn-hub:param-scenario"
    pod_label: PodLabelParameter

    @property
    def parameters(self):
        return [self.pod_label]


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
def test_tainted_node_cpu_hog_command_preserves_json_taints(runner_type):
    taint = "node-role.kubernetes.io/master:NoSchedule"
    node = Node(
        name="master-0",
        labels={"node-role.kubernetes.io/master": ""},
        taints=[taint],
        free_cpu=4.0,
        free_mem=8.0,
    )
    config = _config()
    config.cluster_components.nodes.append(node)
    scenario = NodeCPUHogScenario(cluster_components=config.cluster_components)

    execution, report = build_scenario_commands(scenario, config, runner_type)
    assert execution != report

    taints_json = json.dumps([taint])
    if runner_type == KrknRunnerType.CLI_RUNNER:
        expected = ("--taints", taints_json)
    else:
        expected = ("-e", f"TAINTS={taints_json}")
    for argv in map(shlex.split, (execution, report)):
        assert expected in list(zip(argv, argv[1:]))


@pytest.mark.parametrize("runner_type", RUNNERS)
@pytest.mark.parametrize(
    "value",
    [
        pytest.param("", id="empty"),
        pytest.param('it\'s "quoted text"', id="spaces-and-quotes"),
        pytest.param("trailing\\", id="trailing-backslash"),
    ],
)
def test_scenario_parameter_value_survives_shlex_split(runner_type, value):
    config = _config()
    scenario = _PodLabelScenario(
        cluster_components=config.cluster_components,
        pod_label=PodLabelParameter(value=value),
    )
    execution, report = build_scenario_commands(scenario, config, runner_type)

    if runner_type == KrknRunnerType.CLI_RUNNER:
        expected = ("--pod-label", value)
    else:
        expected = ("-e", f"POD_LABEL={value}")
    for argv in map(shlex.split, (execution, report)):
        assert expected in list(zip(argv, argv[1:]))
