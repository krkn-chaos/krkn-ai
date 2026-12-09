import os
import shlex

from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.config import ConfigFile
from krkn_ai.models.scenario.base import Scenario

PODMAN_TEMPLATE = 'podman run -e PUBLISH_KRAKEN_STATUS="False" -e TELEMETRY_PROMETHEUS_BACKUP="False" -e WAIT_DURATION={wait_duration} {env_list}'

PODMAN_ES_TEMPLATE = ' -e ENABLE_ES="True" -e ES_SERVER={server} -e ES_PORT={port} -e ES_USERNAME={username} -e ES_PASSWORD={password} -e ES_VERIFY_CERTS={verify_certs}'

KRKNCTL_TEMPLATE = "krknctl run {name} --telemetry-prometheus-backup False --wait-duration {wait_duration} --kubeconfig {kubeconfig} {env_list}"

KRKNCTL_ES_TEMPLATE = " --enable-es True --es-server {server} --es-port {port} --es-username {username} --es-password {password} --es-verify-certs {verify_certs}"


def build_scenario_commands(
    scenario: Scenario, config: ConfigFile, runner_type: KrknRunnerType
) -> tuple[str, str]:
    """Return the execution command and its Elasticsearch-free report variant."""
    if runner_type == KrknRunnerType.HUB_RUNNER:
        env_list = ""
        for parameter in scenario.parameters:
            env_list += f' -e {parameter.get_name(return_krknhub_name=True)}="{parameter.get_value(return_krknhub_name=True)}" '

        command = PODMAN_TEMPLATE.format(
            wait_duration=scenario.scenario_wait_duration(config.wait_duration),
            env_list=env_list,
        )
        # Resolve symlinks before collapsing '..' to mount the file we validated.
        kubeconfig = os.path.realpath(config.kubeconfig_file_path)
        if ":" in kubeconfig:
            raise ValueError("Podman cannot mount a kubeconfig path containing ':'.")
        suffix = (
            f" --net=host -v {shlex.quote(kubeconfig)}:/home/krkn/.kube/config:Z "
            f"{scenario.krknhub_image}"
        )
        es_template = PODMAN_ES_TEMPLATE
    elif runner_type == KrknRunnerType.CLI_RUNNER:
        env_list = ""
        for parameter in scenario.parameters:
            param_name = parameter.get_name(return_krknhub_name=False)
            env_list += f'--{param_name} "{parameter.get_value()}" '

        command = KRKNCTL_TEMPLATE.format(
            wait_duration=scenario.scenario_wait_duration(config.wait_duration),
            env_list=env_list,
            kubeconfig=shlex.quote(config.kubeconfig_file_path),
            name=scenario.krknctl_name,
        )
        suffix = ""
        es_template = KRKNCTL_ES_TEMPLATE
    else:
        raise Exception("Unsupported runner type")

    reported_command = command + suffix
    elastic = config.elastic
    if elastic is None or not elastic.enable:
        return reported_command, reported_command

    # Quote each value for run_shell()'s shlex.split().
    es_args = es_template.format(
        server=shlex.quote(str(elastic.server)),
        port=shlex.quote(str(elastic.port)),
        username=shlex.quote(elastic.username),
        password=shlex.quote(elastic.password),
        verify_certs=shlex.quote(str(elastic.verify_certs)),
    )
    return command + es_args + suffix, reported_command
