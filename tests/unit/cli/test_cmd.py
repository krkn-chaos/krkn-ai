"""
CLI command tests
"""

import json
import os
import tempfile
from unittest.mock import Mock, patch

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from krkn_ai.cli.cmd import main
from krkn_ai.chaos_engines.operator_runner import OperatorInfrastructureError
from krkn_ai.models.custom_errors import FitnessFunctionCalculationError
from krkn_ai.models.app import KrknRunnerType
from krkn_ai.models.config import ConfigFile


class TestRunCommand:
    """Test core behavior of run command"""

    def test_run_with_valid_config_succeeds(self, minimal_config, temp_output_dir):
        """Test command succeeds when using valid config file"""
        runner = CliRunner()

        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            config_dict = {
                "kubeconfig_file_path": minimal_config.kubeconfig_file_path,
                "generations": minimal_config.genetic.generations,
                "population_size": minimal_config.genetic.population_size,
                "fitness_function": {
                    "query": minimal_config.fitness_function.query,
                    "type": minimal_config.fitness_function.type.value,
                },
                "scenario": {"pod_scenarios": {"enable": True}},
            }
            yaml.dump(config_dict, f)
            config_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.read_config_from_file") as mock_read:
                with patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class:
                    mock_read.return_value = minimal_config
                    mock_ga = Mock()
                    mock_ga_class.return_value = mock_ga

                    override_kubeconfig = "/override/kubeconfig"
                    result = runner.invoke(
                        main,
                        [
                            "run",
                            "--config",
                            config_path,
                            "--output",
                            temp_output_dir,
                            "--kubeconfig",
                            override_kubeconfig,
                        ],
                    )

                    assert result.exit_code == 0
                    # Verify kubeconfig override was passed to read_config_from_file
                    mock_read.assert_called_once_with(
                        config_path, (), override_kubeconfig
                    )
                    mock_ga.simulate.assert_called_once()
                    mock_ga.save.assert_called_once()
        finally:
            os.unlink(config_path)

    def test_run_uses_default_output_when_flag_is_omitted(self, minimal_config):
        """Test command uses default output directory when --output is omitted"""
        runner = CliRunner()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            config_dict = {
                "kubeconfig_file_path": minimal_config.kubeconfig_file_path,
                "generations": minimal_config.genetic.generations,
                "population_size": minimal_config.genetic.population_size,
                "fitness_function": {
                    "query": minimal_config.fitness_function.query,
                    "type": minimal_config.fitness_function.type.value,
                },
                "scenario": {"pod_scenarios": {"enable": True}},
            }
            yaml.dump(config_dict, f)
            config_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.read_config_from_file") as mock_read:
                with patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class:
                    mock_read.return_value = minimal_config
                    mock_ga = Mock()
                    mock_ga_class.return_value = mock_ga

                    with runner.isolated_filesystem():
                        result = runner.invoke(
                            main,
                            [
                                "run",
                                "--config",
                                config_path,
                            ],
                        )

                    assert result.exit_code == 0, result.exception
                    mock_ga.simulate.assert_called_once()
                    mock_ga.save.assert_called_once()
        finally:
            os.unlink(config_path)

    def test_run_uses_supplied_run_uuid_for_engine_and_output(
        self, minimal_config, temp_output_dir
    ):
        runner = CliRunner()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config_path = f.name
            f.write("algorithm: genetic\n")

        supplied_uuid = "12345678-1234-5678-1234-567812345678"
        try:
            with patch(
                "krkn_ai.cli.cmd.read_config_from_file", return_value=minimal_config
            ):
                with patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class:
                    mock_ga = Mock()
                    mock_ga_class.return_value = mock_ga
                    result = runner.invoke(
                        main,
                        [
                            "run",
                            "--config",
                            config_path,
                            "--output",
                            temp_output_dir,
                            "--run-uuid",
                            supplied_uuid,
                        ],
                    )

                    assert result.exit_code == 0, result.exception
                    assert mock_ga_class.call_args.kwargs["run_uuid"] == supplied_uuid
                    assert mock_ga_class.call_args.kwargs["output_dir"] == os.path.join(
                        temp_output_dir, supplied_uuid
                    )
        finally:
            os.unlink(config_path)

    def test_run_generates_uuid_when_run_uuid_is_omitted(
        self, minimal_config, temp_output_dir
    ):
        runner = CliRunner()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config_path = f.name
            f.write("algorithm: genetic\n")

        generated_uuid = "87654321-4321-8765-4321-876543218765"
        try:
            with patch(
                "krkn_ai.cli.cmd.read_config_from_file", return_value=minimal_config
            ):
                with patch("krkn_ai.cli.cmd.uuid.uuid4", return_value=generated_uuid):
                    with patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class:
                        mock_ga = Mock()
                        mock_ga_class.return_value = mock_ga
                        result = runner.invoke(
                            main,
                            [
                                "run",
                                "--config",
                                config_path,
                                "--output",
                                temp_output_dir,
                            ],
                        )

                        assert result.exit_code == 0, result.exception
                        assert (
                            mock_ga_class.call_args.kwargs["run_uuid"] == generated_uuid
                        )
                        assert mock_ga_class.call_args.kwargs[
                            "output_dir"
                        ] == os.path.join(temp_output_dir, generated_uuid)
        finally:
            os.unlink(config_path)

    def test_run_fails_when_config_missing_or_invalid(self, temp_output_dir):
        """Test command fails when config file is missing or invalid"""
        runner = CliRunner()

        with patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            # Test empty config file path
            result = runner.invoke(
                main, ["run", "--config", "", "--output", temp_output_dir]
            )
            assert result.exit_code == 1
            mock_logger.error.assert_called_once()
            assert "Config file invalid" in str(mock_logger.error.call_args)

            # Test non-existent config file
            mock_logger.reset_mock()
            result = runner.invoke(
                main,
                [
                    "run",
                    "--config",
                    "/nonexistent/file.yaml",
                    "--output",
                    temp_output_dir,
                ],
            )
            assert result.exit_code == 1
            mock_logger.error.assert_called_once()
            assert "Config file not found" in str(mock_logger.error.call_args)

    def test_run_handles_config_parsing_errors(self, temp_output_dir):
        """Test config file parsing error handling"""
        runner = CliRunner()

        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("invalid: yaml: content: [")
            config_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.read_config_from_file") as mock_read:
                with patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger:
                    mock_logger = Mock()
                    mock_get_logger.return_value = mock_logger

                    # Test KeyError
                    mock_read.side_effect = KeyError("missing_key")
                    result = runner.invoke(
                        main,
                        ["run", "--config", config_path, "--output", temp_output_dir],
                    )
                    assert result.exit_code == 1
                    mock_logger.error.assert_called_once()
                    assert "missing key" in str(mock_logger.error.call_args).lower()

                    mock_logger.reset_mock()
                    try:
                        ConfigFile()  # This will raise ValidationError
                    except ValidationError as e:
                        validation_error = e
                        mock_read.side_effect = validation_error
                    result = runner.invoke(
                        main,
                        ["run", "--config", config_path, "--output", temp_output_dir],
                    )
                    assert result.exit_code == 1
                    mock_logger.error.assert_called_once()
                    assert "Unable to parse config file" in str(
                        mock_logger.error.call_args
                    )
        finally:
            os.unlink(config_path)

    def test_run_converts_runner_type(self, minimal_config, temp_output_dir):
        """Test runner_type string to enum conversion"""
        runner = CliRunner()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            config_dict = {
                "kubeconfig_file_path": minimal_config.kubeconfig_file_path,
                "generations": minimal_config.genetic.generations,
                "population_size": minimal_config.genetic.population_size,
                "fitness_function": {
                    "query": minimal_config.fitness_function.query,
                    "type": minimal_config.fitness_function.type.value,
                },
                "scenario": {"pod_scenarios": {"enable": True}},
            }
            yaml.dump(config_dict, f)
            config_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.read_config_from_file") as mock_read:
                with patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class:
                    mock_read.return_value = minimal_config
                    mock_ga = Mock()
                    mock_ga_class.return_value = mock_ga

                    # Test runner_type conversion (krknctl -> CLI_RUNNER)
                    result = runner.invoke(
                        main,
                        [
                            "run",
                            "--config",
                            config_path,
                            "--output",
                            temp_output_dir,
                            "--runner-type",
                            "krknctl",
                        ],
                    )
                    assert result.exit_code == 0
                    call_args = mock_ga_class.call_args
                    assert call_args[1]["runner_type"] == KrknRunnerType.CLI_RUNNER
        finally:
            os.unlink(config_path)

    def test_run_handles_genetic_algorithm_errors(
        self, minimal_config, temp_output_dir
    ):
        """Test genetic algorithm error handling"""
        runner = CliRunner()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            config_dict = {
                "kubeconfig_file_path": minimal_config.kubeconfig_file_path,
                "generations": minimal_config.genetic.generations,
                "population_size": minimal_config.genetic.population_size,
                "fitness_function": {
                    "query": minimal_config.fitness_function.query,
                    "type": minimal_config.fitness_function.type.value,
                },
                "scenario": {"pod_scenarios": {"enable": True}},
            }
            yaml.dump(config_dict, f)
            config_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.read_config_from_file") as mock_read:
                with patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class:
                    with patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger:
                        mock_read.return_value = minimal_config
                        mock_ga = Mock()
                        mock_ga_class.return_value = mock_ga
                        mock_logger = Mock()
                        mock_get_logger.return_value = mock_logger

                        # Test FitnessFunctionCalculationError handling
                        mock_ga.simulate.side_effect = FitnessFunctionCalculationError(
                            "Calculation failed"
                        )
                        result = runner.invoke(
                            main,
                            [
                                "run",
                                "--config",
                                config_path,
                                "--output",
                                temp_output_dir,
                            ],
                        )
                        assert result.exit_code == 1
                        mock_logger.error.assert_called_once()
                        assert "Unable to calculate fitness function score" in str(
                            mock_logger.error.call_args
                        )
        finally:
            os.unlink(config_path)

    def test_operator_infrastructure_failure_exits_nonzero_and_saves_reports(
        self, minimal_config, mock_command_run_result, tmp_path
    ):
        config_path = tmp_path / "config.yaml"
        config_path.write_text("{}")
        output = tmp_path / "results"
        run_uuid = "9bea54b8-ce36-4296-aefe-fb98d0842dfc"
        engine = Mock(cancelled=False)
        engine.simulate.side_effect = OperatorInfrastructureError(
            "KrknScenarioRun child failed before scenario execution: ImageResolutionFailed",
            mock_command_run_result,
        )
        with (
            patch("krkn_ai.cli.cmd.read_config_from_file", return_value=minimal_config),
            patch("krkn_ai.cli.cmd.GeneticAlgorithm", return_value=engine),
        ):
            result = CliRunner().invoke(
                main,
                [
                    "run",
                    "--config",
                    str(config_path),
                    "--output",
                    str(output),
                    "--run-uuid",
                    run_uuid,
                    "--runner-type",
                    "operator",
                ],
            )

        assert result.exit_code == 1
        summary = json.loads((output / run_uuid / "results.json").read_text())
        assert summary["status"] == "failed"
        engine.save.assert_called_once()
        engine.stop_cancellation_monitor.assert_called_once()


class TestDiscoverCommand:
    """Test core behavior of discover command"""

    def test_discover_with_valid_kubeconfig_succeeds(
        self, mock_cluster_components, temp_output_dir
    ):
        """Test command succeeds when using valid kubeconfig"""
        runner = CliRunner()

        # Create temporary kubeconfig file
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.ClusterManager") as mock_cluster_manager_class:
                with patch("krkn_ai.cli.cmd.save_discovery") as mock_save:
                    mock_manager = Mock()
                    mock_manager.discover_components.return_value = (
                        mock_cluster_components
                    )
                    mock_cluster_manager_class.return_value = mock_manager

                    output_file = os.path.join(temp_output_dir, "output.yaml")
                    result = runner.invoke(
                        main,
                        [
                            "discover",
                            "--kubeconfig",
                            kubeconfig_path,
                            "--output",
                            output_file,
                        ],
                    )

                    assert result.exit_code == 0
                    mock_cluster_manager_class.assert_called_once_with(kubeconfig_path)
                    mock_manager.discover_components.assert_called_once()
                    mock_save.assert_called_once()
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_fails_when_kubeconfig_missing(self, temp_output_dir):
        """Test command fails when kubeconfig is missing"""
        runner = CliRunner()

        # Test empty kubeconfig path
        with patch.dict(os.environ, {}, clear=True):
            with patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger:
                mock_logger = Mock()
                mock_get_logger.return_value = mock_logger

                result = runner.invoke(
                    main,
                    [
                        "discover",
                        "--kubeconfig",
                        "",
                        "--output",
                        os.path.join(temp_output_dir, "output.yaml"),
                    ],
                )
                assert result.exit_code == 1
                mock_logger.error.assert_called_once()
                assert "Kubeconfig file not found" in str(mock_logger.error.call_args)

    def test_discover_defaults_to_skip_strategy(
        self, mock_cluster_components, temp_output_dir
    ):
        """Without the flag, discover passes the skip strategy through."""
        runner = CliRunner()

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class:
                with patch("krkn_ai.cli.cmd.save_discovery") as mock_save:
                    mock_manager_class.return_value.discover_components.return_value = (
                        mock_cluster_components
                    )
                    output_file = os.path.join(temp_output_dir, "output.yaml")
                    result = runner.invoke(
                        main,
                        ["discover", "-k", kubeconfig_path, "-o", output_file],
                    )

                    assert result.exit_code == 0
                    mock_save.assert_called_once()
                    output_arg, strategy_arg = mock_save.call_args.args[:2]
                    assert output_arg == output_file
                    assert strategy_arg == "skip"
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_verify_chosen_strategy(
        self, mock_cluster_components, temp_output_dir
    ):
        """Verify the chosen --save-strategy is used."""
        runner = CliRunner()

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class:
                with patch("krkn_ai.cli.cmd.save_discovery") as mock_save:
                    mock_manager_class.return_value.discover_components.return_value = (
                        mock_cluster_components
                    )
                    output_file = os.path.join(temp_output_dir, "output.yaml")
                    result = runner.invoke(
                        main,
                        [
                            "discover",
                            "-k",
                            kubeconfig_path,
                            "-o",
                            output_file,
                            "--save-strategy",
                            "merge",
                        ],
                    )

                    assert result.exit_code == 0
                    assert mock_save.call_args.args[1] == "merge"
        finally:
            os.unlink(kubeconfig_path)

    @pytest.mark.parametrize(
        "strategy, file_exists, expect_recommend_calls",
        [
            ("skip", False, 1),  # new file
            ("skip", True, 0),  # existing
            ("overwrite", False, 1),  # no file
            ("overwrite", True, 1),  # always writes fresh
            ("merge", False, 1),  # nothing to merge
            ("merge", True, 0),  # merge preserves existing
        ],
    )
    def test_discover_recommends_only_on_fresh_write(
        self,
        strategy,
        file_exists,
        expect_recommend_calls,
        mock_cluster_components,
        temp_output_dir,
    ):
        """recommend runs only when discover writes a fresh config."""
        runner = CliRunner()
        output_file = os.path.join(temp_output_dir, "output.yaml")
        if file_exists:
            with open(output_file, "w") as f:
                f.write("existing: true\n")

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with (
                patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class,
                patch("krkn_ai.cli.cmd.save_discovery"),
                patch(
                    "krkn_ai.cli.cmd.ScenarioFactory.recommend_enabled_scenarios",
                    return_value={"pod_scenarios": True, "pvc_scenarios": False},
                ) as mock_rec,
            ):
                mock_manager_class.return_value.discover_components.return_value = (
                    mock_cluster_components
                )
                result = runner.invoke(
                    main,
                    [
                        "discover",
                        "-k",
                        kubeconfig_path,
                        "-o",
                        output_file,
                        "--save-strategy",
                        strategy,
                    ],
                )
                assert result.exit_code == 0
                assert mock_rec.call_count == expect_recommend_calls
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_recommends_fitness_queries_when_merging(
        self, mock_cluster_components, temp_output_dir
    ):
        runner = CliRunner()
        output_file = os.path.join(temp_output_dir, "output.yaml")
        with open(output_file, "w") as output:
            output.write("existing: true\n")
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as kubeconfig:
            kubeconfig.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = kubeconfig.name

        try:
            with (
                patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class,
                patch("krkn_ai.cli.cmd.save_discovery") as save_discovery,
                patch("krkn_ai.cli.cmd.create_prometheus_client"),
                patch(
                    "krkn_ai.cli.cmd.recommend_fitness_queries",
                    return_value=[
                        {
                            "query": "up",
                            "type": "point",
                            "weight": 1,
                            "enabled": True,
                        }
                    ],
                ) as recommend_fitness,
            ):
                mock_manager_class.return_value.discover_components.return_value = (
                    mock_cluster_components
                )
                result = runner.invoke(
                    main,
                    [
                        "discover",
                        "-k",
                        kubeconfig_path,
                        "-o",
                        output_file,
                        "--save-strategy",
                        "merge",
                    ],
                )

            assert result.exit_code == 0
            recommend_fitness.assert_called_once()
            assert save_discovery.call_args.kwargs["fitness_queries"] == [
                {"query": "up", "type": "point", "weight": 1, "enabled": True}
            ]
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_writes_recommended_scenarios_to_file(
        self, mock_cluster_components, temp_output_dir
    ):
        """Fresh discover writes the recommended scenarios to the output file."""
        runner = CliRunner()
        output_file = os.path.join(temp_output_dir, "output.yaml")

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with (
                patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class,
                patch(
                    "krkn_ai.cli.cmd.ScenarioFactory.recommend_enabled_scenarios",
                    return_value={
                        "pvc_scenarios": True,
                        "pod_scenarios": False,
                    },
                ),
            ):
                manager = mock_manager_class.return_value
                manager.discover_components.return_value = mock_cluster_components
                manager.recommend_health_checks.return_value = []
                result = runner.invoke(
                    main, ["discover", "-k", kubeconfig_path, "-o", output_file]
                )

                assert result.exit_code == 0
                data = yaml.safe_load(open(output_file))
                # recommended scenario enabled; an unrecommended one stays off
                assert data["scenario"]["pvc-scenarios"]["enable"] is True
                assert data["scenario"]["pod-scenarios"]["enable"] is False
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_writes_recommended_genetic_params_to_file(
        self, mock_cluster_components, temp_output_dir
    ):
        runner = CliRunner()
        output_file = os.path.join(temp_output_dir, "output.yaml")
        profile = {
            "generations": 7,
            "population_size": 12,
            "tournament_size": 4,
            "composition_rate": 0.3,
            "population_injection_rate": 0.1,
            "generation_saturation": 3,
            "exploration_saturation": 4,
        }

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as kubeconfig:
            kubeconfig.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = kubeconfig.name

        try:
            with (
                patch("krkn_ai.cli.cmd.ClusterManager") as manager_class,
                patch(
                    "krkn_ai.cli.cmd.ScenarioFactory.recommend_enabled_scenarios",
                    return_value={},
                ),
                patch(
                    "krkn_ai.cli.cmd.recommend_genetic_params",
                    return_value=profile,
                ),
                patch("krkn_ai.cli.cmd.create_prometheus_client"),
                patch(
                    "krkn_ai.cli.cmd.recommend_fitness_queries",
                    return_value=[],
                ),
            ):
                manager = manager_class.return_value
                manager.discover_components.return_value = mock_cluster_components
                manager.recommend_health_checks.return_value = []
                result = runner.invoke(
                    main, ["discover", "-k", kubeconfig_path, "-o", output_file]
                )

            assert result.exit_code == 0, result.output
            with open(output_file, encoding="utf-8") as generated:
                genetic = yaml.safe_load(generated)["genetic"]

            assert genetic["generations"] == 7
            assert genetic["population_size"] == 12
            assert genetic["tournament_size"] == 4
            assert genetic["composition_rate"] == 0.3
            assert genetic["population_injection_rate"] == 0.1
            assert genetic["stopping_criteria"]["generation_saturation"] == 3
            assert genetic["stopping_criteria"]["exploration_saturation"] == 4
            assert genetic["mutation_rate"] == 0.7
            assert genetic["scenario_mutation_rate"] == 0.6
            assert genetic["crossover_rate"] == 0.6
            assert genetic["population_injection_size"] == 2
        finally:
            os.unlink(kubeconfig_path)

    @pytest.mark.parametrize(
        "strategy, file_exists, expect_recommend_calls",
        [
            ("skip", False, 1),
            ("skip", True, 0),
            ("overwrite", False, 1),
            ("overwrite", True, 1),
            ("merge", False, 1),
            ("merge", True, 0),
        ],
    )
    def test_discover_recommends_health_checks_only_on_fresh_write(
        self,
        strategy,
        file_exists,
        expect_recommend_calls,
        mock_cluster_components,
        temp_output_dir,
    ):
        """Health-check recommendation runs only on a fresh write, like scenarios."""
        runner = CliRunner()
        output_file = os.path.join(temp_output_dir, "output.yaml")
        if file_exists:
            with open(output_file, "w") as f:
                f.write("existing: true\n")

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with (
                patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class,
                patch("krkn_ai.cli.cmd.save_discovery"),
                patch(
                    "krkn_ai.cli.cmd.ScenarioFactory.recommend_enabled_scenarios",
                    return_value={},
                ),
            ):
                manager = mock_manager_class.return_value
                manager.discover_components.return_value = mock_cluster_components
                manager.recommend_health_checks.return_value = []
                result = runner.invoke(
                    main,
                    [
                        "discover",
                        "-k",
                        kubeconfig_path,
                        "-o",
                        output_file,
                        "--save-strategy",
                        strategy,
                    ],
                )
                assert result.exit_code == 0
                assert (
                    manager.recommend_health_checks.call_count == expect_recommend_calls
                )
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_writes_recommended_health_checks_to_file(
        self, mock_cluster_components, temp_output_dir
    ):
        """Fresh discover writes the recommended health checks to the output file."""
        runner = CliRunner()
        output_file = os.path.join(temp_output_dir, "output.yaml")
        apps = [
            {
                "name": "cart",
                "url": "http://1.2.3.4:80/health",
                "probe": True,
                "active": True,
            }
        ]

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            with (
                patch("krkn_ai.cli.cmd.ClusterManager") as mock_manager_class,
                patch(
                    "krkn_ai.cli.cmd.ScenarioFactory.recommend_enabled_scenarios",
                    return_value={},
                ),
            ):
                manager = mock_manager_class.return_value
                manager.discover_components.return_value = mock_cluster_components
                manager.recommend_health_checks.return_value = apps
                result = runner.invoke(
                    main, ["discover", "-k", kubeconfig_path, "-o", output_file]
                )

                assert result.exit_code == 0
                data = yaml.safe_load(open(output_file))
                assert data["health_checks"]["applications"] == [
                    {"name": "cart", "url": "http://1.2.3.4:80/health"}
                ]
        finally:
            os.unlink(kubeconfig_path)

    def test_discover_rejects_invalid_strategy(self):
        """An unknown --save-strategy value is rejected by click."""
        runner = CliRunner()

        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("apiVersion: v1\nkind: Config")
            kubeconfig_path = f.name

        try:
            result = runner.invoke(
                main,
                ["discover", "-k", kubeconfig_path, "--save-strategy", "bogus"],
            )
            assert result.exit_code != 0
        finally:
            os.unlink(kubeconfig_path)


class TestRunDryRun:
    """Test the --dry-run flag of the run command"""

    def _write_config(self, tmp_path, config_dict=None, text=None):
        config_path = tmp_path / "krkn-ai.yaml"
        if text is not None:
            config_path.write_text(text)
        else:
            config_path.write_text(yaml.safe_dump(config_dict))
        return str(config_path)

    def _valid_config_dict(self):
        return {
            "kubeconfig_file_path": "/tmp/does-not-exist",
            "generations": 2,
            "population_size": 4,
            "baseline": {"enable": True, "duration": 5},
            "fitness_function": {"query": "up"},
            "health_checks": {
                "applications": [{"name": "web", "url": "http://$HOST/health"}]
            },
            "cluster_components": {
                "namespaces": [
                    {
                        "name": "demo",
                        "pods": [
                            {
                                "name": "web-1",
                                "labels": {"app": "web"},
                                "containers": [{"name": "web"}],
                            }
                        ],
                    }
                ],
                "nodes": [],
            },
            "scenario": {"pod_scenarios": {"enable": True}},
        }

    def test_dry_run_simulates_whole_run_offline(self, tmp_path):
        """A dry run completes without a cluster, Prometheus or krknctl and leaves --output untouched"""
        runner = CliRunner()
        config_path = self._write_config(tmp_path, self._valid_config_dict())
        output_dir = tmp_path / "results"

        with (
            patch.dict(os.environ, {}, clear=False),  # undo the mock switches
            patch(
                "krkn_ai.chaos_engines.krkn_runner.create_prometheus_client"
            ) as mock_prom,
            patch("krkn_ai.chaos_engines.krkn_runner.run_shell") as mock_shell,
            patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger,
        ):
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            result = runner.invoke(
                main,
                [
                    "run",
                    "--dry-run",
                    "-c",
                    config_path,
                    "-o",
                    str(output_dir),
                    "-p",
                    "HOST=example.com",
                    "-s",
                    "1",
                ],
            )

        assert result.exit_code == 0, result.output
        mock_prom.assert_not_called()
        mock_shell.assert_not_called()
        assert not output_dir.exists()
        summary = [
            call.args[0] % call.args[1:]
            for call in mock_logger.info.call_args_list
            if "Dry run complete" in call.args[0]
        ]
        assert len(summary) == 1, mock_logger.info.call_args_list
        assert "Scenarios: pod_scenarios" in summary[0]
        assert "Simulated 2 generation(s) with population size 4" in summary[0]

    def test_normal_run_leaves_mock_switches_off(self, tmp_path, minimal_config):
        """Without --dry-run the run must not flip the MOCK environment"""
        runner = CliRunner()
        config_path = self._write_config(tmp_path, self._valid_config_dict())

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("krkn_ai.cli.cmd.read_config_from_file", return_value=minimal_config),
            patch("krkn_ai.cli.cmd.GeneticAlgorithm"),
        ):
            os.environ.pop("MOCK", None)
            os.environ.pop("KRKN_AI_DRY_RUN", None)
            result = runner.invoke(
                main, ["run", "-c", config_path, "-o", str(tmp_path / "out")]
            )
            assert result.exit_code == 0, result.output
            assert "MOCK" not in os.environ
            assert "KRKN_AI_DRY_RUN" not in os.environ

    def test_dry_run_reports_each_schema_error_by_field(self, tmp_path):
        """Schema errors are listed per field instead of as a pydantic dump"""
        runner = CliRunner()
        config = self._valid_config_dict()
        del config["fitness_function"]
        config["wait_duration"] = -1
        config_path = self._write_config(tmp_path, config)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger,
        ):
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            result = runner.invoke(
                main, ["run", "--dry-run", "-c", config_path, "-o", str(tmp_path)]
            )

        assert result.exit_code == 1
        mock_logger.error.assert_called_once()
        error_call = mock_logger.error.call_args
        message = error_call.args[0] % error_call.args[1:]
        assert "2 validation error(s)" in message
        assert "wait_duration:" in message
        assert "fitness_function:" in message

    def test_dry_run_rejects_malformed_yaml(self, tmp_path):
        """Broken YAML is reported as such rather than as a traceback"""
        runner = CliRunner()
        config_path = self._write_config(
            tmp_path, text="kubeconfig_file_path: [unclosed\n"
        )

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger,
        ):
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            result = runner.invoke(
                main, ["run", "--dry-run", "-c", config_path, "-o", str(tmp_path)]
            )

        assert result.exit_code == 1
        mock_logger.error.assert_called_once()
        assert "not valid YAML" in str(mock_logger.error.call_args)

    def test_dry_run_fails_when_no_scenario_is_enabled(self, tmp_path):
        """A schema-valid config with every scenario disabled fails the dry run"""
        runner = CliRunner()
        config = self._valid_config_dict()
        config["scenario"] = {"pod_scenarios": {"enable": False}}
        config_path = self._write_config(tmp_path, config)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger,
        ):
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            result = runner.invoke(
                main, ["run", "--dry-run", "-c", config_path, "-o", str(tmp_path)]
            )

        assert result.exit_code == 1
        mock_logger.error.assert_called_once()
        assert "No scenarios found" in str(mock_logger.error.call_args)

    def test_dry_run_disables_duration_elastic_and_dashboard(self, tmp_path):
        """Wall-clock limits, Elasticsearch and the dashboard are switched off"""
        runner = CliRunner()
        config = self._valid_config_dict()
        config["generations"] = None
        config["duration"] = 3600
        config["elastic"] = {"enable": True, "server": "http://elastic.local"}
        config_path = self._write_config(tmp_path, config)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("krkn_ai.cli.cmd.GeneticAlgorithm") as mock_ga_class,
            patch("krkn_ai.cli.cmd.DashboardManager") as mock_dashboard,
        ):
            mock_ga = Mock(
                valid_scenarios=[("pod_scenarios", Mock)],
                completed_generations=20,
                seen_population={},
            )
            mock_ga_class.return_value = mock_ga
            result = runner.invoke(
                main,
                [
                    "run",
                    "--dry-run",
                    "--monitoring",
                    "-c",
                    config_path,
                    "-o",
                    str(tmp_path),
                    "-p",
                    "HOST=example.com",
                ],
            )

        assert result.exit_code == 0, result.output
        engine_config = mock_ga_class.call_args.kwargs["config"]
        assert engine_config.genetic.duration is None
        assert engine_config.genetic.generations == 20
        assert engine_config.elastic is None
        mock_dashboard.assert_not_called()
        mock_ga.simulate.assert_called_once()

    def test_missing_kubeconfig_override_is_reported(self, tmp_path, minimal_config):
        """A -k path that does not exist is logged instead of silently ignored"""
        runner = CliRunner()
        config_path = self._write_config(tmp_path, self._valid_config_dict())

        with (
            patch(
                "krkn_ai.cli.cmd.read_config_from_file", return_value=minimal_config
            ) as mock_read,
            patch("krkn_ai.cli.cmd.GeneticAlgorithm"),
            patch("krkn_ai.cli.cmd.get_logger") as mock_get_logger,
        ):
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            result = runner.invoke(
                main,
                [
                    "run",
                    "-c",
                    config_path,
                    "-o",
                    str(tmp_path),
                    "-k",
                    "/nonexistent/kubeconfig",
                ],
            )

        assert result.exit_code == 0, result.output
        mock_read.assert_called_once_with(config_path, (), "/nonexistent/kubeconfig")
        warnings = [str(call) for call in mock_logger.warning.call_args_list]
        assert any("/nonexistent/kubeconfig" in entry for entry in warnings), warnings
