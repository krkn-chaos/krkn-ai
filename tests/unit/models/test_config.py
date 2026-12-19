"""
ConfigFile model tests
"""

import pytest
from pydantic import ValidationError

from krkn_ai.models.config import (
    AdaptiveMutation,
    BaselineConfig,
    ConfigFile,
    GeneticAlgorithmConfig,
    FitnessFunction,
    FitnessFunctionType,
    FitnessFunctionItem,
    ParameterValue,
    ScenarioConfig,
    HealthCheckConfig,
    HealthCheckApplicationConfig,
    OutputConfig,
    ClusterComponents,
    ElasticConfig,
    StoppingCriteria,
)
from krkn_ai.models.cluster_components import Namespace, Node


class TestParameterValue:
    def test_public_param(self):
        param = ParameterValue(value="hello")
        assert param.value == "hello"
        assert param.is_private is False

    def test_private_param_from_cli(self):
        param = ParameterValue.from_cli("__SECRET", "token")
        assert param.value == "token"
        assert param.is_private is True

    def test_public_param_from_cli(self):
        param = ParameterValue.from_cli("HOST", "example.com")
        assert param.is_private is False

    def test_private_serializes_to_redacted(self):
        param = ParameterValue.from_cli("__TOKEN", "real-secret")
        assert param.model_dump() == "***"

    def test_public_serializes_to_value(self):
        param = ParameterValue.from_cli("HOST", "example.com")
        assert param.model_dump() == "example.com"


class TestConfigFile:
    """Test ConfigFile model validation and default values"""

    def test_config_file_creation(self):
        """Test ConfigFile with minimal required fields and with all fields"""
        cluster = ClusterComponents(namespaces=[], nodes=[])

        # Test minimal required fields
        config_min = ConfigFile(
            kubeconfig_file_path="/path/to/kubeconfig",
            fitness_function=FitnessFunction(query="test_query"),
            cluster_components=cluster,
        )
        assert config_min.kubeconfig_file_path == "/path/to/kubeconfig"
        assert config_min.fitness_function.query == "test_query"
        assert config_min.genetic.generations == 20
        assert config_min.genetic.population_size == 10
        assert config_min.parameters == {}
        assert isinstance(config_min.scenario, ScenarioConfig)
        assert isinstance(config_min.health_checks, HealthCheckConfig)
        assert isinstance(config_min.output, OutputConfig)
        assert config_min.elastic is None

        # Test with all fields
        cluster_full = ClusterComponents(
            namespaces=[Namespace(name="test-ns")], nodes=[Node(name="test-node")]
        )
        fitness = FitnessFunction(
            query="up{job='test'}",
            type=FitnessFunctionType.range,
            include_krkn_failure=False,
        )
        scenario_config = ScenarioConfig(**{"pod-scenarios": {"enable": True}})
        config = ConfigFile(
            kubeconfig_file_path="/path/to/kubeconfig",
            parameters={"key1": ParameterValue(value="value1")},
            genetic=GeneticAlgorithmConfig(generations=50, population_size=20),
            fitness_function=fitness,
            scenario=scenario_config,
            health_checks=HealthCheckConfig(
                stop_watcher_on_failure=True,
                applications=[
                    HealthCheckApplicationConfig(
                        name="app1", url="http://localhost:8080/health"
                    )
                ],
            ),
            output=OutputConfig(result_name_fmt="gen_%g_scenario_%s.yaml"),
            elastic=ElasticConfig(enable=True, server="https://elastic.example.com"),
            cluster_components=cluster_full,
        )
        assert config.genetic.generations == 50
        assert config.genetic.population_size == 20
        assert config.parameters["key1"].value == "value1"
        assert config.scenario.pod_scenarios.enable is True
        assert len(config.health_checks.applications) == 1
        assert config.elastic is not None
        assert config.elastic.enable is True
        assert str(config.elastic.server) == "https://elastic.example.com/"

    def test_config_missing_required_fields_raises_error(self):
        """Test that missing required fields raise ValidationError"""
        with pytest.raises(ValidationError):
            ConfigFile()

        with pytest.raises(ValidationError):
            ConfigFile(kubeconfig_file_path="/path/to/kubeconfig")

        with pytest.raises(ValidationError):
            ConfigFile(
                kubeconfig_file_path="/path/to/kubeconfig",
                fitness_function=FitnessFunction(query="test"),
            )


class TestFitnessFunction:
    """Test FitnessFunction model validation"""

    def test_fitness_function_creation(self):
        """Test FitnessFunction with query field and with items list"""
        # Test with query field
        fitness_query = FitnessFunction(
            query="up{job='test'}", type=FitnessFunctionType.point
        )
        assert fitness_query.query == "up{job='test'}"
        assert fitness_query.type == FitnessFunctionType.point
        assert fitness_query.include_krkn_failure is True
        assert fitness_query.items == []

        # Test with items list
        fitness_items = FitnessFunction(
            items=[
                FitnessFunctionItem(
                    query="cpu_usage", type=FitnessFunctionType.range, weight=0.5
                ),
                FitnessFunctionItem(query="memory_usage", weight=0.3),
            ]
        )
        assert len(fitness_items.items) == 2
        assert fitness_items.items[0].query == "cpu_usage"
        assert fitness_items.items[0].weight == 0.5

    def test_fitness_function_requires_query_or_items(self):
        """Test that FitnessFunction requires at least query or items"""
        with pytest.raises(ValidationError, match="at least one fitness function"):
            FitnessFunction()

    def test_fitness_function_item_weight_validation(self):
        """Weights are non-negative coefficients, not percentages."""
        # Valid weights
        item1 = FitnessFunctionItem(query="test", weight=0.0)
        item2 = FitnessFunctionItem(query="test", weight=1.0)
        item3 = FitnessFunctionItem(query="test", weight=8.0)
        assert item1.weight == 0.0
        assert item2.weight == 1.0
        assert item3.weight == 8.0

        # Invalid weights
        with pytest.raises(ValidationError, match="finite non-negative"):
            FitnessFunctionItem(query="test", weight=-0.1)

    def test_fitness_function_item_auto_id(self):
        """Test that FitnessFunctionItem gets auto-incremented IDs"""
        item1 = FitnessFunctionItem(query="test1")
        item2 = FitnessFunctionItem(query="test2")
        item3 = FitnessFunctionItem(query="test3")
        assert item1.id < item2.id < item3.id


class TestHealthCheckConfig:
    """Test HealthCheckConfig model"""

    def test_health_check_config_creation(self):
        """Test HealthCheckConfig and HealthCheckApplicationConfig with defaults and custom values"""
        # Test HealthCheckConfig defaults
        config = HealthCheckConfig()
        assert config.stop_watcher_on_failure is False
        assert config.stop_timeout == 5.0
        assert config.applications == []

        custom_config = HealthCheckConfig(stop_timeout=0.25)
        assert custom_config.stop_timeout == 0.25

        # Test HealthCheckApplicationConfig with defaults and custom values
        app = HealthCheckApplicationConfig(
            name="test-app", url="http://localhost:8080/health"
        )
        assert app.name == "test-app"
        assert str(app.url) == "http://localhost:8080/health"
        assert app.status_code == 200
        assert app.timeout == 4
        assert app.interval == 2

    def test_health_check_config_headers(self):
        """Test optional headers field on both health check config models"""
        # HealthCheckConfig global headers
        config = HealthCheckConfig(headers={"Authorization": "Bearer ${TOKEN}"})
        assert config.headers == {"Authorization": "Bearer ${TOKEN}"}

        assert HealthCheckConfig().headers is None

        # HealthCheckApplicationConfig per-endpoint headers
        app = HealthCheckApplicationConfig(
            name="api",
            url="http://localhost:8080/health",
            headers={"X-Custom": "value"},
        )
        assert app.headers == {"X-Custom": "value"}

        app_no_headers = HealthCheckApplicationConfig(
            name="api", url="http://localhost:8080/health"
        )
        assert app_no_headers.headers is None

    @pytest.mark.parametrize("field", ["timeout", "interval"])
    @pytest.mark.parametrize("bad", [0, -1])
    def test_health_check_timing_rejects_non_positive(self, field, bad):
        """timeout <= 0 fails every request; interval <= 0 polls in a tight loop"""
        with pytest.raises(ValidationError, match=field):
            HealthCheckApplicationConfig(
                name="api", url="http://localhost:8080/health", **{field: bad}
            )

    def test_health_check_timing_accepts_positive(self):
        app = HealthCheckApplicationConfig(
            name="api", url="http://localhost:8080/health", timeout=1, interval=1
        )
        assert (app.timeout, app.interval) == (1, 1)


class TestElasticConfig:
    """Test ElasticConfig credential validation"""

    @pytest.mark.parametrize("field", ["username", "password"])
    @pytest.mark.parametrize("value", ['ab"cd', "secret\\", 'p"a"ss'])
    def test_rejects_quote_or_backslash_when_enabled(self, field, value):
        """krkn-hub can't load these inside its double-quoted YAML values"""
        with pytest.raises(ValidationError, match=f"ElasticConfig.{field} must not"):
            ElasticConfig(
                enable=True, server="https://elastic.example.com", **{field: value}
            )

    def test_accepts_other_special_characters(self):
        """Characters that are safe in a double-quoted YAML value are kept"""
        config = ElasticConfig(
            enable=True,
            server="https://elastic.example.com",
            username="it's me",
            password="p@ss $word;&",
        )

        assert config.username == "it's me"
        assert config.password == "p@ss $word;&"

    def test_not_checked_when_disabled(self):
        """Credentials are unused, so not validated, when ES is disabled"""
        config = ElasticConfig(enable=False, password='ab"cd')

        assert config.password == 'ab"cd'


class TestOutputConfig:
    """Test OutputConfig model"""

    def test_output_config_creation(self):
        """Test OutputConfig with default and custom format strings"""
        # Test default format strings
        config_default = OutputConfig()
        assert config_default.result_name_fmt == "scenario_%s.yaml"
        assert config_default.graph_name_fmt == "scenario_%s.png"
        assert config_default.log_name_fmt == "scenario_%s.log"

        # Test custom format strings
        config = OutputConfig(
            result_name_fmt="gen_%g_scenario_%s.yaml",
            graph_name_fmt="gen_%g_scenario_%s.png",
            log_name_fmt="gen_%g_scenario_%s.log",
        )
        assert "%g" in config.result_name_fmt
        assert "%s" in config.result_name_fmt

    @pytest.mark.parametrize(
        "field_name",
        ["result_name_fmt", "graph_name_fmt", "log_name_fmt"],
    )
    def test_output_config_rejects_fmt_without_scenario_id(self, field_name):
        """Format strings without %s must be rejected so scenarios don't collide on filenames"""
        with pytest.raises(ValidationError, match="%s"):
            OutputConfig(**{field_name: "gen_%g_scenario.yaml"})

    def test_output_config_accepts_fmt_with_scenario_id(self):
        """Format strings containing %s are accepted regardless of other placeholders"""
        config = OutputConfig(
            result_name_fmt="gen_%g_%s.yaml",
            graph_name_fmt="%s.png",
            log_name_fmt="%c_%s.log",
        )
        assert config.result_name_fmt == "gen_%g_%s.yaml"
        assert config.graph_name_fmt == "%s.png"
        assert config.log_name_fmt == "%c_%s.log"


class TestStoppingCriteria:
    """Test StoppingCriteria model"""

    def test_stopping_criteria_defaults(self):
        """Test StoppingCriteria default values"""
        criteria = StoppingCriteria()
        assert criteria.fitness_threshold is None
        assert criteria.generation_saturation is None

    def test_stopping_criteria_with_fitness_threshold(self):
        """Test StoppingCriteria with fitness_threshold set"""
        criteria = StoppingCriteria(fitness_threshold=100.0)
        assert criteria.fitness_threshold == 100.0
        assert criteria.generation_saturation is None

    def test_stopping_criteria_with_generation_saturation(self):
        """Test StoppingCriteria with generation_saturation set"""
        criteria = StoppingCriteria(generation_saturation=5)
        assert criteria.fitness_threshold is None
        assert criteria.generation_saturation == 5

    def test_stopping_criteria_with_all_fields(self):
        """Test StoppingCriteria with all fields set"""
        criteria = StoppingCriteria(fitness_threshold=200.0, generation_saturation=10)
        assert criteria.fitness_threshold == 200.0
        assert criteria.generation_saturation == 10

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.001])
    def test_saturation_threshold_rejects_non_finite_or_negative(self, bad):
        with pytest.raises(
            ValidationError,
            match="saturation_threshold must be a finite non-negative number",
        ):
            StoppingCriteria(saturation_threshold=bad)

    def test_saturation_threshold_accepts_valid(self):
        assert StoppingCriteria(saturation_threshold=0.0).saturation_threshold == 0.0
        assert StoppingCriteria(saturation_threshold=0.01).saturation_threshold == 0.01

    def test_config_file_includes_stopping_criteria(self):
        """Test that ConfigFile includes stopping_criteria field"""
        cluster = ClusterComponents(namespaces=[], nodes=[])
        config = ConfigFile(
            kubeconfig_file_path="/path/to/kubeconfig",
            fitness_function=FitnessFunction(query="test_query"),
            cluster_components=cluster,
            genetic=GeneticAlgorithmConfig(
                stopping_criteria=StoppingCriteria(
                    fitness_threshold=150.0, generation_saturation=3
                ),
            ),
        )
        assert config.genetic.stopping_criteria.fitness_threshold == 150.0
        assert config.genetic.stopping_criteria.generation_saturation == 3

    def test_config_file_stopping_criteria_default(self):
        """Test that ConfigFile has default StoppingCriteria"""
        cluster = ClusterComponents(namespaces=[], nodes=[])
        config = ConfigFile(
            kubeconfig_file_path="/path/to/kubeconfig",
            fitness_function=FitnessFunction(query="test_query"),
            cluster_components=cluster,
        )
        assert isinstance(config.genetic.stopping_criteria, StoppingCriteria)
        assert config.genetic.stopping_criteria.fitness_threshold is None
        assert config.genetic.stopping_criteria.generation_saturation is None

    def test_backward_compat_flat_ga_fields(self):
        """Test that old-format flat GA fields are auto-migrated"""
        data = {
            "kubeconfig_file_path": "/path/to/kubeconfig",
            "fitness_function": {"query": "test_query"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "generations": 50,
            "population_size": 20,
            "mutation_rate": 0.8,
            "stopping_criteria": {"fitness_threshold": 100.0},
        }
        config = ConfigFile.model_validate(data)
        assert config.algorithm.value == "genetic"
        assert config.genetic.generations == 50
        assert config.genetic.population_size == 20
        assert config.genetic.mutation_rate == 0.8
        assert config.genetic.stopping_criteria.fitness_threshold == 100.0


# ---------------------------------------------------------------------------
# GeneticAlgorithmConfig validation
# ---------------------------------------------------------------------------


class TestGeneticAlgorithmConfigValidation:
    """Tests for GeneticAlgorithmConfig field constraints."""

    RATE_FIELDS = [
        "mutation_rate",
        "scenario_mutation_rate",
        "crossover_rate",
        "composition_rate",
        "population_injection_rate",
    ]

    @pytest.mark.parametrize("field", RATE_FIELDS)
    def test_rate_accepts_boundaries(self, field):
        assert getattr(GeneticAlgorithmConfig(**{field: 0.0}), field) == 0.0
        assert getattr(GeneticAlgorithmConfig(**{field: 1.0}), field) == 1.0

    @pytest.mark.parametrize("field", RATE_FIELDS)
    @pytest.mark.parametrize("bad", [-0.1, 1.5, 99.0])
    def test_rate_rejects_out_of_range(self, field, bad):
        with pytest.raises(ValidationError):
            GeneticAlgorithmConfig(**{field: bad})

    def test_population_size_accepts_minimum(self):
        assert GeneticAlgorithmConfig(population_size=2).population_size == 2

    @pytest.mark.parametrize("bad", [1, 0, -5])
    def test_population_size_rejects_below_2(self, bad):
        with pytest.raises(ValidationError):
            GeneticAlgorithmConfig(population_size=bad)

    def test_population_injection_size_accepts_minimum(self):
        assert (
            GeneticAlgorithmConfig(
                population_injection_size=1
            ).population_injection_size
            == 1
        )

    @pytest.mark.parametrize("bad", [0, -1])
    def test_population_injection_size_rejects_below_1(self, bad):
        with pytest.raises(ValidationError):
            GeneticAlgorithmConfig(population_injection_size=bad)

    def test_tournament_size_accepts_minimum(self):
        assert GeneticAlgorithmConfig(tournament_size=1).tournament_size == 1

    @pytest.mark.parametrize("bad", [0, -1])
    def test_tournament_size_rejects_below_1(self, bad):
        with pytest.raises(ValidationError):
            GeneticAlgorithmConfig(tournament_size=bad)

    def test_generations_accepts_positive(self):
        assert GeneticAlgorithmConfig(generations=1).generations == 1

    def test_generations_accepts_none_when_duration_set(self):
        assert (
            GeneticAlgorithmConfig(generations=None, duration=3600).generations is None
        )

    def test_duration_accepts_none_when_generations_set(self):
        assert GeneticAlgorithmConfig(generations=20, duration=None).duration is None

    def test_rejects_when_generations_and_duration_both_none(self):
        with pytest.raises(
            ValidationError,
            match="At least one of 'generations' or 'duration' must be set",
        ):
            GeneticAlgorithmConfig(generations=None)

        with pytest.raises(
            ValidationError,
            match="At least one of 'generations' or 'duration' must be set",
        ):
            GeneticAlgorithmConfig(generations=None, duration=None)

    def test_rejects_when_generations_none_even_if_stopping_criteria_set(self):
        criteria = StoppingCriteria(generation_saturation=5, fitness_threshold=90.0)
        with pytest.raises(
            ValidationError,
            match="At least one of 'generations' or 'duration' must be set",
        ):
            GeneticAlgorithmConfig(generations=None, stopping_criteria=criteria)

    @pytest.mark.parametrize("bad", [0, -10])
    def test_generations_rejects_non_positive(self, bad):
        with pytest.raises(ValidationError):
            GeneticAlgorithmConfig(generations=bad)

    def test_duration_accepts_positive(self):
        assert GeneticAlgorithmConfig(duration=3600).duration == 3600

    def test_duration_accepts_none(self):
        assert GeneticAlgorithmConfig(duration=None).duration is None

    @pytest.mark.parametrize("bad", [0, -60])
    def test_duration_rejects_non_positive(self, bad):
        with pytest.raises(ValidationError):
            GeneticAlgorithmConfig(duration=bad)

    def test_defaults_pass_validation(self):
        config = GeneticAlgorithmConfig()
        assert config.population_size == 10
        assert config.generations == 20


# ---------------------------------------------------------------------------
# AdaptiveMutation validation
# ---------------------------------------------------------------------------


class TestAdaptiveMutationValidation:
    """Tests for AdaptiveMutation field constraints."""

    @pytest.mark.parametrize("field", ["min", "max"])
    def test_rate_accepts_boundaries(self, field):
        kwargs = {"min": 0.0, "max": 1.0, **{field: 0.0 if field == "min" else 1.0}}
        am = AdaptiveMutation(**kwargs)
        assert getattr(am, field) == kwargs[field]

    @pytest.mark.parametrize("field", ["min", "max"])
    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_rate_rejects_out_of_range(self, field, bad):
        with pytest.raises(ValidationError):
            AdaptiveMutation(**{field: bad})

    def test_min_equals_max_rejected_when_enabled(self):
        with pytest.raises(ValidationError, match="must be less than"):
            AdaptiveMutation(enable=True, min=0.5, max=0.5)

    def test_min_greater_than_max_rejected_when_enabled(self):
        with pytest.raises(ValidationError, match="must be less than"):
            AdaptiveMutation(enable=True, min=0.9, max=0.1)

    def test_min_equals_max_allowed_when_disabled(self):
        am = AdaptiveMutation(enable=False, min=0.5, max=0.5)
        assert am.min == 0.5

    def test_generations_accepts_positive(self):
        assert AdaptiveMutation(generations=1).generations == 1

    @pytest.mark.parametrize("bad", [0, -5])
    def test_generations_rejects_non_positive(self, bad):
        with pytest.raises(ValidationError):
            AdaptiveMutation(generations=bad)


# ---------------------------------------------------------------------------
# BaselineConfig validation
# ---------------------------------------------------------------------------


class TestBaselineConfigValidation:
    """Tests for BaselineConfig.duration constraint."""

    def test_duration_accepts_positive(self):
        assert BaselineConfig(duration=120).duration == 120

    @pytest.mark.parametrize("bad", [0, -10])
    def test_duration_rejects_non_positive(self, bad):
        with pytest.raises(ValidationError):
            BaselineConfig(duration=bad)


# ---------------------------------------------------------------------------
# ConfigFile.wait_duration validation
# ---------------------------------------------------------------------------


class TestConfigFileWaitDurationValidation:
    """Tests for ConfigFile.wait_duration constraint."""

    def _make_config(self, **overrides):
        defaults = {
            "kubeconfig_file_path": "/path/to/kubeconfig",
            "fitness_function": FitnessFunction(query="up"),
            "cluster_components": ClusterComponents(namespaces=[], nodes=[]),
        }
        defaults.update(overrides)
        return ConfigFile(**defaults)

    def test_wait_duration_accepts_zero(self):
        assert self._make_config(wait_duration=0).wait_duration == 0

    def test_wait_duration_rejects_negative(self):
        with pytest.raises(ValidationError):
            self._make_config(wait_duration=-1)


class TestUnknownConfigKeys:
    """A misspelled key must fail loudly instead of silently using the default."""

    @staticmethod
    def _load(tmp_path, body):
        from krkn_ai.utils.fs import read_config_from_file

        kubeconfig = tmp_path / "kubeconfig"
        kubeconfig.write_text("")
        path = tmp_path / "krkn-ai.yaml"
        path.write_text(
            f"kubeconfig_file_path: {kubeconfig}\n"
            "fitness_function:\n  query: up\n"
            "cluster_components:\n  namespaces: []\n" + body
        )
        return read_config_from_file(str(path))

    @pytest.mark.parametrize(
        "body, key",
        [
            ("genetic:\n  populaton_size: 40\n", "populaton_size"),
            ("genetic:\n  stopping_criteria:\n    fitnes_threshold: 90\n", "fitnes"),
            ("genetic:\n  adaptive_mutation:\n    enabled: true\n", "enabled"),
            ("scenario:\n  pod-scenario:\n    enable: true\n", "pod-scenario"),
            ("generations: 3\ngenetic:\n  population_size: 4\n", "generations"),
            ("wait_durration: 5\n", "wait_durration"),
        ],
    )
    def test_unknown_key_is_rejected(self, tmp_path, body, key):
        with pytest.raises(ValidationError, match=key):
            self._load(tmp_path, body)

    def test_known_keys_and_aliases_still_load(self, tmp_path):
        config = self._load(
            tmp_path,
            "genetic:\n  population_size: 4\n"
            "scenario:\n  pod-scenarios:\n    enable: true\n  node_cpu_hog:\n    enable: true\n",
        )
        assert config.genetic.population_size == 4
        assert config.scenario.pod_scenarios.enable
        assert config.scenario.node_cpu_hog.enable
