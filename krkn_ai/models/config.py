import datetime
import math
from enum import Enum
from typing import Dict, List, Optional, Union
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
    AnyHttpUrl,
)
import krkn_ai.constants as const
from krkn_ai.models.cluster_components import ClusterComponents
from krkn_ai.utils import id_generator


class ParameterValue(BaseModel):
    value: str
    is_private: bool = False

    @model_serializer
    def serialize(self) -> str:
        return "***" if self.is_private else self.value

    @classmethod
    def from_cli(cls, key: str, raw: str) -> "ParameterValue":
        return cls(value=raw, is_private=key.startswith("__"))


class PodScenarioConfig(BaseModel):
    enable: bool = False


class AppOutageScenarioConfig(BaseModel):
    enable: bool = False


class ContainerScenarioConfig(BaseModel):
    enable: bool = False


class NodeHogScenarioConfig(BaseModel):
    enable: bool = False


class TimeScenarioConfig(BaseModel):
    enable: bool = False


class NetworkScenarioConfig(BaseModel):
    enable: bool = False


class DnsOutageScenarioConfig(BaseModel):
    enable: bool = False


class SynFloodScenarioConfig(BaseModel):
    enable: bool = False


class PVCScenarioConfig(BaseModel):
    enable: bool = False


class KubevirtScenarioConfig(BaseModel):
    enable: bool = False


class StorageThrottleScenarioConfig(BaseModel):
    enable: bool = False


class ServiceDisruptionScenarioConfig(BaseModel):
    enable: bool = False


class BaselineConfig(BaseModel):
    enable: bool = True
    duration: int = Field(default=60 * 2, gt=0)


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    application_outages: Optional[AppOutageScenarioConfig] = Field(
        alias="application-outages", default=None
    )
    pod_scenarios: Optional[PodScenarioConfig] = Field(
        alias="pod-scenarios", default=None
    )
    container_scenarios: Optional[ContainerScenarioConfig] = Field(
        alias="container-scenarios", default=None
    )
    node_cpu_hog: Optional[NodeHogScenarioConfig] = Field(
        alias="node-cpu-hog", default=None
    )
    node_memory_hog: Optional[NodeHogScenarioConfig] = Field(
        alias="node-memory-hog", default=None
    )
    node_io_hog: Optional[NodeHogScenarioConfig] = Field(
        alias="node-io-hog", default=None
    )
    time_scenarios: Optional[TimeScenarioConfig] = Field(
        alias="time-scenarios", default=None
    )
    network_scenarios: Optional[NetworkScenarioConfig] = Field(
        alias="network-scenarios", default=None
    )
    dns_outage: Optional[DnsOutageScenarioConfig] = Field(
        alias="dns-outage", default=None
    )
    syn_flood: Optional[SynFloodScenarioConfig] = Field(alias="syn-flood", default=None)
    pvc_scenarios: Optional[PVCScenarioConfig] = Field(
        alias="pvc-scenarios", default=None
    )
    kubevirt_scenarios: Optional[KubevirtScenarioConfig] = Field(
        alias="kubevirt-scenarios", default=None
    )
    storage_throttle: Optional[StorageThrottleScenarioConfig] = Field(
        alias="storage-throttle", default=None
    )
    service_disruption: Optional[ServiceDisruptionScenarioConfig] = Field(
        alias="service-disruption", default=None
    )


class FitnessFunctionType(str, Enum):
    point = "point"
    range = "range"


class SelectionStrategy(str, Enum):
    roulette = "roulette"
    tournament = "tournament"


auto_id = id_generator()


class FitnessFunctionItem(BaseModel):
    id: int = Field(default_factory=lambda: next(auto_id))  # Auto-increment ID
    query: str  # PromQL
    type: FitnessFunctionType = FitnessFunctionType.point
    weight: float = 1.0

    @field_validator("weight", mode="after")
    @classmethod
    def is_non_negative_finite(cls, value: float) -> float:
        """Accept arbitrary non-negative coefficients for relative weighting."""
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{value} must be a finite non-negative weight")
        return value


class FitnessFunction(BaseModel):
    query: Union[str, None] = None  # PromQL
    type: FitnessFunctionType = FitnessFunctionType.point
    include_krkn_failure: bool = True
    include_health_check_failure: bool = True
    include_health_check_response_time: bool = True
    items: List[FitnessFunctionItem] = []

    @model_validator(mode="before")
    @classmethod
    def assign_missing_item_ids(cls, value):
        """Assign missing IDs before Pydantic creates the item models."""
        if not isinstance(value, dict) or not isinstance(
            value.get("items"), (list, tuple)
        ):
            return value

        items = list(value["items"])
        used_ids = set()
        for item in items:
            if isinstance(item, dict) and "id" in item:
                try:
                    used_ids.add(int(item["id"]))
                except (TypeError, ValueError, OverflowError):
                    # Ignoring here so that FitnessFunctionItem reports invalid ID values.
                    pass
            elif (
                isinstance(item, FitnessFunctionItem)
                and "id" in item.model_fields_set
            ):
                used_ids.add(item.id)

        assigned_items = []

        def next_unused_id():
            item_id = next(auto_id)
            while item_id in used_ids:
                item_id = next(auto_id)
            used_ids.add(item_id)
            return item_id

        for item in items:
            if isinstance(item, dict):
                if "id" not in item:
                    item = {**item, "id": next_unused_id()}
            # Prebuilt items already have an ID; updating it here only if it
            # conflicts with a manually set ID.
            elif isinstance(item, FitnessFunctionItem):
                if "id" not in item.model_fields_set:
                    if item.id in used_ids:
                        item = item.model_copy(update={"id": next_unused_id()})
                    else:
                        used_ids.add(item.id)
            assigned_items.append(item)

        return {**value, "items": assigned_items}

    @property
    def scoring_items(self) -> List[FitnessFunctionItem]:
        """Return the active queries without changing the supplied config."""
        if self.query is not None:
            return [FitnessFunctionItem(id=0, query=self.query, type=self.type)]
        return self.items

    @property
    def num_components(self) -> int:
        return sum(
            [
                bool(self.query or self.items),
                self.include_krkn_failure,
                self.include_health_check_failure,
                self.include_health_check_response_time,
            ]
        )

    @model_validator(mode="after")
    def check_fitness_definition_exists(self):
        """Validates whether there is at least one fitness function is defined."""
        if self.query is None and len(self.items) == 0:
            raise ValueError(
                "Please define at least one fitness function in query or items."
            )

        return self

    @model_validator(mode="after")
    def validate_unique_item_ids(self):
        """Each fitness item ID must be unique for score attribution."""
        seen_ids = set()
        duplicate_ids = set()
        for item in self.items:
            if item.id in seen_ids:
                duplicate_ids.add(item.id)
            seen_ids.add(item.id)

        if duplicate_ids:
            duplicate_ids = sorted(duplicate_ids)
            formatted_ids = ", ".join(str(item_id) for item_id in duplicate_ids)
            raise ValueError(
                f"Duplicate fitness item {'ID' if len(duplicate_ids) == 1 else 'IDs'} found: {formatted_ids}. "
                "Each fitness item must have a unique ID."
            )
        return self


class HealthCheckApplicationConfig(BaseModel):
    """
    Health check configuration for the application.
    This is used to check the health of the application.
    """

    name: str
    url: AnyHttpUrl
    status_code: int = 200  # Expected status code
    # requests rejects a timeout <= 0 before sending, so every check would
    # fail; an interval <= 0 makes the watcher poll the app in a tight loop.
    timeout: int = Field(default=4, gt=0)  # in seconds
    interval: int = Field(default=2, gt=0)  # in seconds
    headers: Optional[Dict[str, str]] = None


class HealthCheckConfig(BaseModel):
    stop_watcher_on_failure: bool = False
    stop_timeout: float = Field(default=5.0, ge=0)  # in seconds
    applications: List[HealthCheckApplicationConfig] = []
    headers: Optional[Dict[str, str]] = None


class OutputConfig(BaseModel):
    """
    Configuration for output file naming formats.

    Supports parameterized string values:
    - %g: Generation ID
    - %s: Scenario ID
    - %c: Scenario Name (e.g: pod_scenarios)
    """

    result_name_fmt: str = "scenario_%s.yaml"
    graph_name_fmt: str = "scenario_%s.png"
    log_name_fmt: str = "scenario_%s.log"

    @field_validator("result_name_fmt", "graph_name_fmt", "log_name_fmt", mode="after")
    @classmethod
    def requires_scenario_id_placeholder(cls, value: str, info) -> str:
        if "%s" not in value:
            field_name = info.field_name
            raise ValueError(
                f"{field_name} must include the %s (scenario ID) placeholder "
                f"so every scenario produces a uniquely named file. "
                f"Got: '{value}'. Please check the '{field_name}' parameter "
                f"in your krkn-ai config file."
            )
        return value


class ElasticConfig(BaseModel):
    """
    Configuration for Elasticsearch integration.
    Stores Krkn-AI run results, fitness scores, and genetic algorithm configuration.
    """

    enable: bool = False  # Enable Elasticsearch integration
    server: Optional[AnyHttpUrl] = (
        None  # Elasticsearch URL (e.g., https://elasticsearch.example.com)
    )
    port: int = 9200  # Elasticsearch port
    username: str = ""  # Elasticsearch username
    password: str = Field(exclude=True, default="")  # Elasticsearch password
    index: str = "krkn-ai-metrics"  # Index name for storing Krkn-AI results
    verify_certs: bool = True  # Verify SSL certificates

    @model_validator(mode="after")
    def server_required_when_enabled(self) -> "ElasticConfig":
        if self.enable and self.server is None:
            raise ValueError(
                "ElasticConfig.server must be set when enable=True. "
                "Please provide a valid Elasticsearch URL."
            )
        return self

    @model_validator(mode="after")
    def credentials_fit_krkn_hub_config(self) -> "ElasticConfig":
        # krkn-hub substitutes these into double-quoted YAML values
        # (password: "$ES_PASSWORD") without escaping them.
        if self.enable:
            for field in ("username", "password"):
                if any(char in getattr(self, field) for char in '"\\'):
                    raise ValueError(
                        f"ElasticConfig.{field} must not contain '\"' or '\\': "
                        "krkn-hub writes it into a double-quoted YAML value "
                        "without escaping, so the scenario config would not load."
                    )
        return self


class HealthCheckResult(BaseModel):
    name: str
    timestamp: str = Field(default_factory=lambda: datetime.datetime.now().isoformat())
    response_time: float  # in seconds
    status_code: int  # actual status code
    success: bool  # True if status code is as expected
    error: Optional[str] = None  # Error message if the status code is not as expected


class AdaptiveMutation(BaseModel):
    enable: bool = False
    min: float = Field(default=0.05, ge=0.0, le=1.0)
    max: float = Field(default=0.9, ge=0.0, le=1.0)
    threshold: float = 0.1
    generations: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def validate_min_less_than_max(self):
        if self.enable and self.min >= self.max:
            raise ValueError(
                f"adaptive_mutation.min ({self.min}) must be less than "
                f"adaptive_mutation.max ({self.max})"
            )
        return self


class StoppingCriteria(BaseModel):
    """
    Configuration for stopping criteria that control when the genetic algorithm terminates.

    Multiple criteria can be set simultaneously - the algorithm stops when ANY criterion is met.

    Attributes:
        fitness_threshold: Stop when best fitness score reaches or exceeds this value.
            Set to None to disable this criterion.
        generation_saturation: Stop if the best fitness score does not improve for this
            many consecutive generations. Set to None to disable this criterion.
        exploration_saturation: Stop if no new unique scenarios are discovered for this
            many consecutive generations (limit of exploration reached).
            Set to None to disable this criterion.
    """

    fitness_threshold: Optional[float] = None  # Stop when fitness score >= threshold
    generation_saturation: Optional[int] = (
        None  # Stop if no improvement for N generations
    )
    exploration_saturation: Optional[int] = (
        None  # Stop if no new scenarios for N generations
    )
    saturation_threshold: float = (
        0.0001  # Minimum improvement threshold for generation saturation
    )

    @field_validator("saturation_threshold", mode="after")
    @classmethod
    def validate_saturation_threshold(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                "saturation_threshold must be a finite non-negative number."
            )
        return value

    @field_validator("generation_saturation", "exploration_saturation", mode="after")
    @classmethod
    def validate_positive_int(cls, value: Optional[int], info) -> Optional[int]:
        if value is not None and value <= 0:
            field_name = info.field_name
            raise ValueError(
                f"{field_name} must be a positive integer greater than 0. "
                f"Please check the '{field_name}' parameter in your krkn-ai config file."
            )
        return value


class AlgorithmType(str, Enum):
    genetic = "genetic"


class GeneticAlgorithmConfig(BaseModel):
    generations: Optional[int] = 20
    duration: Optional[int] = None
    population_size: int = Field(default=10, ge=2)
    mutation_rate: float = Field(default=const.MUTATION_RATE, ge=0.0, le=1.0)
    scenario_mutation_rate: float = Field(
        default=const.SCENARIO_MUTATION_RATE, ge=0.0, le=1.0
    )
    crossover_rate: float = Field(default=const.CROSSOVER_RATE, ge=0.0, le=1.0)
    composition_rate: float = Field(default=0, ge=0.0, le=1.0)
    selection_strategy: SelectionStrategy = SelectionStrategy.tournament
    tournament_size: int = Field(default=6, ge=1)
    population_injection_rate: float = Field(
        default=const.POPULATION_INJECTION_RATE, ge=0.0, le=1.0
    )
    population_injection_size: int = Field(
        default=const.POPULATION_INJECTION_SIZE, ge=1
    )
    adaptive_mutation: AdaptiveMutation = AdaptiveMutation()
    stopping_criteria: StoppingCriteria = StoppingCriteria()

    @field_validator("generations", "duration", mode="after")
    @classmethod
    def validate_positive_when_set(cls, value: Optional[int], info) -> Optional[int]:
        if value is not None and value <= 0:
            raise ValueError(
                f"{info.field_name} must be a positive integer when set, got {value}"
            )
        return value

    @model_validator(mode="after")
    def validate_stopping_limit(self) -> "GeneticAlgorithmConfig":
        if self.generations is None and self.duration is None:
            raise ValueError("At least one of 'generations' or 'duration' must be set.")
        return self


class ConfigFile(BaseModel):
    kubeconfig_file_path: str  # Path to kubeconfig
    parameters: Dict[str, ParameterValue] = {}

    seed: Optional[int] = None  # Optional: Random seed for reproducible runs

    wait_duration: int = Field(
        default=const.WAIT_DURATION, ge=0
    )  # Time to wait after each scenario run (Default: 120 seconds)

    fitness_function: FitnessFunction
    health_checks: HealthCheckConfig = HealthCheckConfig()

    baseline: BaselineConfig = BaselineConfig()
    scenario: ScenarioConfig = ScenarioConfig()

    # Opt-in gate for scenarios with a cluster-critical blast radius (e.g.
    # service disruption, which deletes whole namespaces). Such scenarios are
    # skipped unless this is explicitly set to true, even when their own
    # ``enable`` flag is on.
    allow_dangerous_scenarios: bool = False

    output: OutputConfig = OutputConfig()

    elastic: Optional[ElasticConfig] = None  # Elasticsearch configuration

    cluster_components: ClusterComponents

    # Algorithm selector + per-algorithm config section
    algorithm: AlgorithmType = AlgorithmType.genetic
    genetic: GeneticAlgorithmConfig = GeneticAlgorithmConfig()

    @model_validator(mode="before")
    @classmethod
    def migrate_flat_algorithm_fields(cls, data):
        """Backward compat: auto-migrate old flat GA fields into genetic: section."""
        if not isinstance(data, dict):
            return data
        if "algorithm" not in data:
            data["algorithm"] = "genetic"
        if "genetic" not in data:
            # Collect any flat GA fields and move them under genetic:
            ga_data = {}
            for field in GeneticAlgorithmConfig.model_fields:
                if field in data:
                    ga_data[field] = data.pop(field)
            if ga_data:
                data["genetic"] = ga_data
        return data
