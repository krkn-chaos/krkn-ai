"""
JSON Summary Reporter for generating unified results.json files.
"""

import json
import os
import datetime
from typing import Any, Dict, List, Optional

from krkn_ai.models.app import CommandRunResult
from krkn_ai.models.config import ConfigFile, GeneticAlgorithmConfig
from krkn_ai.models.scenario.base import BaseScenario, CompositeScenario
from krkn_ai.utils.logger import get_logger
from krkn_ai.constants import STATUS_CANCELLED, STATUS_COMPLETED

from krkn_ai.utils.atomic import atomic_write_text

logger = get_logger(__name__)


class JSONSummaryReporter:
    """
    Reporter class for generating and saving unified JSON summary files.

    This class consolidates all run statistics into a single results.json file
    for easier analysis and programmatic access.
    """

    def __init__(
        self,
        run_uuid: str,
        config: ConfigFile,
        algo_config: GeneticAlgorithmConfig,
        seen_population: Dict[Any, CommandRunResult],
        generation_results: List[List[CommandRunResult]],
        baseline_result: Optional[CommandRunResult] = None,
        start_time: Optional[datetime.datetime] = None,
        end_time: Optional[datetime.datetime] = None,
        completed_generations: int = 0,
        seed: Optional[int] = None,
        scenario_mutation_rate: Optional[float] = None,
        cancelled: bool = False,
    ):
        self.run_uuid = run_uuid
        self.config = config
        self.algo_config = algo_config
        self.seen_population = seen_population
        self.generation_results = generation_results
        self.baseline_result = baseline_result
        self.start_time = start_time
        self.end_time = end_time
        self.completed_generations = completed_generations
        self.seed = seed
        self.scenario_mutation_rate = (
            algo_config.scenario_mutation_rate
            if scenario_mutation_rate is None
            else scenario_mutation_rate
        )
        self.status = STATUS_CANCELLED if cancelled else STATUS_COMPLETED

    def generate_summary(self) -> Dict[str, Any]:
        """
        Generate a unified results summary containing all run statistics.

        Returns:
            Dict containing run metadata, config summary, best scenarios,
            and fitness progression over generations.
        """
        # Calculate duration
        duration_seconds = 0.0
        if self.start_time and self.end_time:
            duration_seconds = (self.end_time - self.start_time).total_seconds()

        all_fitness_scores = [
            result.fitness_result.fitness_score
            for generation in self.generation_results[: self.completed_generations]
            for result in generation
        ]

        average_fitness_score = (
            sum(all_fitness_scores) / len(all_fitness_scores)
            if all_fitness_scores
            else None
        )
        best_fitness_score = max(all_fitness_scores) if all_fitness_scores else None

        # Count unique scenarios by their string representation
        unique_scenarios = set()
        for result in self.seen_population.values():
            unique_scenarios.add(str(result.scenario))

        fitness_progression = self._build_fitness_progression()

        # Generate best scenarios list (sorted by fitness score, top 10)
        best_scenarios = self._build_best_scenarios()

        # Build the results summary
        results_summary: Dict[str, Any] = {
            "run_id": self.run_uuid,
            "seed": self.seed,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": round(duration_seconds, 2),
            "status": self.status,
            "config": {
                "algorithm_type": self.config.algorithm.value,
                "generations": self.algo_config.generations,
                "population_size": self.algo_config.population_size,
                "mutation_rate": self.algo_config.mutation_rate,
                "scenario_mutation_rate": self.scenario_mutation_rate,
                "crossover_rate": self.algo_config.crossover_rate,
                "composition_rate": self.algo_config.composition_rate,
            },
            "summary": {
                "total_scenarios_executed": len(self.seen_population),
                "unique_scenarios": len(unique_scenarios),
                "generations_completed": self.completed_generations,
                "best_fitness_score": (
                    round(best_fitness_score, 4)
                    if best_fitness_score is not None
                    else None
                ),
                "average_fitness_score": (
                    round(average_fitness_score, 4)
                    if average_fitness_score is not None
                    else None
                ),
            },
            "best_scenarios": best_scenarios,
            "fitness_progression": fitness_progression,
            "population_lineage": self._build_population_lineage(),
        }

        if self.baseline_result is not None and self.completed_generations > 0:
            results_summary["baseline"] = {
                "fitness_score": self.baseline_result.fitness_result.fitness_score,
                "duration_seconds": self.baseline_result.duration_seconds,
            }

        return results_summary

    def _build_fitness_progression(self) -> List[Dict[str, Any]]:
        fitness_progression = []
        for i, results in enumerate(
            self.generation_results[: self.completed_generations]
        ):
            scores = [r.fitness_result.fitness_score for r in results]
            fitness_progression.append(
                {
                    "generation": i,
                    "best": max(scores),
                    "average": round(sum(scores) / len(scores), 4),
                }
            )
        return fitness_progression

    def _build_best_scenarios(self) -> List[Dict[str, Any]]:
        """Build ranked list of best scenarios (top 10)."""
        completed_results = [
            result
            for result in self.seen_population.values()
            if result.generation_id < self.completed_generations
        ]
        sorted_results = sorted(
            completed_results,
            key=lambda x: x.fitness_result.fitness_score,
            reverse=True,
        )
        best_scenarios = []
        for rank, result in enumerate(sorted_results[:10], start=1):
            scenario_params = {}
            if hasattr(result.scenario, "parameters"):
                scenario_params = {
                    param.get_name(): param.get_value()
                    for param in result.scenario.parameters
                }

            entry: Dict[str, Any] = {
                "rank": rank,
                "scenario_id": result.scenario_id,
                "generation": result.generation_id,
                "fitness_score": result.fitness_result.fitness_score,
                "scenario_type": result.scenario.name,
                "parameters": scenario_params,
            }
            if isinstance(result.scenario, CompositeScenario):
                entry["composite"] = self._describe_composite(result.scenario)
            best_scenarios.append(entry)
        return best_scenarios

    def _describe_composite(self, scenario: CompositeScenario) -> Dict[str, Any]:
        """Describe a composite's children and dependency, recursively.

        A composite has no parameters of its own, so without this the
        best_scenarios entry cannot say which scenarios ran or in what order.
        """
        return {
            "dependency": scenario.dependency.name,
            "scenario_a": self._describe_scenario(scenario.scenario_a),
            "scenario_b": self._describe_scenario(scenario.scenario_b),
        }

    def _describe_scenario(self, scenario: BaseScenario) -> Dict[str, Any]:
        """Describe a scenario by type and parameters, recursing into composites."""
        if isinstance(scenario, CompositeScenario):
            return {"type": scenario.name, **self._describe_composite(scenario)}
        parameters = getattr(scenario, "parameters", None)
        return {
            "type": scenario.name,
            "parameters": (
                {param.get_name(): param.get_value() for param in parameters}
                if parameters is not None
                else {}
            ),
        }

    def _build_population_lineage(self) -> List[Dict[str, Any]]:
        """Build evolutionary lineage from completed population members."""
        lineage = []
        for result in (
            result
            for generation in self.generation_results[: self.completed_generations]
            for result in generation
        ):
            scenario = result.scenario
            lineage.append(
                {
                    "scenario_id": result.scenario_id,
                    "scenario_uuid": getattr(scenario, "id", None),
                    "generation": result.generation_id,
                    "fitness_score": result.fitness_result.fitness_score,
                    "parent_ids": getattr(scenario, "parent_ids", []),
                    "origin": getattr(scenario, "origin", None),
                }
            )
        return lineage

    def save(self, output_dir: str):
        """
        Generate and save the results summary to a JSON file.

        Args:
            output_dir: Directory where results.json will be saved.
        """
        summary = self.generate_summary()
        output_path = os.path.join(output_dir, "results.json")
        atomic_write_text(output_path, json.dumps(summary, indent=2))
        logger.info("Results summary saved to %s", output_path)
