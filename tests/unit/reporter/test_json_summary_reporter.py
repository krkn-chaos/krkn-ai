"""
Unit tests for JSONSummaryReporter
"""

import os
import json
import datetime

from krkn_ai.reporter.json_summary_reporter import JSONSummaryReporter
from krkn_ai.models.app import CommandRunResult, FitnessResult
from krkn_ai.models.scenario.base import (
    CompositeDependency,
    CompositeScenario,
    ScenarioOrigin,
)
from krkn_ai.models.scenario.scenario_dummy import DummyScenario


class TestJSONSummaryReporter:
    """Test JSONSummaryReporter core functionality"""

    def _create_results(self, gen_id, start_score, count, scenario, now):
        results = {}
        for i in range(count):
            sid = (gen_id * 100) + i
            score = float(start_score + (i * 10))
            res = CommandRunResult(
                generation_id=gen_id,
                scenario_id=sid,
                scenario=scenario,
                cmd="test",
                log="test",
                returncode=0,
                start_time=now,
                end_time=now,
                fitness_result=FitnessResult(fitness_score=score),
            )
            results[sid] = res
        return results

    def test_generate_summary_content(self, minimal_config):
        """Test summary dictionary content and calculations"""
        now = datetime.datetime(2023, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
        cc = minimal_config.cluster_components
        scenario = DummyScenario(cluster_components=cc)

        gen0 = self._create_results(0, 0, 3, scenario, now)
        gen1 = self._create_results(1, 40, 3, scenario, now)

        pop = {**gen0, **gen1}

        reporter = JSONSummaryReporter(
            run_uuid="test-run",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population=pop,
            generation_results=[list(gen0.values()), list(gen1.values())],
            start_time=now,
            end_time=now + datetime.timedelta(seconds=100),
            completed_generations=2,
            seed=123,
        )

        summary = reporter.generate_summary()

        assert summary["run_id"] == "test-run"
        assert summary["seed"] == 123
        assert summary["start_time"] == now.isoformat()
        assert summary["duration_seconds"] == 100.0

        assert summary["config"]["generations"] == minimal_config.genetic.generations
        assert (
            summary["config"]["population_size"]
            == minimal_config.genetic.population_size
        )

        assert summary["summary"]["total_scenarios_executed"] == 6
        assert summary["summary"]["best_fitness_score"] == 60.0
        assert summary["summary"]["average_fitness_score"] == 30.0
        assert summary["summary"]["generations_completed"] == 2

        assert len(summary["fitness_progression"]) == 2
        assert summary["fitness_progression"][0]["average"] == 10.0
        assert summary["fitness_progression"][0]["best"] == 20.0
        assert summary["fitness_progression"][1]["average"] == 50.0
        assert summary["fitness_progression"][1]["best"] == 60.0

    def test_cancelled_run_summary_uses_cancelled_status(self, minimal_config):
        reporter = JSONSummaryReporter(
            run_uuid="cancelled-run",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={},
            generation_results=[],
            cancelled=True,
        )

        assert reporter.generate_summary()["status"] == "cancelled"

    def test_best_scenarios_ranking(self, minimal_config):
        """Test ranking logic and top 10 truncation"""
        now = datetime.datetime.now(datetime.timezone.utc)
        cc = minimal_config.cluster_components
        scenario = DummyScenario(cluster_components=cc)

        pop = self._create_results(0, 0, 15, scenario, now)

        reporter = JSONSummaryReporter(
            run_uuid="test",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population=pop,
            generation_results=[],
            completed_generations=1,
        )

        best = reporter.generate_summary()["best_scenarios"]
        assert len(best) == 10

        for i in range(10):
            item = best[i]
            assert item["rank"] == i + 1
            expected_score = float(140 - (i * 10))
            assert item["fitness_score"] == expected_score
            assert "scenario_id" in item
            assert "generation" in item
            assert "scenario_type" in item
            assert "parameters" in item

    def test_average_includes_cached_members_with_population_weighting(
        self, minimal_config
    ):
        now = datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc)
        scenario = DummyScenario(cluster_components=minimal_config.cluster_components)
        completed = self._create_results(0, 10, 2, scenario, now)
        cached = completed[0].model_copy(
            update={"generation_id": 1, "scenario_id": 100}, deep=True
        )
        unfinished = self._create_results(2, 900, 1, scenario, now)
        reporter = JSONSummaryReporter(
            run_uuid="cached",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={**completed, **unfinished},
            generation_results=[
                list(completed.values()),
                [cached],
                list(unfinished.values()),
            ],
            completed_generations=2,
        )

        summary = reporter.generate_summary()

        assert summary["summary"]["average_fitness_score"] == 13.3333
        assert summary["summary"]["best_fitness_score"] == 20.0
        assert summary["fitness_progression"] == [
            {"generation": 0, "best": 20.0, "average": 15.0},
            {"generation": 1, "best": 10.0, "average": 10.0},
        ]

    def test_unfinished_generation_does_not_affect_fitness_summary(
        self, minimal_config
    ):
        now = datetime.datetime.now(datetime.timezone.utc)
        scenario = DummyScenario(cluster_components=minimal_config.cluster_components)
        completed = self._create_results(0, 10, 2, scenario, now)
        unfinished = self._create_results(1, 900, 1, scenario, now)
        reporter = JSONSummaryReporter(
            run_uuid="partial",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={**completed, **unfinished},
            generation_results=[list(completed.values()), list(unfinished.values())],
            completed_generations=1,
        )

        summary = reporter.generate_summary()

        assert summary["summary"]["best_fitness_score"] == 20.0
        assert summary["summary"]["average_fitness_score"] == 15.0
        assert summary["fitness_progression"] == [
            {"generation": 0, "best": 20.0, "average": 15.0}
        ]
        assert [item["generation"] for item in summary["best_scenarios"]] == [0, 0]

    def test_edge_cases(self, minimal_config):
        """Test single generation and zero fitness cases"""
        now = datetime.datetime.now(datetime.timezone.utc)
        cc = minimal_config.cluster_components
        scenario = DummyScenario(cluster_components=cc)

        gen0 = self._create_results(0, 50, 2, scenario, now)
        reporter = JSONSummaryReporter(
            run_uuid="single",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population=gen0,
            generation_results=[list(gen0.values())],
            completed_generations=1,
        )
        summary = reporter.generate_summary()
        assert len(summary["fitness_progression"]) == 1
        assert summary["fitness_progression"][0]["best"] == 60.0

        res_zero = CommandRunResult(
            generation_id=0,
            scenario_id=999,
            scenario=scenario,
            cmd="test",
            log="test",
            returncode=0,
            start_time=now,
            end_time=now,
            fitness_result=FitnessResult(fitness_score=0.0),
        )
        reporter = JSONSummaryReporter(
            run_uuid="zero",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={999: res_zero},
            generation_results=[],
        )
        summary = reporter.generate_summary()
        assert summary["summary"]["best_fitness_score"] is None
        assert summary["summary"]["average_fitness_score"] is None

    def test_empty_population(self, minimal_config):
        """Test summary behavior with no results"""
        reporter = JSONSummaryReporter(
            run_uuid="empty",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={},
            generation_results=[],
        )
        summary = reporter.generate_summary()
        assert summary["summary"]["total_scenarios_executed"] == 0
        assert summary["best_scenarios"] == []
        assert summary["summary"]["best_fitness_score"] is None
        assert summary["summary"]["average_fitness_score"] is None

    def test_save_json_consistency(self, minimal_config, temp_output_dir):
        """Test that save method output matches generated summary"""
        now = datetime.datetime.now(datetime.timezone.utc)
        cc = minimal_config.cluster_components
        scenario = DummyScenario(cluster_components=cc)
        pop = self._create_results(0, 10, 1, scenario, now)

        reporter = JSONSummaryReporter(
            run_uuid="save-test",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population=pop,
            generation_results=[],
        )

        expected_summary = reporter.generate_summary()
        reporter.save(temp_output_dir)

        path = os.path.join(temp_output_dir, "results.json")
        assert os.path.exists(path)
        with open(path, "r") as f:
            saved_content = json.load(f)
            assert saved_content == expected_summary

    def test_population_lineage_in_summary(self, minimal_config):
        """Test that population_lineage is built from scenario provenance"""
        now = datetime.datetime.now(datetime.timezone.utc)
        cc = minimal_config.cluster_components
        scenario = DummyScenario(cluster_components=cc)
        scenario.parent_ids = ["parent-a", "parent-b"]
        scenario.origin = ScenarioOrigin.CROSSOVER

        res = CommandRunResult(
            generation_id=1,
            scenario_id=42,
            scenario=scenario,
            cmd="test",
            log="test",
            returncode=0,
            start_time=now,
            end_time=now,
            fitness_result=FitnessResult(fitness_score=75.0),
        )

        reporter = JSONSummaryReporter(
            run_uuid="lineage-test",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={42: res},
            generation_results=[
                [res.model_copy(update={"generation_id": 0})],
                [res],
            ],
            completed_generations=2,
        )

        lineage = reporter.generate_summary()["population_lineage"]
        assert len(lineage) == 2
        node = lineage[1]
        assert node["scenario_id"] == 42
        assert node["scenario_uuid"] == scenario.id
        assert node["generation"] == 1
        assert node["fitness_score"] == 75.0
        assert node["parent_ids"] == ["parent-a", "parent-b"]
        assert node["origin"] == ScenarioOrigin.CROSSOVER

    def test_population_lineage_empty_for_initial_scenarios(self, minimal_config):
        """Test that initial scenarios have no parent_ids"""
        now = datetime.datetime.now(datetime.timezone.utc)
        cc = minimal_config.cluster_components
        scenario = DummyScenario(cluster_components=cc)
        scenario.origin = ScenarioOrigin.INITIAL

        res = CommandRunResult(
            generation_id=0,
            scenario_id=1,
            scenario=scenario,
            cmd="test",
            log="test",
            returncode=0,
            start_time=now,
            end_time=now,
            fitness_result=FitnessResult(fitness_score=30.0),
        )

        reporter = JSONSummaryReporter(
            run_uuid="initial-test",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={1: res},
            generation_results=[[res]],
            completed_generations=1,
        )

        node = reporter.generate_summary()["population_lineage"][0]
        assert node["parent_ids"] == []
        assert node["origin"] == ScenarioOrigin.INITIAL

    def test_best_scenarios_describes_composites(self, minimal_config):
        """Each composite entry names its own children and dependency"""
        now = datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc)
        cc = minimal_config.cluster_components

        def dummy(end_value):
            scenario = DummyScenario(cluster_components=cc)
            scenario.end.value = end_value
            return scenario

        first = dummy(10)
        second = dummy(20)
        plain = dummy(30)

        forward = CompositeScenario(
            scenario_a=first,
            scenario_b=second,
            dependency=CompositeDependency.NONE,
        )
        swapped = CompositeScenario(
            scenario_a=second,
            scenario_b=first,
            dependency=CompositeDependency.B_ON_A,
        )

        pop = {}
        for scenario_id, (scenario, score) in enumerate(
            [(forward, 20.0), (swapped, 10.0), (plain, 5.0)]
        ):
            pop[scenario] = CommandRunResult(
                generation_id=0,
                scenario_id=scenario_id,
                scenario=scenario,
                cmd="test",
                log="test",
                returncode=0,
                start_time=now,
                end_time=now,
                fitness_result=FitnessResult(fitness_score=score),
            )

        reporter = JSONSummaryReporter(
            run_uuid="composite",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population=pop,
            generation_results=[list(pop.values())],
            completed_generations=1,
        )

        best = reporter.generate_summary()["best_scenarios"]

        assert best[0]["scenario_type"] == "composite-scenario"
        assert best[0]["parameters"] == {}
        assert best[0]["composite"] == {
            "dependency": "NONE",
            "scenario_a": {
                "type": "dummy-scenario",
                "parameters": {"duration": 10, "exit-status": 0},
            },
            "scenario_b": {
                "type": "dummy-scenario",
                "parameters": {"duration": 20, "exit-status": 0},
            },
        }

        # The swapped composite is a different scenario and must not read the same
        assert best[1]["composite"] == {
            "dependency": "B_ON_A",
            "scenario_a": {
                "type": "dummy-scenario",
                "parameters": {"duration": 20, "exit-status": 0},
            },
            "scenario_b": {
                "type": "dummy-scenario",
                "parameters": {"duration": 10, "exit-status": 0},
            },
        }

        # Plain scenarios keep their existing shape
        assert "composite" not in best[2]
        assert best[2]["scenario_type"] == "dummy-scenario"
        assert best[2]["parameters"] == {"duration": 30, "exit-status": 0}

    def test_best_scenarios_describes_nested_composite(self, minimal_config):
        """A composite nested inside another is described recursively"""
        now = datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc)
        cc = minimal_config.cluster_components

        def dummy(end_value):
            scenario = DummyScenario(cluster_components=cc)
            scenario.end.value = end_value
            return scenario

        inner = CompositeScenario(
            scenario_a=dummy(10),
            scenario_b=dummy(20),
            dependency=CompositeDependency.A_ON_B,
        )
        outer = CompositeScenario(
            scenario_a=inner,
            scenario_b=dummy(40),
            dependency=CompositeDependency.B_ON_A,
        )

        result = CommandRunResult(
            generation_id=0,
            scenario_id=0,
            scenario=outer,
            cmd="test",
            log="test",
            returncode=0,
            start_time=now,
            end_time=now,
            fitness_result=FitnessResult(fitness_score=15.0),
        )

        reporter = JSONSummaryReporter(
            run_uuid="nested-composite",
            config=minimal_config,
            algo_config=minimal_config.genetic,
            seen_population={outer: result},
            generation_results=[[result]],
            completed_generations=1,
        )

        composite = reporter.generate_summary()["best_scenarios"][0]["composite"]
        assert composite["dependency"] == "B_ON_A"
        assert composite["scenario_b"]["parameters"] == {
            "duration": 40,
            "exit-status": 0,
        }

        nested = composite["scenario_a"]
        assert nested["type"] == "composite-scenario"
        assert nested["dependency"] == "A_ON_B"
        assert nested["scenario_a"]["parameters"] == {
            "duration": 10,
            "exit-status": 0,
        }
        assert nested["scenario_b"]["parameters"] == {
            "duration": 20,
            "exit-status": 0,
        }
