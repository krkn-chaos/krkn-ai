"""Parameters for a composite entry in results.json best_scenarios."""

import pytest

from krkn_ai.run_results import _final_scenario_parameters


def _final_results(*entries):
    return {"best_scenarios": list(entries)}


def _composite_entry(generation=0, scenario_id=2, dependency="B_ON_A"):
    return {
        "rank": 1,
        "scenario_id": scenario_id,
        "generation": generation,
        "fitness_score": 2.0,
        "scenario_type": "composite-scenario",
        "parameters": {},
        "composite": {
            "dependency": dependency,
            "scenario_a": {
                "type": "dummy-scenario",
                "parameters": {"duration": 20, "exit-status": 0},
            },
            "scenario_b": {
                "type": "dummy-scenario",
                "parameters": {"duration": 10, "exit-status": 0},
            },
        },
    }


def test_composite_parameters_are_qualified_by_side():
    rows = _final_scenario_parameters(_final_results(_composite_entry()), "0:2")

    assert rows == [
        {"name": "scenario_a.duration", "value": 20},
        {"name": "scenario_a.exit-status", "value": 0},
        {"name": "scenario_b.duration", "value": 10},
        {"name": "scenario_b.exit-status", "value": 0},
    ]


def test_nested_composite_parameters_carry_the_full_path():
    entry = _composite_entry()
    entry["composite"]["scenario_b"] = {
        "type": "composite-scenario",
        "dependency": "A_ON_B",
        "scenario_a": {"type": "dummy-scenario", "parameters": {"duration": 5}},
        "scenario_b": {"type": "dummy-scenario", "parameters": {"duration": 7}},
    }

    rows = _final_scenario_parameters(_final_results(entry), "0:2")

    assert {"name": "scenario_a.duration", "value": 20} in rows
    assert {"name": "scenario_b.scenario_a.duration", "value": 5} in rows
    assert {"name": "scenario_b.scenario_b.duration", "value": 7} in rows


def test_plain_entry_keeps_its_shape():
    entry = {
        "rank": 1,
        "scenario_id": 1,
        "generation": 0,
        "fitness_score": 1.0,
        "scenario_type": "dummy-scenario",
        "parameters": {"duration": 10},
    }

    rows = _final_scenario_parameters(_final_results(entry), "0:1")

    assert rows == [{"name": "duration", "value": 10}]


def test_unknown_key_still_returns_no_rows():
    assert _final_scenario_parameters(_final_results(_composite_entry()), "9:9") == []


@pytest.mark.parametrize(
    "composite",
    [
        "not-a-dict",
        {"scenario_a": {"parameters": {}}},
        {"scenario_a": {"parameters": {}}, "scenario_b": "not-a-dict"},
        {"scenario_a": {"parameters": []}, "scenario_b": {"parameters": {}}},
    ],
)
def test_malformed_composite_is_rejected(composite):
    entry = _composite_entry()
    entry["composite"] = composite

    with pytest.raises(Exception):
        _final_scenario_parameters(_final_results(entry), "0:2")


def test_null_composite_is_rejected():
    entry = _composite_entry()
    entry["composite"] = None

    with pytest.raises(Exception):
        _final_scenario_parameters(_final_results(entry), "0:2")


def test_leaf_child_without_parameters_is_rejected():
    entry = _composite_entry()
    del entry["composite"]["scenario_b"]["parameters"]

    with pytest.raises(Exception):
        _final_scenario_parameters(_final_results(entry), "0:2")
