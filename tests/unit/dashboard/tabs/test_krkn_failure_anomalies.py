import pandas as pd

from krkn_ai.dashboard.tabs.anomalies import detect_krkn_failure_score_anomalies


def _df(scores):
    ids = ["baseline"] + [f"s{i}" for i in range(1, len(scores))]
    return pd.DataFrame(
        {
            "scenario_id": ids,
            "scenario": ["pod-kill"] * len(scores),
            "generation_id": [-1] + [0] * (len(scores) - 1),
            "krkn_failure_score": scores,
        }
    )


def test_positive_score_is_not_called_an_engine_error():
    out = detect_krkn_failure_score_anomalies(_df([0.0, 0.0, 0.2, 0.5]))
    assert list(out["scenario_id"]) == ["s2", "s3"]
    for detail in out["detail"]:
        assert "engine error" not in detail
        assert "lower resiliency" in detail


def test_engine_failures_are_left_out():
    out = detect_krkn_failure_score_anomalies(_df([0.0, 0.0, 0.2, -1.0]))
    assert list(out["scenario_id"]) == ["s2"]


def test_engine_failures_do_not_change_the_stats():
    with_failure = detect_krkn_failure_score_anomalies(
        _df([0.0, 0.0, 0.0, 0.0, 0.5, -1.0, -1.0])
    )
    without = detect_krkn_failure_score_anomalies(_df([0.0, 0.0, 0.0, 0.0, 0.5]))
    assert with_failure["z_score"].tolist() == without["z_score"].tolist()
    assert with_failure["severity"].tolist() == without["severity"].tolist()


def test_only_engine_failures_returns_empty():
    out = detect_krkn_failure_score_anomalies(_df([0.0, -1.0, -1.0]))
    assert out.empty
