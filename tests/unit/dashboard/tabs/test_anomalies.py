import pandas as pd

from krkn_ai.dashboard.tabs.anomalies import (
    _extract_baseline,
    detect_fitness_iqr_anomalies,
    detect_hc_failure_surge,
    detect_hc_response_time_anomalies,
    create_anomaly_overview_plot,
    MODE_ZSCORE,
    MODE_PCT,
)


def test_extract_baseline():
    df = pd.DataFrame(
        {
            "scenario_id": ["1", "baseline"],
            "fitness_score": [1.0, 0.5],
        }
    )
    baseline = _extract_baseline(df)
    assert baseline["fitness_score"] == 0.5


def test_extract_baseline_empty():
    df = pd.DataFrame()
    baseline = _extract_baseline(df)
    assert baseline["fitness_score"] is None


def _results_df(**kwargs):
    base = {
        "scenario_id": ["1", "2", "3", "4"],
        "scenario": ["s1", "s2", "s3", "s4"],
        "generation_id": [0, 0, 0, 0],
        "fitness_score": [1.0, 1.1, 1.05, -5.0],
    }
    base.update(kwargs)
    return pd.DataFrame(base)


def test_detect_fitness_iqr_empty():
    assert detect_fitness_iqr_anomalies(pd.DataFrame()).empty


def test_detect_fitness_iqr_zscore_detects_outlier():
    df = _results_df()
    out = detect_fitness_iqr_anomalies(df, baseline_fitness=1.0, mode=MODE_ZSCORE)
    assert not out.empty
    assert "Low Fitness (IQR)" in out["anomaly_type"].values


def test_detect_fitness_iqr_pct_mode():
    df = _results_df()
    out = detect_fitness_iqr_anomalies(df, baseline_fitness=1.0, mode=MODE_PCT)
    assert not out.empty


def test_detect_fitness_iqr_filters_baseline_row():
    df = pd.DataFrame(
        {
            "scenario_id": ["baseline"],
            "scenario": ["baseline"],
            "generation_id": [0],
            "fitness_score": [1.0],
        }
    )
    assert detect_fitness_iqr_anomalies(df).empty


def test_create_anomaly_overview_plot_empty():
    assert create_anomaly_overview_plot(pd.DataFrame()) is None


def test_create_anomaly_overview_plot_valid():
    df = pd.DataFrame(
        {
            "scenario_id": [1],
            "scenario": ["A"],
            "anomaly_type": ["Type"],
            "severity": ["High"],
            "value": [1.0],
            "detail": ["detail"],
            "z_score": [1.5],
            "threshold": [0.0],
        }
    )
    fig = create_anomaly_overview_plot(df)
    assert fig is not None


def _threshold_df():
    return pd.DataFrame(
        {
            "scenario_id": [str(i) for i in range(8)],
            "scenario": ["s"] * 8,
            "generation_id": [0] * 8,
            "fitness_score": [40.0, 42.0, 44.0, 45.0, 46.0, 48.0, 50.0, 30.0],
            "health_check_failure_score": [
                0.10,
                0.11,
                0.12,
                0.12,
                0.13,
                0.14,
                0.15,
                0.30,
            ],
            "health_check_response_time_score": [
                0.20,
                0.21,
                0.22,
                0.22,
                0.23,
                0.24,
                0.25,
                0.45,
            ],
        }
    )


def test_fitness_threshold_is_baseline_when_only_below_baseline():
    result = detect_fitness_iqr_anomalies(_threshold_df(), 45.0, MODE_ZSCORE)
    by_id = result.set_index("scenario_id")
    # 40 is inside the IQR fences, it is only flagged for being below the baseline
    assert by_id.loc["0", "threshold"] == 45.0
    # 30 is below the lower fence, so the fence is the threshold
    assert by_id.loc["7", "threshold"] < 45.0
    assert by_id.loc["7", "value"] < by_id.loc["7", "threshold"]


def test_hc_failure_pct_threshold_matches_baseline_rule():
    result = detect_hc_failure_surge(_threshold_df(), 0.10, MODE_PCT)
    assert not result.empty
    # default baseline_pct is 30, so the limit is 0.10 * 1.3
    assert all(abs(t - 0.13) < 1e-9 for t in result["threshold"])
    assert (result["value"] >= result["threshold"] - 1e-9).all()


def test_hc_response_time_pct_threshold_matches_baseline_rule():
    result = detect_hc_response_time_anomalies(_threshold_df(), 0.20, MODE_PCT)
    assert not result.empty
    assert all(abs(t - 0.26) < 1e-9 for t in result["threshold"])
    assert (result["value"] >= result["threshold"] - 1e-9).all()


def _six_rows(col, values):
    return pd.DataFrame(
        {
            "scenario_id": [str(i) for i in range(6)],
            "scenario": [f"s{i}" for i in range(6)],
            "generation_id": [0] * 6,
            col: values,
        }
    )


def test_fitness_threshold_is_baseline_when_above_upper_fence_but_below_baseline():
    # the upper fence (10) is below the baseline (20), so 15 is flagged as low fitness
    df = _six_rows("fitness_score", [10.0, 10.0, 10.0, 10.0, 10.0, 15.0])
    result = detect_fitness_iqr_anomalies(df, 20.0, MODE_ZSCORE)
    row = result.set_index("scenario_id").loc["5"]
    assert row["anomaly_type"].startswith("Low Fitness")
    assert row["threshold"] == 20.0


def test_hc_response_time_zscore_threshold_for_low_outlier():
    # 0.1 is below the upper fence, it is only flagged by the z-score
    values = [0.5, 0.5, 0.5, 0.5, 0.5, 0.1]
    df = _six_rows("health_check_response_time_score", values)
    result = detect_hc_response_time_anomalies(df, None, MODE_ZSCORE)
    row = result.set_index("scenario_id").loc["5"]
    series = pd.Series(values)
    expected = series.mean() - 1.5 * series.std(ddof=0)
    assert abs(row["threshold"] - expected) < 1e-9
    assert row["value"] < row["threshold"]
