import numpy as np
import pandas as pd

from krkn_ai.dashboard.tabs.anomalies import (
    _extract_baseline,
    detect_fitness_iqr_anomalies,
    detect_service_response_time_spikes,
    create_anomaly_overview_plot,
    create_service_response_time_heatmap_plot,
    create_service_response_time_zscore_heatmap_plot,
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


def test_detect_service_rt_spikes_excludes_failed_negative_samples():
    df = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1", "1", "2"],
            "service": ["api", "api", "api", "api"],
            "response_time": [0.1, -1.0, 1.0, -1.0],
            "success": [True, False, True, False],
        }
    )

    res_pct = detect_service_response_time_spikes(df, mode=MODE_PCT)
    assert len(res_pct) == 1
    row = res_pct.iloc[0]
    assert row["scenario_id"] == "1"
    assert row["value"] == 1.0
    assert "1000.0ms" in row["detail"]

    df_only_failed = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1"],
            "service": ["api", "api"],
            "response_time": [0.1, -1.0],
            "success": [True, False],
        }
    )
    assert detect_service_response_time_spikes(df_only_failed, mode=MODE_PCT).empty
    assert detect_service_response_time_spikes(df_only_failed, mode=MODE_ZSCORE).empty


def test_detect_service_rt_spikes_excludes_failed_non_negative_or_no_success():
    # Fast HTTP 500/503 (success=False, response_time >= 0) must not pull down avg RT.
    df_with_success = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1", "1"],
            "service": ["api", "api", "api"],
            "response_time": [0.1, 0.002, 1.0],
            "success": [True, False, True],
        }
    )
    res = detect_service_response_time_spikes(df_with_success, mode=MODE_PCT)
    assert len(res) == 1
    assert res.iloc[0]["value"] == 1.0

    # DataFrame without a "success" column still filters negative and non-finite.
    df_no_success = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1", "1", "1"],
            "service": ["api", "api", "api", "api"],
            "response_time": [0.1, -1.0, float("nan"), 1.0],
        }
    )
    res_min = detect_service_response_time_spikes(df_no_success, mode=MODE_PCT)
    assert len(res_min) == 1
    assert res_min.iloc[0]["value"] == 1.0

    # Older records loaded with success=None preserve valid >=0 response times
    # while still dropping response_time=-1 and explicit success=False rows.
    df_null_success = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1", "1", "1", "2"],
            "service": ["api", "api", "api", "api", "api"],
            "response_time": [0.1, -1.0, 0.002, 1.0, 0.5],
            "success": [None, None, False, None, None],
        }
    )
    res_null = detect_service_response_time_spikes(df_null_success, mode=MODE_PCT)
    assert len(res_null) == 2
    by_scen = dict(zip(res_null["scenario_id"], res_null["value"]))
    assert by_scen == {"1": 1.0, "2": 0.5}
    assert create_service_response_time_heatmap_plot(df_null_success) is not None
    assert create_service_response_time_zscore_heatmap_plot(df_null_success) is not None


def test_service_rt_heatmaps_exclude_failed_and_guard_zero_baseline():
    # Failed-only non-baseline data with valid baseline must return None (not -1000ms).
    df_failed_non_bl = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1"],
            "service": ["api", "api"],
            "response_time": [0.1, -1.0],
            "success": [True, False],
        }
    )
    assert create_service_response_time_heatmap_plot(df_failed_non_bl) is None
    assert create_service_response_time_zscore_heatmap_plot(df_failed_non_bl) is None

    # No-baseline fallback must also exclude failed -1.0 rows completely.
    df_no_bl = pd.DataFrame(
        {
            "scenario_id": ["1", "2"],
            "service": ["api", "api"],
            "response_time": [0.2, -1.0],
            "success": [True, False],
        }
    )
    fig_no_bl = create_service_response_time_heatmap_plot(df_no_bl)
    assert fig_no_bl is not None
    assert list(fig_no_bl.data[0].x) == ["1"]
    assert float(fig_no_bl.data[0].z[0][0]) == 200.0

    # Zero baseline should drop undefined % change (no ZeroDivisionError/inf).
    df_zero_bl = pd.DataFrame(
        {
            "scenario_id": ["baseline", "baseline", "1", "1"],
            "service": ["api", "zero_svc", "api", "zero_svc"],
            "response_time": [0.1, 0.0, 0.2, 0.5],
            "success": [True, True, True, True],
        }
    )
    fig_zero_bl = create_service_response_time_heatmap_plot(df_zero_bl)
    assert fig_zero_bl is not None
    z_by_svc = dict(zip(fig_zero_bl.data[0].y, fig_zero_bl.data[0].z[:, 0]))
    assert z_by_svc["api"] == 100.0
    assert "zero_svc" not in z_by_svc

    df_only_zero_bl = pd.DataFrame(
        {
            "scenario_id": ["baseline", "1"],
            "service": ["zero_svc", "zero_svc"],
            "response_time": [0.0, 0.5],
            "success": [True, True],
        }
    )
    assert create_service_response_time_heatmap_plot(df_only_zero_bl) is None
