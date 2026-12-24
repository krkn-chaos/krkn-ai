import pandas as pd
from bs4 import BeautifulSoup

from krkn_ai.dashboard.report_generator import (
    generate_html_report,
    _df_table,
    _cards,
    _sec,
    _subsec,
    _na,
)


def test_generate_html_report_empty():
    df_results = pd.DataFrame()
    html = generate_html_report(df_results)
    assert isinstance(html, str)
    assert "Krkn-AI Dashboard Report" in html
    soup = BeautifulSoup(html, "html.parser")
    assert soup.find("title").text.startswith("Krkn-AI Report:")
    # Ensure all tabs are present
    assert soup.find(id="tab-dashboard")
    assert soup.find(id="tab-health")
    assert soup.find(id="tab-detailed")
    assert soup.find(id="tab-anomalies")
    assert soup.find(id="tab-failed")


def test_generate_html_report_with_data():
    df_results = pd.DataFrame(
        {
            "scenario_id": ["1", "baseline"],
            "generation_id": [0, -1],
            "fitness_score": [1.0, 0.5],
            "duration_seconds": [10, 5],
            "health_check_failure_score": [0, 0],
            "health_check_response_time_score": [1, 1],
            "krkn_failure_score": [1, 1],
            "scenario": ["scen1", "baseline"],
        }
    )
    df_health = pd.DataFrame(
        {
            "scenario_id": ["1"],
            "component_name": ["svc1"],
            "average_response_time": [0.1],
            "max_response_time": [0.2],
            "failure_count": [0],
            "success_count": [10],
        }
    )
    df_details = pd.DataFrame(
        {
            "scenario_id": ["1"],
            "service": ["svc1"],
            "seconds_into_scenario": [1.0],
            "response_time": [0.1],
            "success": [True],
            "timestamp": ["2026-05-19T10:00:00Z"],
            "status_code": [200],
            "error": ["None"],
        }
    )
    df_failed = pd.DataFrame(
        {
            "scenario_id": ["2"],
            "scenario": ["scen2"],
            "krkn_failure_score": [-1],
        }
    )

    html = generate_html_report(
        df_results=df_results.head(1),
        df_health=df_health,
        df_results_all=df_results,
        df_details=df_details,
        df_failed=df_failed,
        global_services=["svc1"],
        filtered_scenario_ids=["1"],
    )
    assert "scen1" in html
    assert "scen2" in html
    assert "svc1" in html


def test_df_table():
    df = pd.DataFrame({"A": [1, 2], "B": ["x", "y"]})
    html = _df_table(df)
    assert "<table" in html
    assert "<th>A</th>" in html
    assert "<td>1</td>" in html


def test_df_table_empty():
    html = _df_table(None)
    assert "No data available." in html
    html = _df_table(pd.DataFrame())
    assert "No data available." in html


def test_cards():
    html = _cards([("Metric", 10)])
    assert '<div class="metric-card">' in html
    assert '<span class="metric-val">10</span>' in html
    assert '<span class="metric-lbl">Metric</span>' in html


def test_sec():
    html = _sec("Title", "<p>Content</p>", "tab1")
    assert '<section class="report-section" id="tab1">' in html
    assert "<h2>Title</h2>" in html
    assert "<p>Content</p>" in html


def test_subsec():
    html = _subsec("Title", "<p>Content</p>")
    assert '<div class="subsec">' in html
    assert "<h3>Title</h3>" in html
    assert "<p>Content</p>" in html


def test_na():
    html = _na("Custom Msg")
    assert "<p class='muted'>Custom Msg</p>" in html


def _extract_cards(section) -> dict:
    return {
        c.select_one(".metric-lbl").get_text(): c.select_one(".metric-val").get_text()
        for c in section.select(".metric-card")
    }


def _make_sample_results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario_id": ["baseline", "1", "2", "3", "4", "5", "6", "7", "8"],
            "generation_id": [-1, 0, 0, 0, 0, 0, 0, 1, 2],
            "fitness_score": [10.0, 80.0, 40.0, 10.0, 10.0, 10.0, 10.0, -100.0, 95.0],
            "duration_seconds": [5.0, 10.0, 12.0, 10.0, 10.0, 10.0, 10.0, 2.0, 5000.0],
            "health_check_failure_score": [0.0] * 9,
            "health_check_response_time_score": [0.0] * 9,
            "krkn_failure_score": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
            "scenario": [
                "baseline",
                "pod-scenarios",
                "pod-scenarios",
                "keep-scen",
                "keep-scen",
                "keep-scen",
                "keep-scen",
                "failed-scenario-type",
                "filtered-scenario-type",
            ],
            "slo_latency": [0.1, 0.8, 0.4, 0.1, 0.1, 0.1, 0.1, -5.0, 0.95],
        }
    )


def test_generate_html_report_excludes_failed_and_filtered_from_summary_and_charts():
    df_all = _make_sample_results()
    df_results = df_all[df_all["scenario_id"].isin(["1", "2"])].copy()
    df_failed = df_all[df_all["scenario_id"] == "7"].copy()
    fitness_items = [
        {
            "name": "latency",
            "query": "p99_latency",
            "type": "point",
            "weight": 1.0,
            "enabled": True,
        }
    ]

    soup = BeautifulSoup(
        generate_html_report(
            df_results=df_results,
            df_results_all=df_all,
            df_failed=df_failed,
            filtered_scenario_ids=["1", "2"],
            fitness_items=fitness_items,
        ),
        "html.parser",
    )

    cards = _extract_cards(soup.find(id="tab-dashboard"))
    assert cards == {
        "Generations": "1",
        "Scenarios": "2",
        "Best Fitness": "80.0%",
        "Avg Fitness": "60.0%",
        "Failed Scenarios": "1",
    }
    dash_html = str(soup.find(id="tab-dashboard"))
    assert "Score Delta vs Baseline" in dash_html
    assert "Fitness Improvement Trend vs Baseline" in dash_html
    assert "failed-scenario-type" not in dash_html
    assert "filtered-scenario-type" not in dash_html
    assert "-5.0" not in soup.find(id="tab-fitness").get_text()
    assert "failed-scenario-type" in soup.find(id="tab-failed").get_text()


def test_generate_html_report_post_filters_anomalies_and_handles_empty_filter():
    df_all = _make_sample_results()
    df_all.loc[df_all["scenario_id"].isin(["1", "2"]), "fitness_score"] = 10.0
    df_all.loc[df_all["scenario_id"] == "2", "fitness_score"] = 500.0
    df_failed = df_all[df_all["scenario_id"] == "7"].copy()

    # Keep only scenario #2: full df_all detects #2's fitness anomaly,
    # while failed (#7) and filtered duration outlier (#8) are post-filtered out.
    soup_keep = BeautifulSoup(
        generate_html_report(
            df_results=df_all[df_all["scenario_id"] == "2"].copy(),
            df_results_all=df_all,
            df_failed=df_failed,
            filtered_scenario_ids=["2"],
        ),
        "html.parser",
    )
    anom_text = soup_keep.find(id="tab-anomalies").get_text()
    assert "pod-scenarios" in anom_text
    assert "failed-scenario-type" not in anom_text
    assert "filtered-scenario-type" not in anom_text

    # Empty filtered_scenario_ids=[] must filter details & anomalies, not bypass filtering.
    df_details = pd.DataFrame(
        {
            "scenario_id": ["1.0"],
            "service": ["leaked-svc"],
            "seconds_into_scenario": [1.0],
            "response_time": [0.2],
            "success": [True],
            "timestamp": ["2026-05-19T10:00:00Z"],
            "status_code": [200],
            "error": ["None"],
        }
    )
    empty_soup = BeautifulSoup(
        generate_html_report(
            df_results=df_all.iloc[0:0].copy(),
            df_results_all=df_all,
            df_details=df_details,
            df_failed=df_failed,
            filtered_scenario_ids=[],
        ),
        "html.parser",
    )
    assert _extract_cards(empty_soup.find(id="tab-dashboard"))["Scenarios"] == "0"
    assert "Anomalies: 0 (0 High)" in empty_soup.find("p", class_="meta").get_text()
    assert "leaked-svc" not in str(empty_soup.find(id="tab-detailed"))


def test_generate_html_report_normalizes_numeric_scenario_ids():
    df_results = pd.DataFrame(
        {
            "scenario_id": ["1"],
            "generation_id": [0],
            "fitness_score": [50.0],
            "duration_seconds": [10.0],
            "health_check_failure_score": [0.0],
            "health_check_response_time_score": [0.0],
            "krkn_failure_score": [0.0],
            "scenario": ["scen1"],
        }
    )
    df_details = pd.DataFrame(
        {
            "scenario_id": ["1.0"],
            "service": ["matched-svc"],
            "seconds_into_scenario": [1.0],
            "response_time": [0.2],
            "success": [True],
            "timestamp": ["2026-05-19T10:00:00Z"],
            "status_code": [200],
            "error": ["None"],
        }
    )
    soup = BeautifulSoup(
        generate_html_report(
            df_results=df_results,
            df_results_all=df_results,
            df_details=df_details,
            filtered_scenario_ids=["1"],
        ),
        "html.parser",
    )
    assert "matched-svc" in str(soup.find(id="tab-detailed"))


def test_generate_html_report_keeps_distinct_fractional_scenario_ids_separate():
    df_results = pd.DataFrame(
        {
            "scenario_id": ["1.2"],
            "generation_id": [0],
            "fitness_score": [50.0],
            "duration_seconds": [10.0],
            "health_check_failure_score": [0.0],
            "health_check_response_time_score": [0.0],
            "krkn_failure_score": [0.0],
            "scenario": ["scen1"],
        }
    )
    df_details = pd.DataFrame(
        {
            "scenario_id": ["1.2", "1.9"],
            "service": ["svc-kept", "svc-other"],
            "seconds_into_scenario": [1.0, 1.0],
            "response_time": [0.2, 0.3],
            "success": [True, True],
            "timestamp": ["2026-05-19T10:00:00Z", "2026-05-19T10:00:00Z"],
            "status_code": [200, 200],
            "error": ["None", "None"],
        }
    )
    soup = BeautifulSoup(
        generate_html_report(
            df_results=df_results,
            df_results_all=df_results,
            df_details=df_details,
            filtered_scenario_ids=["1.2"],
        ),
        "html.parser",
    )
    detailed_html = str(soup.find(id="tab-detailed"))
    assert "svc-kept" in detailed_html
    assert "svc-other" not in detailed_html


def test_generate_html_report_filters_fitness_regression_by_active_generation():
    df_all = pd.DataFrame(
        {
            "scenario_id": ["baseline", "10", "11", "20"],
            "generation_id": [-1, 0, 1, 2],
            "fitness_score": [50.0, 80.0, 40.0, 10.0],
            "duration_seconds": [5.0, 10.0, 10.0, 10.0],
            "health_check_failure_score": [0.0] * 4,
            "health_check_response_time_score": [0.0] * 4,
            "krkn_failure_score": [0.0] * 4,
            "scenario": ["baseline", "s10", "s11", "s20"],
        }
    )
    # Keep only scenario "11" in Generation 2 (generation_id=1); its ID ("11") != 2.
    # Generation 2 regression (scenario_id=2) must be kept, while Gen 3 (scenario_id=3) is dropped.
    soup = BeautifulSoup(
        generate_html_report(
            df_results=df_all[df_all["scenario_id"] == "11"].copy(),
            df_results_all=df_all,
            filtered_scenario_ids=["11"],
        ),
        "html.parser",
    )
    anom_text = soup.find(id="tab-anomalies").get_text()
    assert "s11" in anom_text
    assert "Generation 2" in anom_text
    assert "Generation 3" not in anom_text
    assert "s20" not in anom_text
    assert "Anomalies: 2" in soup.find("p", class_="meta").get_text()

    # Conversely, selecting scenario_id="2" in Gen 1 (generation_id=0) must NOT leak
    # Generation 2's regression just because detect_fitness_regression sets scenario_id=2.
    df_reverse = pd.DataFrame(
        {
            "scenario_id": ["baseline", "2", "11"],
            "generation_id": [-1, 0, 1],
            "fitness_score": [50.0, 80.0, 40.0],
            "duration_seconds": [5.0, 10.0, 10.0],
            "health_check_failure_score": [0.0] * 3,
            "health_check_response_time_score": [0.0] * 3,
            "krkn_failure_score": [0.0] * 3,
            "scenario": ["baseline", "s2", "s11"],
        }
    )
    rev_soup = BeautifulSoup(
        generate_html_report(
            df_results=df_reverse[df_reverse["scenario_id"] == "2"].copy(),
            df_results_all=df_reverse,
            filtered_scenario_ids=["2"],
        ),
        "html.parser",
    )
    assert "Generation 2" not in rev_soup.find(id="tab-anomalies").get_text()
