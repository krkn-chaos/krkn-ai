import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from bs4 import BeautifulSoup
from streamlit.testing.v1 import AppTest

from krkn_ai.dashboard import app as dashboard_app
from krkn_ai.dashboard.report_generator import generate_html_report
from krkn_ai.dashboard.app import (
    get_monitor_config,
    is_execution_running,
    get_run_status,
)
from krkn_ai.constants import (
    STATUS_STARTED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_CANCELLED,
)


def test_get_monitor_config():
    with patch("sys.argv", ["app.py", "--output-dir", "/custom/dir"]):
        config = get_monitor_config()
        assert config["output_dir"] == "/custom/dir"


def test_get_monitor_config_default():
    with patch("sys.argv", ["app.py"]):
        config = get_monitor_config()
        assert config["output_dir"] == "./"


def test_is_execution_running_no_file():
    assert is_execution_running("/non/existent/dir") is False


def test_is_execution_running_true():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "results.json"), "w") as f:
            json.dump({"status": STATUS_STARTED}, f)

        assert is_execution_running(tmpdir) is True


def test_is_execution_running_false():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "results.json"), "w") as f:
            json.dump({"status": STATUS_COMPLETED}, f)

        assert is_execution_running(tmpdir) is False


def test_get_run_status_no_file():
    assert get_run_status("/non/existent/dir") is None


def test_get_run_status_valid():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "results.json"), "w") as f:
            json.dump({"status": STATUS_FAILED}, f)

        assert get_run_status(tmpdir) == STATUS_FAILED


@pytest.mark.parametrize("completed", [0, 1])
def test_cancelled_run_summary_uses_finalized_fitness(tmp_path, completed):
    reports = tmp_path / "reports"
    reports.mkdir()
    rows = (
        [
            {"generation_id": 0, "scenario_id": i, "fitness_score": i * 10}
            for i in range(1, 5)
        ]
        if completed
        else []
    )
    rows.append({"generation_id": completed, "scenario_id": 5, "fitness_score": 90})
    df = pd.DataFrame(rows).assign(
        scenario="dummy-scenario",
        duration_seconds=10,
        parameters="duration=10",
        health_check_failure_score=0,
        health_check_response_time_score=0,
        krkn_failure_score=0,
    )
    df.to_csv(reports / "all.csv", index=False)
    (tmp_path / "results.json").write_text(json.dumps({"status": STATUS_CANCELLED}))
    (tmp_path / "progress.json").write_text(
        json.dumps(
            {
                "status": STATUS_CANCELLED,
                "completedGenerations": completed,
                "cancelledGeneration": completed,
                "fitnessFinalByScenario": {
                    f"{row['generation_id']}:{row['scenario_id']}": (
                        row["generation_id"] < completed
                    )
                    for row in rows
                },
            }
        )
    )

    with patch("sys.argv", ["app.py", "--output-dir", str(tmp_path)]):
        app = AppTest.from_file(
            str(Path(dashboard_app.__file__).resolve()), default_timeout=30
        ).run()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Generations Completed"] == str(completed)
    assert metrics["Scenarios Executed"] == str(len(rows))
    assert metrics["Best Fitness Score"] == ("40.0%" if completed else "—")
    assert metrics["Avg Fitness Score"] == ("25.0%" if completed else "—")
    assert app.sidebar.warning[0].value == "Execution cancelled."
    assert any("Provisional Fitness" in header.value for header in app.header)
    assert any(
        "scenario_id" in table.value.columns
        and table.value["scenario_id"].tolist() == [5]
        for table in app.dataframe
    )

    if completed:
        with patch("sys.argv", ["app.py", "--output-dir", str(tmp_path)]):
            for ranking, expected_count, expected_average in [
                ("Top K scenarios by above score", "4", "30.0%"),
                ("Top P(%) scenarios by above score", "2", "40.0%"),
            ]:
                app.sidebar.radio[0].set_value(ranking).run()
                assert not app.exception
                metrics = {metric.label: metric.value for metric in app.metric}
                assert metrics["Best Fitness Score"] == "40.0%"
                assert metrics["Avg Fitness Score"] == expected_average
                assert metrics["Scenarios Executed"] == expected_count
                assert any(
                    "scenario_id" in table.value.columns
                    and table.value["scenario_id"].tolist() == [5]
                    for table in app.dataframe
                )

                # Exercise the dashboard's actual export with the active filters.
                exported_reports = []

                def capture_report(**kwargs):
                    html = generate_html_report(**kwargs)
                    exported_reports.append(html)
                    return html

                with patch(
                    "krkn_ai.dashboard.report_generator.generate_html_report",
                    side_effect=capture_report,
                ):
                    app.sidebar.button[0].click().run()
                assert not app.exception
                soup = BeautifulSoup(exported_reports[0], "html.parser")
                section = soup.find(id="tab-dashboard")
                summary = {
                    card.select_one(".metric-lbl").get_text(): card.select_one(
                        ".metric-val"
                    ).get_text()
                    for card in section.select(".metric-card")
                }
                assert summary["Best Fitness"] == "40.0%"
                assert summary["Avg Fitness"] == expected_average
                assert summary["Scenarios"] == expected_count
                assert "Provisional Fitness Results" in section.get_text()

            # A provisional scenario remains selectable for inspection.
            app.sidebar.radio[0].set_value("All")
            app.sidebar.multiselect[2].set_value([5]).run()
            assert not app.exception
            metrics = {metric.label: metric.value for metric in app.metric}
            assert metrics["Best Fitness Score"] == "—"
            assert metrics["Scenarios Executed"] == "1"
            assert any(
                "scenario_id" in table.value.columns
                and table.value["scenario_id"].tolist() == [5]
                for table in app.dataframe
            )

            app.sidebar.multiselect[0].set_value([1]).run()
            assert not app.exception
            assert any(
                "No scenarios match the selected filters" in warning.value
                for warning in app.warning
            )


@pytest.mark.parametrize(
    "csv_exists, message",
    [
        (False, "No scenario results file found yet"),
        (True, "`reports/all.csv` exists but is empty"),
    ],
)
def test_empty_run_guidance_with_progress_metadata(tmp_path, csv_exists, message):
    (tmp_path / "results.json").write_text(json.dumps({"status": STATUS_CANCELLED}))
    (tmp_path / "progress.json").write_text(
        json.dumps({"completedGenerations": 0, "fitnessFinalByScenario": {}})
    )
    if csv_exists:
        reports = tmp_path / "reports"
        reports.mkdir()
        (reports / "all.csv").write_text("generation_id,scenario_id,fitness_score\n")

    with patch("sys.argv", ["app.py", "--output-dir", str(tmp_path)]):
        app = AppTest.from_file(
            str(Path(dashboard_app.__file__).resolve()), default_timeout=30
        ).run()

    assert not app.exception
    assert any(message in info.value for info in app.info)
