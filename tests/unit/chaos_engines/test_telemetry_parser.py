"""Tests for krkn_ai.chaos_engines.telemetry_parser"""

import json

import pytest

from krkn_ai.chaos_engines.telemetry_parser import (
    extract_telemetry_from_log,
    strip_ansi,
    _try_json_extraction,
    _try_regex_extraction,
)


class TestStripAnsi:
    def test_removes_color_codes(self):
        text = "\x1b[37mINFO\x1b[0m some message"
        assert strip_ansi(text) == "INFO some message"

    def test_no_op_on_clean_text(self):
        text = "no ansi here"
        assert strip_ansi(text) == text

    def test_removes_multiple_codes(self):
        text = "\x1b[1m\x1b[33mWARNING\x1b[0m\x1b[0m"
        assert strip_ansi(text) == "WARNING"


class TestExtractTelemetryFromLog:
    """Test the full fallback chain: JSON -> regex -> default"""

    def test_multiline_telemetry_json(self):
        log = """
Chaos data:
{
  "telemetry": {
    "run_uuid": "run-123",
    "scenarios": [
      {"exit_status": 2}
    ]
  }
}
"""
        result = extract_telemetry_from_log(log, 0)
        assert result.exit_status == 2
        assert result.run_uuid == "run-123"
        assert result.resiliency_score is None

    def test_skips_empty_json_before_telemetry(self):
        log = """
Chaos data:
{}
{"telemetry": {"run_uuid": "run-456", "scenarios": [{"exit_status": 2}]}}
"""
        result = extract_telemetry_from_log(log, 0)
        assert result.exit_status == 2
        assert result.run_uuid == "run-456"

    def test_handles_brace_inside_string_value(self):
        log = """
Chaos data:
{
  "telemetry": {
    "run_uuid": "run-789",
    "scenarios": [
      {
        "exit_status": 2,
        "message": "output had } inside"
      }
    ]
  }
}
"""
        result = extract_telemetry_from_log(log, 0)
        assert result.exit_status == 2
        assert result.run_uuid == "run-789"

    def test_handles_ansi_codes_in_json_block(self):
        log = (
            "2026-06-02 11:10:39 [\x1b[37mINFO\x1b[0m] Chaos data:\n"
            '{"telemetry": {"run_uuid": "abc-123", '
            '"scenarios": [{"exit_status": 1}]}}\x1b[0m\n'
        )
        result = extract_telemetry_from_log(log, 0)
        assert result.exit_status == 1
        assert result.run_uuid == "abc-123"

    def test_handles_ansi_after_closing_brace(self):
        log = (
            "Chaos data:\n"
            "{\n"
            '  "telemetry": {\n'
            '    "run_uuid": "uuid-ansi",\n'
            '    "scenarios": [{"exit_status": 3}]\n'
            "  }\n"
            "}\x1b[0m\n"
        )
        result = extract_telemetry_from_log(log, 0)
        assert result.exit_status == 3
        assert result.run_uuid == "uuid-ansi"

    def test_no_marker_returns_default(self):
        log = "some random log without the marker"
        result = extract_telemetry_from_log(log, -1)
        assert result.exit_status == -1
        assert result.run_uuid is None

    def test_truncated_json_falls_back_to_regex(self):
        log = """
Chaos data:
{"telemetry": {"run_uuid": "regex-uuid", "scenarios": [{"exit_status": 5}]}
"""
        result = extract_telemetry_from_log(log, 99)
        assert result.exit_status == 5
        assert result.run_uuid == "regex-uuid"

    def test_completely_malformed_returns_default(self):
        log = """
Chaos data:
not json at all, just garbage text
"""
        result = extract_telemetry_from_log(log, 42)
        assert result.exit_status == 42
        assert result.run_uuid is None

    def test_exit_status_zero_is_not_confused_with_falsy(self):
        log = """
Chaos data:
{"telemetry": {"run_uuid": "zero-run", "scenarios": [{"exit_status": 0}]}}
"""
        result = extract_telemetry_from_log(log, -1)
        assert result.exit_status == 0
        assert result.run_uuid == "zero-run"

    def test_scenarios_as_non_list_skipped(self):
        """If scenarios is a dict instead of list, skip to next candidate or regex."""
        log = """
Chaos data:
{"telemetry": {"run_uuid": "bad", "scenarios": {"exit_status": 2}}}
{"telemetry": {"run_uuid": "good", "scenarios": [{"exit_status": 4}]}}
"""
        result = extract_telemetry_from_log(log, 0)
        assert result.exit_status == 4
        assert result.run_uuid == "good"

    def test_real_world_log_with_ansi(self):
        """Simulates the structure of a real krkn log with ANSI codes throughout."""
        log = (
            "2026-06-02 11:10:39,244 [\x1b[37mINFO\x1b[0m] Chaos data:\n"
            "{\n"
            '    "telemetry": {\n'
            '        "scenarios": [\n'
            "            {\n"
            '                "exit_status": 0,\n'
            '                "scenario": "scenarios/container_scenario.yaml"\n'
            "            }\n"
            "        ],\n"
            '        "run_uuid": "24f33551-128f-49c2-b668-1714e937bdde"\n'
            "    }\n"
            "}\x1b[0m\n"
            " _              _\n"
        )
        result = extract_telemetry_from_log(log, -1)
        assert result.exit_status == 0
        assert result.run_uuid == "24f33551-128f-49c2-b668-1714e937bdde"


class TestJsonExtraction:
    """Tests specifically for the JSON extraction path."""

    def test_returns_none_when_no_json_found(self):
        assert _try_json_extraction("no braces here", 0) is None

    def test_skips_non_dict_json(self):
        assert _try_json_extraction("[1, 2, 3]", 0) is None

    def test_skips_dict_without_telemetry(self):
        assert _try_json_extraction('{"foo": "bar"}', 0) is None

    def test_uses_default_when_exit_status_missing(self):
        text = '{"telemetry": {"run_uuid": "x", "scenarios": [{"other": 1}]}}'
        result = _try_json_extraction(text, 99)
        assert result.exit_status == 99
        assert result.run_uuid == "x"


class TestRegexExtraction:
    """Tests specifically for the regex fallback path."""

    def test_finds_exit_status_and_uuid(self):
        text = '"exit_status": 3, "run_uuid": "abc-def"'
        result = _try_regex_extraction(text)
        assert result.exit_status == 3
        assert result.run_uuid == "abc-def"

    def test_finds_exit_status_without_uuid(self):
        text = '"exit_status": 7'
        result = _try_regex_extraction(text)
        assert result.exit_status == 7
        assert result.run_uuid is None

    def test_returns_none_when_no_exit_status(self):
        text = "no relevant keys here"
        assert _try_regex_extraction(text) is None

    def test_handles_negative_exit_status(self):
        text = '"exit_status": -1, "run_uuid": "neg-test"'
        result = _try_regex_extraction(text)
        assert result.exit_status == -1
        assert result.run_uuid == "neg-test"

    def test_handles_ansi_around_values(self):
        text = '\x1b[37m"exit_status"\x1b[0m: 5, "run_uuid": "ansi-uuid"'
        result = _try_regex_extraction(text)
        assert result.exit_status == 5
        assert result.run_uuid == "ansi-uuid"

    def test_extracts_resiliency_score(self):
        text = '"exit_status": 0, "run_uuid": "u1", "resiliency_score": 85.5'
        result = _try_regex_extraction(text)
        assert result.resiliency_score == 85.5

    def test_resiliency_score_none_when_absent(self):
        text = '"exit_status": 0, "run_uuid": "u2"'
        result = _try_regex_extraction(text)
        assert result.resiliency_score is None


class TestResiliencyScoreExtraction:
    """Tests for resiliency score extraction from telemetry."""

    def test_json_extracts_resiliency_score(self):
        log = """
Chaos data:
{
  "telemetry": {
    "run_uuid": "r1",
    "scenarios": [{"exit_status": 0}],
    "overall_resiliency_report": {
      "resiliency_score": 100,
      "passed_slos": 27,
      "total_slos": 27
    }
  }
}
"""
        result = extract_telemetry_from_log(log, -1)
        assert result.exit_status == 0
        assert result.run_uuid == "r1"
        assert result.resiliency_score == 100.0

    def test_json_resiliency_score_none_when_report_absent(self):
        log = """
Chaos data:
{"telemetry": {"run_uuid": "r2", "scenarios": [{"exit_status": 0}]}}
"""
        result = extract_telemetry_from_log(log, -1)
        assert result.resiliency_score is None

    def test_json_resiliency_score_fractional(self):
        log = """
Chaos data:
{
  "telemetry": {
    "run_uuid": "r3",
    "scenarios": [{"exit_status": 0}],
    "overall_resiliency_report": {"resiliency_score": 72.5}
  }
}
"""
        result = extract_telemetry_from_log(log, -1)
        assert result.resiliency_score == 72.5


@pytest.mark.parametrize(
    "snapshot, errors, expected",
    [
        ({"unrecovered": [{"pod_name": "shipping"}], "error": None}, [], True),
        ({"unrecovered": [], "error": None}, [], False),
        (
            {"unrecovered": [{"pod_name": "shipping"}], "error": "injection failed"},
            [],
            False,
        ),
        (
            {"unrecovered": [{"pod_name": "shipping"}], "error": None},
            [{"message": "setup failed"}],
            False,
        ),
        ({"unrecovered": ["invalid"], "error": None}, [], False),
    ],
)
def test_recovery_failure_requires_structured_evidence(snapshot, errors, expected):
    log = "Chaos data:" + json.dumps(
        {
            "telemetry": {
                "scenarios": [{"exit_status": 1, "affected_pods": snapshot}],
                "error_logs": errors,
                "overall_resiliency_report": {"resiliency_score": 100},
            }
        }
    )

    result = extract_telemetry_from_log(log, 1)

    assert result.exit_status == 1
    assert result.recovery_failed is expected


def test_regex_fallback_does_not_infer_recovery_failure():
    result = extract_telemetry_from_log(
        'Chaos data: "exit_status": 1, "unrecovered": [{"pod_name": "shipping"}]',
        1,
    )
    assert result.recovery_failed is False


def test_error_in_another_snapshot_prevents_recovery_classification():
    log = "Chaos data:" + json.dumps(
        {
            "telemetry": {
                "scenarios": [
                    {
                        "exit_status": 1,
                        "affected_pods": {"unrecovered": [{"pod_name": "shipping"}]},
                        "affected_vmis": {"error": "target lookup failed"},
                    }
                ]
            }
        }
    )
    assert extract_telemetry_from_log(log, 1).recovery_failed is False


@pytest.mark.parametrize(
    "raw_exit, default_rc, expected",
    [
        (None, 1, 1),
        (None, 0, 0),
        (True, 1, 1),
        (False, 2, 2),
        (1.5, 1, 1),
        ("invalid", 1, 1),
        ({}, 1, 1),
        ("2", 1, 2),
        (2.0, 1, 2),
        (0, 1, 0),
    ],
)
def test_json_handles_null_and_invalid_exit_status(raw_exit, default_rc, expected):
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "run_uuid": "run-edge",
                "scenarios": [{"exit_status": raw_exit}],
            }
        }
    )
    result = extract_telemetry_from_log(log, default_rc)
    assert type(result.exit_status) is int
    assert result.exit_status == expected


@pytest.mark.parametrize(
    "raw_score",
    ["N/A", "", True, False, "nan", "inf", "-inf", {}, []],
)
def test_json_ignores_non_numeric_or_non_finite_resiliency_score(raw_score):
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "run_uuid": "run-score",
                "scenarios": [{"exit_status": 0}],
                "overall_resiliency_report": {"resiliency_score": raw_score},
            }
        }
    )
    result = extract_telemetry_from_log(log, -1)
    assert result.exit_status == 0
    assert result.resiliency_score is None


def test_regex_overflow_resiliency_score_returns_none():
    huge = "9" * 400
    log = f'Chaos data: "exit_status": 0, "resiliency_score": {huge}'
    result = extract_telemetry_from_log(log, -1)
    assert result.exit_status == 0
    assert result.resiliency_score is None


def test_bool_exit_status_does_not_trigger_recovery_failure():
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "scenarios": [
                    {
                        "exit_status": True,
                        "affected_pods": {"unrecovered": [{"pod_name": "shipping"}]},
                    }
                ]
            }
        }
    )
    result = extract_telemetry_from_log(log, 0)
    assert result.exit_status == 0
    assert result.recovery_failed is False


def test_boolean_invalid_fields_emit_single_warning(caplog):
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "scenarios": [{"exit_status": True}],
                "overall_resiliency_report": {"resiliency_score": False},
            }
        }
    )
    with caplog.at_level("WARNING", logger="krkn_ai.chaos_engines.telemetry_parser"):
        result = extract_telemetry_from_log(log, 1)

    assert result.exit_status == 1
    assert result.resiliency_score is None
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert any("Invalid exit_status True" in w for w in warnings)
    assert any(
        "non-numeric or non-finite resiliency_score: False" in w for w in warnings
    )


def test_large_invalid_values_are_truncated_in_warnings(caplog):
    huge = "x" * 5000
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "scenarios": [{"exit_status": huge}],
                "overall_resiliency_report": {"resiliency_score": huge},
            }
        }
    )
    with caplog.at_level("WARNING", logger="krkn_ai.chaos_engines.telemetry_parser"):
        result = extract_telemetry_from_log(log, 1)

    assert result.exit_status == 1
    assert result.resiliency_score is None
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert all(len(w) < 200 and "..." in w for w in warnings)


def test_boolean_invalid_fields_emit_single_warning(caplog):
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "scenarios": [{"exit_status": True}],
                "overall_resiliency_report": {"resiliency_score": False},
            }
        }
    )
    with caplog.at_level("WARNING", logger="krkn_ai.chaos_engines.telemetry_parser"):
        result = extract_telemetry_from_log(log, 1)

    assert result.exit_status == 1
    assert result.resiliency_score is None
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert any("Invalid exit_status True" in w for w in warnings)
    assert any("non-numeric or non-finite resiliency_score: False" in w for w in warnings)


def test_large_invalid_values_are_truncated_in_warnings(caplog):
    huge = "x" * 5000
    log = "Chaos data:\n" + json.dumps(
        {
            "telemetry": {
                "scenarios": [{"exit_status": huge}],
                "overall_resiliency_report": {"resiliency_score": huge},
            }
        }
    )
    with caplog.at_level("WARNING", logger="krkn_ai.chaos_engines.telemetry_parser"):
        result = extract_telemetry_from_log(log, 1)

    assert result.exit_status == 1
    assert result.resiliency_score is None
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert all(len(w) < 200 and "..." in w for w in warnings)
