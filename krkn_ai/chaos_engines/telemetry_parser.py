"""
Telemetry extraction from Krkn run logs.

Extracts exit_status, run_uuid, and resiliency_score from the "Chaos data:"
JSON telemetry block emitted by Krkn at the end of a run.

Fallback chain:
  1. JSON decode via raw_decode (handles ANSI codes, trailing garbage)
  2. Regex pattern matching for exit_status / run_uuid / resiliency_score keys
  3. Return caller-supplied default
"""

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Optional

from krkn_ai.utils.logger import get_logger

logger = get_logger(__name__)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")

_EXIT_STATUS_RE = re.compile(r'"exit_status"\s*:\s*(-?\d+)')
_RUN_UUID_RE = re.compile(r'"run_uuid"\s*:\s*"([^"]+)"')
_RESILIENCY_SCORE_RE = re.compile(r'"resiliency_score"\s*:\s*(\d+(?:\.\d+)?)')

CHAOS_DATA_MARKER = "Chaos data:"


@dataclass
class TelemetryResult:
    exit_status: int
    run_uuid: Optional[str] = None
    resiliency_score: Optional[float] = None
    recovery_failed: bool = False


_MAX_LOG_VALUE_LEN = 100


def _format_invalid_value(raw: Any, max_len: int = _MAX_LOG_VALUE_LEN) -> str:
    """Return a bounded repr of an invalid telemetry value for safe logging."""
    if isinstance(raw, str) and len(raw) > max_len:
        return f"{repr(raw[:max_len])}..."
    preview = repr(raw)
    if len(preview) > max_len:
        return f"{preview[:max_len]}..."
    return preview


def _parse_exit_status(
    raw: Any, default_returncode: int, *, log_invalid: bool = True
) -> int:
    """Coerce telemetry exit_status to int, falling back to default_returncode."""
    if raw is None:
        return default_returncode
    if not isinstance(raw, bool):
        if isinstance(raw, int):
            return raw
        if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
            return int(raw)
        if isinstance(raw, str):
            try:
                return int(raw.strip())
            except ValueError:
                pass
    if log_invalid:
        logger.warning(
            "Invalid exit_status %s in telemetry, using default %d",
            _format_invalid_value(raw),
            default_returncode,
        )
    return default_returncode


def _parse_resiliency_score(raw: Any) -> Optional[float]:
    """Coerce resiliency_score to a finite float, or None if absent/invalid."""
    if raw is None:
        return None
    if not isinstance(raw, bool) and isinstance(raw, (int, float, str)):
        try:
            score = float(raw)
        except (ValueError, TypeError):
            score = math.nan
        if math.isfinite(score):
            return score
    logger.warning(
        "Ignoring non-numeric or non-finite resiliency_score: %s",
        _format_invalid_value(raw),
    )
    return None


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from text."""
    return _ANSI_ESCAPE_RE.sub("", text)


def extract_telemetry_from_log(log: str, default_returncode: int) -> TelemetryResult:
    """
    Extract Krkn return code, run_uuid, and resiliency_score from a run log.

    Fallback chain:
      1. Locate "Chaos data:" marker, strip ANSI, then use JSONDecoder.raw_decode
         to find a valid telemetry JSON object.
      2. If JSON decode fails, use regex to find values directly.
      3. Return default_returncode if nothing is found.

    Returns:
        TelemetryResult with extracted values.
    """
    marker_idx = log.find(CHAOS_DATA_MARKER)
    if marker_idx == -1:
        logger.warning("Could not find '%s' in log", CHAOS_DATA_MARKER)
        return TelemetryResult(exit_status=default_returncode)

    after_marker = log[marker_idx + len(CHAOS_DATA_MARKER) :]

    result = _try_json_extraction(after_marker, default_returncode)
    if result is not None:
        return result

    result = _try_regex_extraction(after_marker)
    if result is not None:
        return result

    logger.warning("No exit_status found in telemetry data")
    return TelemetryResult(exit_status=default_returncode)


def _try_json_extraction(
    text: str, default_returncode: int
) -> Optional[TelemetryResult]:
    """
    Attempt JSON-based extraction using raw_decode after stripping ANSI codes.
    Scans for valid JSON objects and validates the telemetry structure.
    """
    clean_text = strip_ansi(text)
    decoder = json.JSONDecoder()
    search_idx = 0

    while True:
        object_start = clean_text.find("{", search_idx)
        if object_start == -1:
            break

        try:
            obj, object_end = decoder.raw_decode(clean_text[object_start:])
        except (json.JSONDecodeError, ValueError):
            search_idx = object_start + 1
            continue

        search_idx = object_start + object_end

        if not isinstance(obj, dict):
            continue

        telemetry = obj.get("telemetry")
        if not isinstance(telemetry, dict):
            continue

        scenarios = telemetry.get("scenarios")
        if not isinstance(scenarios, list) or not scenarios:
            continue

        first = scenarios[0]
        if not isinstance(first, dict):
            continue

        exit_status = _parse_exit_status(first.get("exit_status"), default_returncode)
        run_uuid = telemetry.get("run_uuid", None)

        resiliency_score = None
        report = telemetry.get("overall_resiliency_report")
        if isinstance(report, dict):
            resiliency_score = _parse_resiliency_score(report.get("resiliency_score"))

        logger.debug("Extracted exit_status: %s (json)", exit_status)
        logger.debug("Extracted run_uuid: %s (json)", run_uuid)
        logger.debug("Extracted resiliency_score: %s (json)", resiliency_score)
        return TelemetryResult(
            exit_status=exit_status,
            run_uuid=run_uuid,
            resiliency_score=resiliency_score,
            recovery_failed=_has_recovery_failure(first, telemetry),
        )

    return None


def _has_recovery_failure(scenario: dict, telemetry: dict) -> bool:
    if _parse_exit_status(scenario.get("exit_status"), -1, log_invalid=False) not in (
        1,
        2,
    ):
        return False
    errors = telemetry.get("error_logs", [])
    if not isinstance(errors, list) or errors:
        return False
    recovery_failed = False
    for key in ("affected_pods", "affected_vmis"):
        snapshot = scenario.get(key)
        if not isinstance(snapshot, dict):
            continue
        if snapshot.get("error") is not None:
            return False
        unrecovered = snapshot.get("unrecovered")
        if (
            isinstance(unrecovered, list)
            and unrecovered
            and all(isinstance(target, dict) and target for target in unrecovered)
        ):
            recovery_failed = True
    return recovery_failed


def _try_regex_extraction(text: str) -> Optional[TelemetryResult]:
    """
    Fallback: use regex to locate exit_status, run_uuid, and resiliency_score
    directly from the raw (or ANSI-contaminated) text.
    """
    clean_text = strip_ansi(text)

    exit_match = _EXIT_STATUS_RE.search(clean_text)
    if not exit_match:
        return None

    exit_status = int(exit_match.group(1))
    uuid_match = _RUN_UUID_RE.search(clean_text)
    run_uuid = uuid_match.group(1) if uuid_match else None

    resiliency_match = _RESILIENCY_SCORE_RE.search(clean_text)
    resiliency_score = (
        _parse_resiliency_score(resiliency_match.group(1)) if resiliency_match else None
    )

    logger.debug("Extracted exit_status: %s (regex)", exit_status)
    logger.debug("Extracted run_uuid: %s (regex)", run_uuid)
    logger.debug("Extracted resiliency_score: %s (regex)", resiliency_score)
    return TelemetryResult(
        exit_status=exit_status,
        run_uuid=run_uuid,
        resiliency_score=resiliency_score,
    )
