"""Canonical search-summary schema, validation, and persistence helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path

import hypergoal.api.runtime.stop_conditions as runtime_stop_conditions

SEARCH_SUMMARY_SCHEMA_VERSION = "search_summary.v1"
_SEARCH_SUMMARY_FILENAME = "search_summary.json"
_ARTIFACT_KEYS: tuple[str, ...] = (
    "evidence_root",
    "events_jsonl",
    "best_candidates_json",
    "run_config_json",
    "telemetry_run_summary_json",
)


@dataclass(frozen=True, slots=True)
class SearchSummaryArtifacts:
    """Artifact pointers included in canonical search summary payloads."""

    evidence_root: str
    events_jsonl: str
    best_candidates_json: str
    run_config_json: str
    telemetry_run_summary_json: str | None


@dataclass(frozen=True, slots=True)
class SearchSummary:
    """Typed canonical summary for one search run."""

    schema_version: str
    run_id: str
    run_root: str
    success: bool
    termination_reason: runtime_stop_conditions.SearchTerminationReason
    error_message: str | None
    generations_completed: int
    total_evaluated: int
    success_count: int
    error_count: int
    pareto_size: int
    artifacts: SearchSummaryArtifacts


def search_summary_path(*, run_root: Path) -> Path:
    """Return canonical summary path for a run root."""

    return run_root / "meta" / _SEARCH_SUMMARY_FILENAME


def serialize_search_summary(summary: SearchSummary) -> dict[str, object]:
    """Convert `SearchSummary` to deterministic JSON payload."""

    return {
        "schema_version": summary.schema_version,
        "run_id": summary.run_id,
        "run_root": summary.run_root,
        "success": bool(summary.success),
        "termination_reason": summary.termination_reason,
        "error_message": summary.error_message,
        "generations_completed": int(summary.generations_completed),
        "total_evaluated": int(summary.total_evaluated),
        "success_count": int(summary.success_count),
        "error_count": int(summary.error_count),
        "pareto_size": int(summary.pareto_size),
        "artifacts": {
            "evidence_root": summary.artifacts.evidence_root,
            "events_jsonl": summary.artifacts.events_jsonl,
            "best_candidates_json": summary.artifacts.best_candidates_json,
            "run_config_json": summary.artifacts.run_config_json,
            "telemetry_run_summary_json": summary.artifacts.telemetry_run_summary_json,
        },
    }


def parse_search_summary(payload: Mapping[str, object]) -> SearchSummary:
    """Parse and validate canonical search summary payload."""

    schema_version = _require_non_empty_str(
        payload.get("schema_version"),
        field="search_summary.schema_version",
    )
    if schema_version != SEARCH_SUMMARY_SCHEMA_VERSION:
        raise ValueError(
            "search_summary.schema_version must equal "
            f"{SEARCH_SUMMARY_SCHEMA_VERSION!r} (got {schema_version!r})."
        )

    run_id = _require_non_empty_str(
        payload.get("run_id"), field="search_summary.run_id"
    )
    run_root = _require_non_empty_str(
        payload.get("run_root"),
        field="search_summary.run_root",
    )
    success = _require_bool(payload.get("success"), field="search_summary.success")
    termination_reason_raw = _require_non_empty_str(
        payload.get("termination_reason"),
        field="search_summary.termination_reason",
    )
    if not runtime_stop_conditions.is_termination_reason(termination_reason_raw):
        raise ValueError(
            "search_summary.termination_reason must be a canonical value "
            "('max_generations_reached', 'max_evaluations_reached', "
            "'search_timeout_reached', 'stopped', 'error')."
        )
    termination_reason = termination_reason_raw

    error_message = _require_nullable_non_empty_str(
        payload.get("error_message"),
        field="search_summary.error_message",
    )
    generations_completed = _require_non_negative_int(
        payload.get("generations_completed"),
        field="search_summary.generations_completed",
    )
    total_evaluated = _require_non_negative_int(
        payload.get("total_evaluated"),
        field="search_summary.total_evaluated",
    )
    success_count = _require_non_negative_int(
        payload.get("success_count"),
        field="search_summary.success_count",
    )
    error_count = _require_non_negative_int(
        payload.get("error_count"),
        field="search_summary.error_count",
    )
    pareto_size = _require_non_negative_int(
        payload.get("pareto_size"),
        field="search_summary.pareto_size",
    )

    artifacts_raw = payload.get("artifacts")
    if not isinstance(artifacts_raw, Mapping):
        raise ValueError("search_summary.artifacts must be a JSON object.")
    _validate_artifact_keys(artifacts_raw)
    artifacts = SearchSummaryArtifacts(
        evidence_root=_require_non_empty_str(
            artifacts_raw.get("evidence_root"),
            field="search_summary.artifacts.evidence_root",
        ),
        events_jsonl=_require_non_empty_str(
            artifacts_raw.get("events_jsonl"),
            field="search_summary.artifacts.events_jsonl",
        ),
        best_candidates_json=_require_non_empty_str(
            artifacts_raw.get("best_candidates_json"),
            field="search_summary.artifacts.best_candidates_json",
        ),
        run_config_json=_require_non_empty_str(
            artifacts_raw.get("run_config_json"),
            field="search_summary.artifacts.run_config_json",
        ),
        telemetry_run_summary_json=_require_nullable_non_empty_str(
            artifacts_raw.get("telemetry_run_summary_json"),
            field="search_summary.artifacts.telemetry_run_summary_json",
        ),
    )

    if success and termination_reason == "error":
        raise ValueError(
            "search_summary.success=true is incompatible with "
            "search_summary.termination_reason='error'."
        )
    if (not success) and termination_reason != "error":
        raise ValueError(
            "search_summary.success=false requires "
            "search_summary.termination_reason='error'."
        )
    if (not success) and error_message is None:
        raise ValueError(
            "search_summary.error_message must be non-null when success=false."
        )
    if success and error_message is not None:
        raise ValueError("search_summary.error_message must be null when success=true.")

    return SearchSummary(
        schema_version=schema_version,
        run_id=run_id,
        run_root=run_root,
        success=success,
        termination_reason=termination_reason,
        error_message=error_message,
        generations_completed=generations_completed,
        total_evaluated=total_evaluated,
        success_count=success_count,
        error_count=error_count,
        pareto_size=pareto_size,
        artifacts=artifacts,
    )


def persist_search_summary(*, run_root: Path, summary: SearchSummary) -> Path:
    """Persist canonical summary under `<run_root>/meta/search_summary.json`."""

    target = search_summary_path(run_root=run_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(serialize_search_summary(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return target


def load_search_summary(path: Path) -> SearchSummary:
    """Load and validate canonical search summary payload from disk."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("search_summary payload must be a JSON object.")
    return parse_search_summary(payload)


def _require_non_empty_str(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _require_nullable_non_empty_str(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be null or a non-empty string.")
    return value


def _require_bool(value: object, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean.")
    return value


def _require_non_negative_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer.")
    if value < 0:
        raise ValueError(f"{field} must be >= 0.")
    return int(value)


def _validate_artifact_keys(payload: Mapping[str, object]) -> None:
    keys = set(payload.keys())
    expected = set(_ARTIFACT_KEYS)
    if keys != expected:
        missing = sorted(expected - keys)
        unexpected = sorted(keys - expected)
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys={missing}")
        if unexpected:
            parts.append(f"unexpected keys={unexpected}")
        detail = ", ".join(parts) if parts else "invalid keys"
        raise ValueError(
            f"search_summary.artifacts must include fixed keys ({detail})."
        )
