"""Telemetry schema constants."""

from __future__ import annotations

from collections.abc import Mapping

TELEMETRY_SCHEMA_VERSION = "telemetry"

TELEMETRY_EVENT_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "event_type",
    "timestamp",
    "run_id",
    "runtime_seq",
    "payload",
)

TELEMETRY_GENERATION_SUMMARY_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "timestamp",
    "run_id",
    "generation",
    "evaluated_count",
    "success_count",
    "error_count",
    "pareto_front_size",
    "objective_stats",
    "best_so_far",
    "hypervolume",
    "hypervolume_unavailable_reason",
    "latency_p99_ms",
    "unique_pipeline_ratio",
    "duplicate_pipeline_ratio",
    "source_counts",
)

TELEMETRY_FRONT_SNAPSHOT_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "timestamp",
    "run_id",
    "generation",
    "front_size",
    "candidates",
)

TELEMETRY_RUN_SUMMARY_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "run_id",
    "started_at",
    "ended_at",
    "termination_reason",
    "total_generations",
    "total_evaluated",
    "final_pareto_front_size",
    "best_so_far",
    "telemetry_mode",
    "telemetry_sinks",
)


def validate_event_row(row: Mapping[str, object]) -> None:
    """Validate minimum schema for telemetry event rows."""

    _ensure_required_keys(
        row=row,
        required=TELEMETRY_EVENT_REQUIRED_KEYS,
        row_name="telemetry_events.jsonl row",
    )
    _ensure_schema_version(row=row, row_name="telemetry_events.jsonl row")


def validate_generation_summary_row(row: Mapping[str, object]) -> None:
    """Validate minimum schema for telemetry generation summary rows."""

    _ensure_required_keys(
        row=row,
        required=TELEMETRY_GENERATION_SUMMARY_REQUIRED_KEYS,
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_schema_version(
        row=row,
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="observable_stats",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="objective_stats_by_source",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="observable_stats_by_source",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="objective_deltas",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="observable_deltas",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="objective_deltas_by_source",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="observable_deltas_by_source",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="source_comparison",
        row_name="telemetry_generation_summary.jsonl row",
    )
    _ensure_optional_mapping(
        row=row,
        key="hyperpriors",
        row_name="telemetry_generation_summary.jsonl row",
    )
    hyperpriors = row.get("hyperpriors")
    if isinstance(hyperpriors, Mapping):
        _ensure_optional_mapping(
            row=hyperpriors,
            key="llm",
            row_name="telemetry_generation_summary.jsonl row.hyperpriors",
        )


def validate_front_snapshot_row(row: Mapping[str, object]) -> None:
    """Validate minimum schema for telemetry front snapshot rows."""

    _ensure_required_keys(
        row=row,
        required=TELEMETRY_FRONT_SNAPSHOT_REQUIRED_KEYS,
        row_name="telemetry_front_snapshots.jsonl row",
    )
    _ensure_schema_version(
        row=row,
        row_name="telemetry_front_snapshots.jsonl row",
    )


def validate_run_summary_row(row: Mapping[str, object]) -> None:
    """Validate minimum schema for telemetry run summary rows."""

    _ensure_required_keys(
        row=row,
        required=TELEMETRY_RUN_SUMMARY_REQUIRED_KEYS,
        row_name="telemetry_run_summary.json row",
    )
    _ensure_schema_version(row=row, row_name="telemetry_run_summary.json row")


def _ensure_required_keys(
    *,
    row: Mapping[str, object],
    required: tuple[str, ...],
    row_name: str,
) -> None:
    missing = [key for key in required if key not in row]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{row_name} is missing required key(s): {joined}.")


def _ensure_schema_version(*, row: Mapping[str, object], row_name: str) -> None:
    version = row.get("schema_version")
    if version != TELEMETRY_SCHEMA_VERSION:
        raise ValueError(
            f"{row_name} must use schema_version={TELEMETRY_SCHEMA_VERSION!r} "
            f"(got {version!r})."
        )


def _ensure_optional_mapping(
    *,
    row: Mapping[str, object],
    key: str,
    row_name: str,
) -> None:
    value = row.get(key)
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError(f"{row_name} key {key!r} must be a mapping when present.")
