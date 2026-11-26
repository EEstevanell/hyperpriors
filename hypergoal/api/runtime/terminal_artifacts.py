"""Helpers for run metadata and canonical terminal artifact persistence."""

from __future__ import annotations

from pathlib import Path

import hypergoal.api.runtime.metadata as runtime_metadata
import hypergoal.api.runtime.search_summary as runtime_search_summary
import hypergoal.api.runtime.stop_conditions as runtime_stop_conditions
from hypergoal.api.runtime.workflow_types import TerminalOutcome
from hypergoal.observability.renderers import RunViewState


def build_terminal_outcome(
    *,
    termination_reason: runtime_stop_conditions.SearchTerminationReason,
    error_message: str | None,
) -> TerminalOutcome:
    """Build validated terminal outcome shared across events and summaries."""

    if not runtime_stop_conditions.is_termination_reason(termination_reason):
        raise ValueError(
            "termination_reason must be canonical "
            "('max_generations_reached', 'max_evaluations_reached', "
            "'search_timeout_reached', 'stopped', 'error')."
        )
    success = termination_reason != "error"
    if success and error_message is not None:
        raise ValueError("terminal error_message must be null for successful outcomes.")
    if (not success) and (error_message is None or not error_message.strip()):
        raise ValueError(
            "terminal error_message must be non-empty when termination_reason='error'."
        )
    return TerminalOutcome(
        success=success,
        termination_reason=termination_reason,
        error_message=error_message,
    )


def build_run_config_metadata(
    *,
    run_id: str,
    objective_names: list[str],
    maximize: list[bool],
    max_generations: int,
    max_evaluations: int | None,
    search_timeout_s: float | None,
    random_state: int | None,
    search_metadata: dict[str, object],
    evaluation_metadata: dict[str, object],
    search_session_level: int,
    resolved_search_log_mode: str,
    effective_search_log_mode: str,
    resolved_search_tty_policy: str,
    effective_search_tty_policy: str,
    observability_payload: dict[str, object],
    telemetry_mode: str,
    telemetry_sinks: tuple[str, ...],
    telemetry_snapshot_period_s: float,
    telemetry_hypervolume_reference: tuple[float, ...] | None,
    telemetry_emit_periodic_snapshots: bool,
    external_config_payload: dict[str, object],
) -> dict[str, object]:
    """Build deterministic run-config metadata payload."""

    return {
        "run_id": run_id,
        "objective_names": objective_names,
        "maximize": maximize,
        "max_generations": max_generations,
        "max_evaluations": max_evaluations,
        "search_timeout_s": search_timeout_s,
        "random_state": random_state,
        "search": search_metadata,
        "evaluation": evaluation_metadata,
        "logging": {
            "console_log_level": search_session_level,
            "search_log_mode": resolved_search_log_mode,
            "effective_search_log_mode": effective_search_log_mode,
            "search_tty_policy": resolved_search_tty_policy,
            "effective_search_tty_policy": effective_search_tty_policy,
        },
        "observability": observability_payload,
        "telemetry": {
            "mode": telemetry_mode,
            "sinks": list(telemetry_sinks),
            "snapshot_period_s": telemetry_snapshot_period_s,
            "emit_periodic_snapshots": bool(telemetry_emit_periodic_snapshots),
            "hypervolume_reference": (
                list(telemetry_hypervolume_reference)
                if telemetry_hypervolume_reference is not None
                else None
            ),
        },
        "external_config": external_config_payload,
    }


def ensure_metadata_files(
    *,
    run_root: Path,
    run_id: str,
    search_space_metadata: dict[str, object],
    search_space_metadata_path: Path,
    search_registry_manifest: dict[str, object],
    search_registry_manifest_path: Path,
    run_config_metadata: dict[str, object],
    run_config_metadata_path: Path,
) -> tuple[Path, Path, Path]:
    """Ensure canonical metadata files exist and return their paths."""

    metadata_path = search_space_metadata_path
    registry_manifest_path = search_registry_manifest_path
    run_config_path = run_config_metadata_path
    if not metadata_path.exists():
        metadata_path = runtime_metadata.persist_search_space_metadata(
            run_root=run_root,
            run_id=run_id,
            metadata=search_space_metadata,
        )
    if not registry_manifest_path.exists():
        registry_manifest_path = runtime_metadata.persist_search_registry_manifest(
            run_root=run_root,
            run_id=run_id,
            metadata=search_registry_manifest,
        )
    if not run_config_path.exists():
        run_config_path = runtime_metadata.persist_run_config_metadata(
            run_root=run_root,
            run_id=run_id,
            metadata=run_config_metadata,
        )
    return metadata_path, registry_manifest_path, run_config_path


def build_search_summary(
    *,
    run_id: str,
    run_root: Path,
    evidence_root: Path,
    artifacts_root: Path,
    run_config_path: Path,
    state: RunViewState,
    results_count: int,
    terminal: TerminalOutcome,
) -> runtime_search_summary.SearchSummary:
    """Build canonical search-summary payload from terminal outcome + state."""

    telemetry_summary_path = artifacts_root / "telemetry_run_summary.json"
    return runtime_search_summary.SearchSummary(
        schema_version=runtime_search_summary.SEARCH_SUMMARY_SCHEMA_VERSION,
        run_id=run_id,
        run_root=str(run_root),
        success=terminal.success,
        termination_reason=terminal.termination_reason,
        error_message=terminal.error_message,
        generations_completed=(
            0 if state.current_generation is None else int(state.current_generation) + 1
        ),
        total_evaluated=int(state.total_evaluated),
        success_count=int(state.success_count),
        error_count=int(state.error_count),
        pareto_size=int(results_count),
        artifacts=runtime_search_summary.SearchSummaryArtifacts(
            evidence_root=str(evidence_root),
            events_jsonl=str(artifacts_root / "events.jsonl"),
            best_candidates_json=str(artifacts_root / "best_candidates.json"),
            run_config_json=str(run_config_path),
            telemetry_run_summary_json=(
                str(telemetry_summary_path) if telemetry_summary_path.exists() else None
            ),
        ),
    )


def persist_canonical_search_summary(
    *,
    run_root: Path,
    summary: runtime_search_summary.SearchSummary,
) -> Path:
    """Persist canonical search summary and return the output path."""

    return runtime_search_summary.persist_search_summary(
        run_root=run_root,
        summary=summary,
    )
