from __future__ import annotations

import pytest

from hypergoal.observability.telemetry.schema import (
    validate_event_row,
    validate_front_snapshot_row,
    validate_generation_summary_row,
    validate_run_summary_row,
)


def test_schema_validators_accept_minimum_required_rows() -> None:
    validate_event_row(
        {
            "schema_version": "telemetry",
            "event_type": "run_start",
            "timestamp": "2026-01-01T00:00:00+00:00",
            "run_id": "run",
            "runtime_seq": 1,
            "payload": {},
        }
    )


def test_schema_validators_accept_additive_generation_summary_fields() -> None:
    validate_generation_summary_row(
        {
            "schema_version": "telemetry",
            "timestamp": "2026-01-01T00:00:01+00:00",
            "run_id": "run",
            "generation": 1,
            "evaluated_count": 2,
            "success_count": 2,
            "error_count": 0,
            "pareto_front_size": 1,
            "objective_stats": {},
            "best_so_far": {},
            "hypervolume": None,
            "hypervolume_unavailable_reason": "telemetry_mode_basic",
            "latency_p99_ms": None,
            "unique_pipeline_ratio": 1.0,
            "duplicate_pipeline_ratio": 0.0,
            "source_counts": {"base": 1, "effective": 1},
            "observable_stats": {},
            "objective_stats_by_source": {"base": {}, "effective": {}},
            "observable_stats_by_source": {"base": {}, "effective": {}},
            "objective_deltas": {},
            "observable_deltas": {},
            "objective_deltas_by_source": {"base": {}, "effective": {}},
            "observable_deltas_by_source": {"base": {}, "effective": {}},
            "source_comparison": {
                "objectives": {},
                "observables": {},
                "success_rate_effective_minus_base": None,
                "error_rate_effective_minus_base": None,
            },
            "hyperpriors": {
                "backend": "llm",
                "analysis_call_count": 1,
                "llm": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                    "request_count": 1,
                    "retry_count": 0,
                    "parse_success": True,
                    "validation_success": True,
                    "provider_error_count": 0,
                    "latency_ms": None,
                },
            },
        }
    )
    validate_generation_summary_row(
        {
            "schema_version": "telemetry",
            "timestamp": "2026-01-01T00:00:01+00:00",
            "run_id": "run",
            "generation": 0,
            "evaluated_count": 1,
            "success_count": 1,
            "error_count": 0,
            "pareto_front_size": 1,
            "objective_stats": {},
            "best_so_far": {},
            "hypervolume": None,
            "hypervolume_unavailable_reason": "telemetry_mode_basic",
            "latency_p99_ms": None,
            "unique_pipeline_ratio": 1.0,
            "duplicate_pipeline_ratio": 0.0,
            "source_counts": {},
        }
    )
    validate_front_snapshot_row(
        {
            "schema_version": "telemetry",
            "timestamp": "2026-01-01T00:00:01+00:00",
            "run_id": "run",
            "generation": 0,
            "front_size": 1,
            "candidates": [],
        }
    )
    validate_run_summary_row(
        {
            "schema_version": "telemetry",
            "run_id": "run",
            "started_at": "2026-01-01T00:00:00+00:00",
            "ended_at": "2026-01-01T00:00:02+00:00",
            "termination_reason": "max_generations_reached",
            "total_generations": 1,
            "total_evaluated": 1,
            "final_pareto_front_size": 1,
            "best_so_far": {},
            "telemetry_mode": "basic",
            "telemetry_sinks": ["local"],
        }
    )


def test_schema_validators_reject_wrong_version() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        validate_event_row(
            {
                "schema_version": "telemetry_invalid",
                "event_type": "run_start",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "run_id": "run",
                "runtime_seq": 1,
                "payload": {},
            }
        )


def test_schema_validators_reject_non_mapping_additive_generation_fields() -> None:
    with pytest.raises(ValueError, match="observable_stats"):
        validate_generation_summary_row(
            {
                "schema_version": "telemetry",
                "timestamp": "2026-01-01T00:00:01+00:00",
                "run_id": "run",
                "generation": 0,
                "evaluated_count": 1,
                "success_count": 1,
                "error_count": 0,
                "pareto_front_size": 1,
                "objective_stats": {},
                "best_so_far": {},
                "hypervolume": None,
                "hypervolume_unavailable_reason": "telemetry_mode_basic",
                "latency_p99_ms": None,
                "unique_pipeline_ratio": 1.0,
                "duplicate_pipeline_ratio": 0.0,
                "source_counts": {},
                "observable_stats": [],
            }
        )
