from __future__ import annotations

import time
import pytest

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.search_runtime.state_models import (
    ModelDeltaRow,
    ModelSnapshotRow,
)
from hypergoal.observability.telemetry.aggregator import SearchTelemetryAggregator
from hypergoal.observability.telemetry.config import TelemetryConfig
from hypergoal.observability.telemetry.schema import (
    TELEMETRY_EVENT_REQUIRED_KEYS,
    TELEMETRY_FRONT_SNAPSHOT_REQUIRED_KEYS,
    TELEMETRY_GENERATION_SUMMARY_REQUIRED_KEYS,
    TELEMETRY_RUN_SUMMARY_REQUIRED_KEYS,
)


def test_aggregator_basic_emits_required_rows_and_stats() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-basic",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=10.0,
            hypervolume_reference=None,
        ),
    )
    state = RunViewState(run_id="run-basic", mode="plain")

    events = [
        RunEvent(
            event_type="run_start",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={"objectives": ["acc", "latency"], "maximize": [True, False]},
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:02+00:00",
            generation=0,
            evaluation_seq=1,
            pipeline_hash="p1",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:03+00:00",
            generation=0,
            evaluation_seq=1,
            evaluation_id="e1",
            pipeline_hash="p1",
            status="SUCCESS",
            metrics={"acc": 0.8, "latency": 10.0},
            source="base",
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:04+00:00",
            generation=0,
            evaluation_seq=2,
            pipeline_hash="p2",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:05+00:00",
            generation=0,
            evaluation_seq=2,
            evaluation_id="e2",
            pipeline_hash="p2",
            status="SUCCESS",
            metrics={"acc": 0.7, "latency": 8.0},
            source="base",
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:06+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="run_end",
            run_id="run-basic",
            timestamp="2026-01-01T00:00:07+00:00",
            payload={"termination_reason": "max_generations_reached"},
        ),
    ]

    telemetry_rows: list[dict[str, object]] = []
    generation_summary: dict[str, object] | None = None
    front_snapshot: dict[str, object] | None = None
    run_summary: dict[str, object] | None = None

    for runtime_seq, event in enumerate(events, start=1):
        if event.event_type == "evaluation_end":
            state.total_evaluated += 1
        if event.event_type == "generation_end":
            state.elapsed_s = 5.0
        emission = aggregator.ingest(runtime_seq=runtime_seq, event=event, state=state)
        telemetry_rows.extend(emission.event_rows)
        generation_summary = generation_summary or emission.generation_summary_row
        front_snapshot = front_snapshot or emission.front_snapshot_row
        run_summary = run_summary or emission.run_summary_row

    assert telemetry_rows
    assert all("telemetry_snapshot" != row["event_type"] for row in telemetry_rows)
    assert all(
        set(TELEMETRY_EVENT_REQUIRED_KEYS).issubset(row) for row in telemetry_rows
    )

    assert generation_summary is not None
    assert set(TELEMETRY_GENERATION_SUMMARY_REQUIRED_KEYS).issubset(generation_summary)
    assert generation_summary["evaluated_count"] == 2
    assert generation_summary["success_count"] == 2
    assert generation_summary["error_count"] == 0
    assert generation_summary["pareto_front_size"] == 2
    assert generation_summary["hypervolume"] is None
    assert (
        generation_summary["hypervolume_unavailable_reason"] == "telemetry_mode_basic"
    )
    objective_stats = generation_summary["objective_stats"]
    assert isinstance(objective_stats, dict)
    assert objective_stats["acc"]["generation"]["mean"] == 0.75
    assert generation_summary["latency_p50_ms"] == 1000.0
    assert generation_summary["latency_p95_ms"] == 1000.0
    assert generation_summary["latency_p99_ms"] == 1000.0
    assert generation_summary["unique_pipeline_ratio"] == 1.0
    assert generation_summary["duplicate_pipeline_ratio"] == 0.0
    assert generation_summary["source_counts"] == {"base": 2}
    assert generation_summary["time_to_target_s"] is None
    assert (
        generation_summary["time_to_target_unavailable_reason"]
        == "telemetry_mode_basic"
    )
    assert generation_summary["anytime_auc"] is None
    assert (
        generation_summary["anytime_auc_unavailable_reason"] == "telemetry_mode_basic"
    )

    assert front_snapshot is not None
    assert set(TELEMETRY_FRONT_SNAPSHOT_REQUIRED_KEYS).issubset(front_snapshot)
    assert front_snapshot["front_size"] == 2

    assert run_summary is not None
    assert set(TELEMETRY_RUN_SUMMARY_REQUIRED_KEYS).issubset(run_summary)
    assert run_summary["telemetry_mode"] == "basic"
    assert run_summary["telemetry_sinks"] == ["local"]
    assert run_summary["total_evaluated"] == 2
    assert run_summary["final_pareto_front_size"] == 2


def test_aggregator_model_updates_mirror_respects_flag() -> None:
    state = RunViewState(run_id="run-model", mode="plain")
    state.model_snapshots.append(
        ModelSnapshotRow(
            generation=0,
            captured_at="2026-01-01T00:00:00+00:00",
            categorical_count=2,
            boolean_count=1,
            numeric_count=0,
            top_deltas=[
                ModelDeltaRow(
                    pipeline_hash="TGT",
                    generation=0,
                    score=0.3,
                    target="TGT",
                    signed_delta=0.2,
                    updates=1,
                )
            ],
            updates_total=1,
            abs_delta_total=0.3,
            abs_delta_by_method={"boolean": 0.3},
        )
    )
    generation_end = RunEvent(
        event_type="generation_end",
        run_id="run-model",
        timestamp="2026-01-01T00:00:01+00:00",
        generation=0,
    )

    enabled = SearchTelemetryAggregator(
        run_id="run-model",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
        include_model_updates=True,
    )
    enabled_row = enabled.ingest(runtime_seq=1, event=generation_end, state=state)
    assert enabled_row.generation_summary_row is not None
    assert "model_updates" in enabled_row.generation_summary_row

    disabled = SearchTelemetryAggregator(
        run_id="run-model",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
        include_model_updates=False,
    )
    disabled_row = disabled.ingest(runtime_seq=1, event=generation_end, state=state)
    assert disabled_row.generation_summary_row is not None
    assert "model_updates" not in disabled_row.generation_summary_row


def test_aggregator_full_mode_emits_snapshot_and_hypervolume() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-full",
        config=TelemetryConfig(
            mode="full",
            sinks=("local",),
            snapshot_period_s=3600.0,
            hypervolume_reference=(0.0, 20.0),
        ),
    )
    state = RunViewState(run_id="run-full", mode="plain", elapsed_s=4.0)

    events = [
        RunEvent(
            event_type="run_start",
            run_id="run-full",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={
                "objectives": ["acc", "latency"],
                "maximize": [True, False],
                "objective_targets": {"acc": 0.75, "latency": 9.0},
            },
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-full",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-full",
            timestamp="2026-01-01T00:00:02+00:00",
            generation=0,
            evaluation_seq=1,
            pipeline_hash="p1",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-full",
            timestamp="2026-01-01T00:00:03+00:00",
            generation=0,
            evaluation_seq=1,
            evaluation_id="e1",
            pipeline_hash="p1",
            status="SUCCESS",
            metrics={"acc": 0.8, "latency": 10.0},
            source="base",
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-full",
            timestamp="2026-01-01T00:00:04+00:00",
            generation=0,
            evaluation_seq=2,
            pipeline_hash="p2",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-full",
            timestamp="2026-01-01T00:00:05+00:00",
            generation=0,
            evaluation_seq=2,
            evaluation_id="e2",
            pipeline_hash="p2",
            status="SUCCESS",
            metrics={"acc": 0.7, "latency": 8.0},
            source="base",
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-full",
            timestamp="2026-01-01T00:00:06+00:00",
            generation=0,
        ),
    ]

    telemetry_rows: list[dict[str, object]] = []
    generation_summary: dict[str, object] | None = None
    for runtime_seq, event in enumerate(events, start=1):
        if event.event_type == "evaluation_end":
            state.total_evaluated += 1
        emission = aggregator.ingest(runtime_seq=runtime_seq, event=event, state=state)
        telemetry_rows.extend(emission.event_rows)
        generation_summary = generation_summary or emission.generation_summary_row

    assert any(row["event_type"] == "telemetry_snapshot" for row in telemetry_rows)
    assert generation_summary is not None
    assert generation_summary["hypervolume"] is not None
    assert generation_summary["hypervolume"] > 0
    assert generation_summary["hypervolume_unavailable_reason"] is None
    assert generation_summary["time_to_target_s"] == 5.0
    assert generation_summary["time_to_target_unavailable_reason"] is None
    assert generation_summary["anytime_auc"] is not None
    assert generation_summary["anytime_auc"] > 0.0
    assert generation_summary["anytime_auc_unavailable_reason"] is None


def test_aggregator_full_mode_can_disable_periodic_snapshots() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-full-no-snapshots",
        config=TelemetryConfig(
            mode="full",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=(0.0, 20.0),
            emit_periodic_snapshots=False,
        ),
    )
    state = RunViewState(run_id="run-full-no-snapshots", mode="plain", elapsed_s=4.0)

    events = [
        RunEvent(
            event_type="run_start",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={
                "objectives": ["acc", "latency"],
                "maximize": [True, False],
                "objective_targets": {"acc": 0.75, "latency": 9.0},
            },
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:02+00:00",
            generation=0,
            evaluation_seq=1,
            pipeline_hash="p1",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:03+00:00",
            generation=0,
            evaluation_seq=1,
            evaluation_id="e1",
            pipeline_hash="p1",
            status="SUCCESS",
            metrics={"acc": 0.8, "latency": 10.0},
            source="base",
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:04+00:00",
            generation=0,
            evaluation_seq=2,
            pipeline_hash="p2",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:05+00:00",
            generation=0,
            evaluation_seq=2,
            evaluation_id="e2",
            pipeline_hash="p2",
            status="SUCCESS",
            metrics={"acc": 0.7, "latency": 8.0},
            source="base",
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-full-no-snapshots",
            timestamp="2026-01-01T00:00:06+00:00",
            generation=0,
        ),
    ]

    telemetry_rows: list[dict[str, object]] = []
    generation_summary: dict[str, object] | None = None
    for runtime_seq, event in enumerate(events, start=1):
        if event.event_type == "evaluation_end":
            state.total_evaluated += 1
        emission = aggregator.ingest(runtime_seq=runtime_seq, event=event, state=state)
        telemetry_rows.extend(emission.event_rows)
        generation_summary = generation_summary or emission.generation_summary_row

    assert all(row["event_type"] != "telemetry_snapshot" for row in telemetry_rows)
    assert generation_summary is not None
    assert generation_summary["hypervolume"] is not None
    assert generation_summary["hypervolume"] > 0
    assert generation_summary["hypervolume_unavailable_reason"] is None
    assert generation_summary["time_to_target_s"] == 5.0
    assert generation_summary["time_to_target_unavailable_reason"] is None
    assert generation_summary["anytime_auc"] is not None
    assert generation_summary["anytime_auc"] > 0.0
    assert generation_summary["anytime_auc_unavailable_reason"] is None


def test_aggregator_best_so_far_uses_objective_name_direction() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-direction",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=10.0,
            hypervolume_reference=None,
        ),
    )
    state = RunViewState(run_id="run-direction", mode="plain", elapsed_s=3.0)

    events = [
        RunEvent(
            event_type="run_start",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={"objectives": ["acc", "latency"], "maximize": [True, False]},
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:02+00:00",
            generation=0,
            evaluation_seq=1,
            pipeline_hash="p1",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:03+00:00",
            generation=0,
            evaluation_seq=1,
            evaluation_id="e1",
            pipeline_hash="p1",
            status="SUCCESS",
            metrics={"acc": 0.8, "latency": 10.0},
            source="base",
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:04+00:00",
            generation=0,
            evaluation_seq=2,
            pipeline_hash="p2",
            source="base",
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:05+00:00",
            generation=0,
            evaluation_seq=2,
            evaluation_id="e2",
            pipeline_hash="p2",
            status="SUCCESS",
            metrics={"latency": 8.0, "acc": 0.7},
            source="base",
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-direction",
            timestamp="2026-01-01T00:00:06+00:00",
            generation=0,
        ),
    ]

    generation_summary: dict[str, object] | None = None
    for runtime_seq, event in enumerate(events, start=1):
        if event.event_type == "evaluation_end":
            state.total_evaluated += 1
        emission = aggregator.ingest(runtime_seq=runtime_seq, event=event, state=state)
        generation_summary = generation_summary or emission.generation_summary_row

    assert generation_summary is not None
    best_so_far = generation_summary["best_so_far"]
    assert isinstance(best_so_far, dict)
    assert best_so_far["acc"] == 0.8
    assert best_so_far["latency"] == 8.0


def test_aggregator_finalize_is_idempotent_without_run_end() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-finalize",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
    )
    state = RunViewState(
        run_id="run-finalize",
        mode="plain",
        stop_requested=True,
    )

    aggregator.ingest(
        runtime_seq=1,
        event=RunEvent(
            event_type="run_start",
            run_id="run-finalize",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={"objectives": ["acc"], "maximize": [True]},
        ),
        state=state,
    )
    summary = aggregator.finalize_with_state(
        state=state,
        timestamp="2026-01-01T00:00:10+00:00",
    )
    second = aggregator.finalize_with_state(
        state=state,
        timestamp="2026-01-01T00:00:11+00:00",
    )

    assert summary is not None
    assert summary["termination_reason"] == "stopped"
    assert second is None


def test_aggregator_snapshot_deterministic_across_wallclock_variation() -> None:
    def _run(*, sleep_between_events: bool) -> int:
        aggregator = SearchTelemetryAggregator(
            run_id="run-snapshots",
            config=TelemetryConfig(
                mode="full",
                sinks=("local",),
                snapshot_period_s=1.0,
                hypervolume_reference=(0.0, 20.0),
            ),
        )
        state = RunViewState(run_id="run-snapshots", mode="plain", elapsed_s=4.0)
        events = [
            RunEvent(
                event_type="run_start",
                run_id="run-snapshots",
                timestamp="2026-01-01T00:00:00+00:00",
                payload={"objectives": ["acc", "latency"], "maximize": [True, False]},
            ),
            RunEvent(
                event_type="generation_start",
                run_id="run-snapshots",
                timestamp="2026-01-01T00:00:01+00:00",
                generation=0,
            ),
            RunEvent(
                event_type="evaluation_start",
                run_id="run-snapshots",
                timestamp="2026-01-01T00:00:02+00:00",
                generation=0,
                evaluation_seq=1,
            ),
            RunEvent(
                event_type="evaluation_end",
                run_id="run-snapshots",
                timestamp="2026-01-01T00:00:03+00:00",
                generation=0,
                evaluation_seq=1,
                evaluation_id="e1",
                pipeline_hash="p1",
                status="SUCCESS",
                metrics={"acc": 0.8, "latency": 10.0},
            ),
            RunEvent(
                event_type="generation_end",
                run_id="run-snapshots",
                timestamp="2026-01-01T00:00:04+00:00",
                generation=0,
            ),
        ]

        snapshots = 0
        for runtime_seq, event in enumerate(events, start=1):
            emission = aggregator.ingest(
                runtime_seq=runtime_seq,
                event=event,
                state=state,
            )
            snapshots += sum(
                1
                for row in emission.event_rows
                if row["event_type"] == "telemetry_snapshot"
            )
            if sleep_between_events:
                time.sleep(0.02)
        return snapshots

    fast = _run(sleep_between_events=False)
    slow = _run(sleep_between_events=True)
    assert fast == slow


def test_aggregator_objective_quantiles_require_at_least_two_samples() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-quantiles",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
    )
    state = RunViewState(run_id="run-quantiles", mode="plain")
    events = [
        RunEvent(
            event_type="run_start",
            run_id="run-quantiles",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={"objectives": ["acc"], "maximize": [True]},
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-quantiles",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="evaluation_start",
            run_id="run-quantiles",
            timestamp="2026-01-01T00:00:02+00:00",
            generation=0,
            evaluation_seq=1,
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-quantiles",
            timestamp="2026-01-01T00:00:03+00:00",
            generation=0,
            evaluation_seq=1,
            evaluation_id="e1",
            pipeline_hash="p1",
            status="SUCCESS",
            metrics={"acc": 0.8},
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-quantiles",
            timestamp="2026-01-01T00:00:04+00:00",
            generation=0,
        ),
    ]

    generation_summary: dict[str, object] | None = None
    for runtime_seq, event in enumerate(events, start=1):
        emission = aggregator.ingest(runtime_seq=runtime_seq, event=event, state=state)
        generation_summary = generation_summary or emission.generation_summary_row

    assert generation_summary is not None
    objective_stats = generation_summary["objective_stats"]
    assert isinstance(objective_stats, dict)
    acc_generation_stats = objective_stats["acc"]["generation"]
    assert acc_generation_stats["p25"] is None
    assert acc_generation_stats["p50"] is None
    assert acc_generation_stats["p75"] is None


def test_aggregator_emits_observable_source_and_delta_summaries() -> None:
    aggregator = SearchTelemetryAggregator(
        run_id="run-telemetry-rich",
        config=TelemetryConfig(
            mode="full",
            sinks=("local",),
            snapshot_period_s=30.0,
            hypervolume_reference=None,
        ),
    )
    state = RunViewState(run_id="run-telemetry-rich", mode="plain")

    events = [
        RunEvent(
            event_type="run_start",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={
                "objectives": ["f1_macro"],
                "maximize": [True],
                "observables": ["accuracy", "training_time_ms"],
                "observables_maximize": [True, False],
            },
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:02+00:00",
            generation=0,
            evaluation_seq=1,
            evaluation_id="g0-base-success",
            pipeline_hash="g0-base-success",
            status="SUCCESS",
            metrics={"f1_macro": 0.6},
            source="base",
            payload={"observations": {"accuracy": 0.70, "training_time_ms": 10.0}},
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:03+00:00",
            generation=0,
            evaluation_seq=2,
            evaluation_id="g0-effective-success",
            pipeline_hash="g0-effective-success",
            status="SUCCESS",
            metrics={"f1_macro": 0.8},
            source="effective",
            payload={"observations": {"accuracy": 0.82, "training_time_ms": 8.0}},
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:04+00:00",
            generation=0,
            evaluation_seq=3,
            evaluation_id="g0-base-error",
            pipeline_hash="g0-base-error",
            status="ERROR",
            source="base",
            payload={"observations": {"accuracy": 0.99}},
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:05+00:00",
            generation=0,
        ),
        RunEvent(
            event_type="generation_start",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:06+00:00",
            generation=1,
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:07+00:00",
            generation=1,
            evaluation_seq=4,
            evaluation_id="g1-base-success",
            pipeline_hash="g1-base-success",
            status="SUCCESS",
            metrics={"f1_macro": 0.75},
            source="base",
            payload={"observations": {"accuracy": 0.74, "training_time_ms": 11.0}},
        ),
        RunEvent(
            event_type="evaluation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:08+00:00",
            generation=1,
            evaluation_seq=5,
            evaluation_id="g1-effective-success",
            pipeline_hash="g1-effective-success",
            status="SUCCESS",
            metrics={"f1_macro": 0.85},
            source="effective",
            payload={"observations": {"accuracy": 0.83, "training_time_ms": 7.0}},
        ),
        RunEvent(
            event_type="generation_end",
            run_id="run-telemetry-rich",
            timestamp="2026-01-01T00:00:09+00:00",
            generation=1,
            payload={
                "generation_extensions": {
                    "hyperpriors": {
                        "backend": "llm",
                        "analysis_call_count": 1,
                    }
                }
            },
        ),
    ]

    generation_rows: list[dict[str, object]] = []
    for runtime_seq, event in enumerate(events, start=1):
        if event.event_type == "evaluation_end":
            state.total_evaluated += 1
        emission = aggregator.ingest(runtime_seq=runtime_seq, event=event, state=state)
        if emission.generation_summary_row is not None:
            generation_rows.append(emission.generation_summary_row)

    assert len(generation_rows) == 2
    first = generation_rows[0]
    second = generation_rows[1]

    assert "observable_stats" in first
    observable_stats = first["observable_stats"]
    assert isinstance(observable_stats, dict)
    assert observable_stats["accuracy"]["generation"]["mean"] == pytest.approx(0.76)
    assert observable_stats["training_time_ms"]["generation"]["mean"] == 9.0

    objective_by_source = first["objective_stats_by_source"]
    assert objective_by_source == {
        "base": {
            "f1_macro": {
                "count": 1,
                "mean": 0.6,
                "variance": 0.0,
                "std": 0.0,
                "p25": None,
                "p50": None,
                "p75": None,
                "min": 0.6,
                "max": 0.6,
            }
        },
        "effective": {
            "f1_macro": {
                "count": 1,
                "mean": 0.8,
                "variance": 0.0,
                "std": 0.0,
                "p25": None,
                "p50": None,
                "p75": None,
                "min": 0.8,
                "max": 0.8,
            }
        },
    }
    observable_by_source = first["observable_stats_by_source"]
    assert observable_by_source["base"]["accuracy"]["mean"] == 0.7
    assert observable_by_source["effective"]["training_time_ms"]["mean"] == 8.0

    first_objective_delta = first["objective_deltas"]["f1_macro"]
    assert first_objective_delta["generation_mean_vs_prev"] is None
    assert first_objective_delta["generation_std_vs_prev"] is None
    assert first_objective_delta["generation_p50_vs_prev"] is None
    assert first_objective_delta["generation_best_vs_prev"] is None
    assert first_objective_delta["best_so_far_vs_prev"] is None
    assert first_objective_delta["unavailable_reason"] == "no_previous_generation"

    first_source_comparison = first["source_comparison"]
    assert first_source_comparison["objectives"]["f1_macro"] == {
        "effective_minus_base_mean": pytest.approx(0.2),
        "effective_minus_base_std": 0.0,
        "effective_minus_base_p50": None,
        "unavailable_reason": None,
    }
    assert (
        first_source_comparison["observables"]["accuracy"][
            "effective_minus_base_mean"
        ]
        == pytest.approx(0.12)
    )
    assert first_source_comparison["success_rate_effective_minus_base"] == pytest.approx(
        0.5
    )
    assert first_source_comparison["error_rate_effective_minus_base"] == pytest.approx(
        -0.5
    )

    second_objective_delta = second["objective_deltas"]["f1_macro"]
    assert second_objective_delta["generation_mean_vs_prev"] == pytest.approx(0.1)
    assert second_objective_delta["generation_std_vs_prev"] == pytest.approx(-0.05)
    assert second_objective_delta["generation_p50_vs_prev"] == pytest.approx(0.1)
    assert second_objective_delta["generation_best_vs_prev"] == pytest.approx(0.05)
    assert second_objective_delta["best_so_far_vs_prev"] == pytest.approx(0.05)
    assert second_objective_delta["unavailable_reason"] is None

    second_observable_delta = second["observable_deltas"]["training_time_ms"]
    assert second_observable_delta["generation_mean_vs_prev"] == pytest.approx(0.0)
    assert second_observable_delta["generation_best_vs_prev"] == pytest.approx(-1.0)
    assert second_observable_delta["best_so_far_vs_prev"] == pytest.approx(-1.0)

    second_objective_by_source = second["objective_deltas_by_source"]
    assert (
        second_objective_by_source["base"]["f1_macro"]["generation_mean_vs_prev"]
        == pytest.approx(0.15)
    )
    assert (
        second_objective_by_source["effective"]["f1_macro"]["generation_mean_vs_prev"]
        == pytest.approx(0.05)
    )
    second_observable_by_source = second["observable_deltas_by_source"]
    assert (
        second_observable_by_source["effective"]["training_time_ms"][
            "generation_best_vs_prev"
        ]
        == pytest.approx(-1.0)
    )
    assert second["hyperpriors"] == {"backend": "llm", "analysis_call_count": 1}


def test_aggregator_model_updates_top_target_deltas_are_bounded() -> None:
    state = RunViewState(run_id="run-model-bounded", mode="plain")
    state.model_snapshots.append(
        ModelSnapshotRow(
            generation=0,
            captured_at="2026-01-01T00:00:00+00:00",
            categorical_count=6,
            boolean_count=0,
            numeric_count=0,
            top_deltas=[
                ModelDeltaRow(
                    pipeline_hash=f"pipe-{index}",
                    generation=0,
                    score=0.5 - (index * 0.01),
                    target=f"TGT-{index}",
                    signed_delta=0.1,
                    updates=1,
                )
                for index in range(7)
            ],
            updates_total=7,
            abs_delta_total=1.5,
            abs_delta_by_method={"categorical": 1.5},
        )
    )
    aggregator = SearchTelemetryAggregator(
        run_id="run-model-bounded",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
    )

    emission = aggregator.ingest(
        runtime_seq=1,
        event=RunEvent(
            event_type="generation_end",
            run_id="run-model-bounded",
            timestamp="2026-01-01T00:00:01+00:00",
            generation=0,
        ),
        state=state,
    )

    assert emission.generation_summary_row is not None
    model_updates = emission.generation_summary_row["model_updates"]
    assert isinstance(model_updates, dict)
    top_deltas = model_updates["top_target_deltas"]
    assert isinstance(top_deltas, list)
    assert len(top_deltas) == 5
