from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergoal.observability.search_runtime.artifacts import SearchRuntimeArtifacts
from hypergoal.observability.telemetry.config import TelemetryConfig
from hypergoal.observability.telemetry.dispatcher import (
    TelemetryDispatcher,
    build_telemetry_dispatcher,
)
from hypergoal.observability.telemetry.sinks.base import TelemetrySink


class _FailingEventSink:
    @property
    def sink_id(self) -> str:
        return "failing"

    def emit_event(self, row: dict[str, object]) -> None:
        _ = row
        raise RuntimeError("boom")

    def emit_generation_summary(self, row: dict[str, object]) -> None:
        _ = row

    def emit_front_snapshot(self, row: dict[str, object]) -> None:
        _ = row

    def emit_run_summary(self, row: dict[str, object]) -> None:
        _ = row

    def close(self) -> None:
        return None


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    @property
    def sink_id(self) -> str:
        return "recording"

    def emit_event(self, row: dict[str, object]) -> None:
        self.events.append(dict(row))

    def emit_generation_summary(self, row: dict[str, object]) -> None:
        _ = row

    def emit_front_snapshot(self, row: dict[str, object]) -> None:
        _ = row

    def emit_run_summary(self, row: dict[str, object]) -> None:
        _ = row

    def close(self) -> None:
        return None


def _event_row() -> dict[str, object]:
    return {
        "schema_version": "telemetry",
        "event_type": "run_start",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": "run",
        "runtime_seq": 1,
        "payload": {},
    }


def _generation_summary_row() -> dict[str, object]:
    return {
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


def _front_snapshot_row() -> dict[str, object]:
    return {
        "schema_version": "telemetry",
        "timestamp": "2026-01-01T00:00:01+00:00",
        "run_id": "run",
        "generation": 0,
        "front_size": 1,
        "candidates": [],
    }


def _run_summary_row() -> dict[str, object]:
    return {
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


def test_dispatcher_isolates_sink_failures() -> None:
    recording = _RecordingSink()
    sinks: tuple[TelemetrySink, ...] = (_FailingEventSink(), recording)
    dispatcher = TelemetryDispatcher(_sinks=sinks)

    errors = dispatcher.emit_event(_event_row())

    assert len(errors) == 1
    assert errors[0].sink_id == "failing"
    assert recording.events


def test_dispatcher_validates_schema_before_emission() -> None:
    recording = _RecordingSink()
    dispatcher = TelemetryDispatcher(_sinks=(recording,))

    with pytest.raises(ValueError, match="missing required key"):
        dispatcher.emit_event({"schema_version": "telemetry"})


def test_build_dispatcher_wandb_init_failure_keeps_local_sink(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=False,
        telemetry_enabled=True,
    )
    try:

        class _ExplodingWandbSink:
            def __init__(self, *, run_id: str) -> None:
                _ = run_id
                raise RuntimeError("wandb unavailable")

        monkeypatch.setattr(
            "hypergoal.observability.telemetry.dispatcher.WandbTelemetrySink",
            _ExplodingWandbSink,
        )

        dispatcher, init_errors = build_telemetry_dispatcher(
            run_id="run",
            config=TelemetryConfig(
                mode="basic",
                sinks=("local", "wandb"),
                snapshot_period_s=1.0,
                hypervolume_reference=None,
            ),
            artifacts=artifacts,
        )
        assert len(init_errors) == 1
        assert init_errors[0].sink_id == "wandb"

        assert dispatcher.emit_event(_event_row()) == []
        assert dispatcher.emit_generation_summary(_generation_summary_row()) == []
        assert dispatcher.emit_front_snapshot(_front_snapshot_row()) == []
        assert dispatcher.emit_run_summary(_run_summary_row()) == []
        assert dispatcher.close() == []
    finally:
        artifacts.close()

    telemetry_events_path = tmp_path / "artifacts" / "telemetry_events.jsonl"
    run_summary_path = tmp_path / "artifacts" / "telemetry_run_summary.json"
    assert telemetry_events_path.exists()
    assert run_summary_path.exists()

    rows = [
        json.loads(line)
        for line in telemetry_events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
