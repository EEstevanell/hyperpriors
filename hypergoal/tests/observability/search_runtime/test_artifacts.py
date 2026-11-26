from __future__ import annotations

import json
from pathlib import Path

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.search_runtime.artifacts import SearchRuntimeArtifacts
from hypergoal.observability.search_runtime.messages import CommandExecutionMessage
from hypergoal.observability.search_runtime.state_models import (
    ModelDeltaRow,
    ModelSnapshotRow,
)
from hypergoal.optimization.search.model_updates import (
    MODEL_UPDATES_SCHEMA_VERSION,
    ModelDriftSummary,
    ModelUpdateRecord,
)


def test_search_runtime_artifacts_write_all_outputs(tmp_path: Path) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-artifacts",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
        model_updates_enabled=True,
    )
    try:
        artifacts.write_event({"event_type": "run_start", "run_id": "run-artifacts"})
        artifacts.write_error(
            {
                "event_type": "error",
                "run_id": "run-artifacts",
                "error_category": "ERROR",
            }
        )
        artifacts.write_command(
            CommandExecutionMessage(
                raw_command="help",
                command_id="cmd-1",
                phase="result",
                timestamp="2026-01-01T00:00:00+00:00",
                status="ok",
                action="help",
                message="help",
                metadata={},
            )
        )
        artifacts.write_model_snapshot(
            ModelSnapshotRow(
                generation=0,
                captured_at="2026-01-01T00:00:00+00:00",
                categorical_count=0,
                boolean_count=0,
                numeric_count=0,
                top_deltas=[
                    ModelDeltaRow(
                        pipeline_hash="abc",
                        generation=0,
                        score=0.9,
                    )
                ],
            )
        )
        artifacts.write_runtime_metric(
            timestamp="2026-01-01T00:00:00+00:00",
            metric_type="command_ack_latency",
            value=12.0,
            unit="ms",
            metadata={"run_id": "run-artifacts"},
        )
        artifacts.write_model_update(
            ModelUpdateRecord(
                schema_version=MODEL_UPDATES_SCHEMA_VERSION,
                timestamp="2026-01-01T00:00:00+00:00",
                run_id="run-artifacts",
                generation=0,
                evaluation_id="eval-1",
                evaluation_seq=1,
                pipeline_hash="abc",
                source="base",
                reward=1.0,
                method="boolean",
                target="TGT",
                value=True,
                n_options=None,
                mode="compact",
                before={"p_true": 0.5},
                after={"p_true": 0.8},
                delta={"p_true": 0.3, "signed_delta": 0.3, "abs_delta": 0.3},
            )
        )
        artifacts.write_model_drift_summary(
            ModelDriftSummary(
                schema_version=MODEL_UPDATES_SCHEMA_VERSION,
                timestamp="2026-01-01T00:00:00+00:00",
                run_id="run-artifacts",
                generation=0,
                updates_total=1,
                updates_by_method={"boolean": 1},
                abs_delta_by_method={"boolean": 0.3},
                top_target_deltas=[
                    {
                        "target": "TGT",
                        "abs_delta": 0.3,
                        "signed_delta": 0.3,
                        "updates": 1,
                    }
                ],
                source_counts={"base": 1},
                parameter_counts={"categorical": 0, "boolean": 1, "numeric": 0},
            )
        )
        artifacts.write_best_candidates(
            state=RunViewState(run_id="run-artifacts", mode="interactive"),
            mode="interactive",
        )
    finally:
        artifacts.close()

    root = tmp_path / "artifacts"
    assert (root / "events.jsonl").exists()
    assert (root / "errors.jsonl").exists()
    assert (root / "interactive_commands.jsonl").exists()
    assert (root / "model_snapshots.jsonl").exists()
    assert (root / "interactive_runtime_metrics.jsonl").exists()
    assert (root / "model_updates.jsonl").exists()
    assert (root / "model_drift_summary.jsonl").exists()
    assert (root / "best_candidates.json").exists()

    row = json.loads((root / "best_candidates.json").read_text(encoding="utf-8"))
    assert row["run_id"] == "run-artifacts"

    command_rows = [
        json.loads(line)
        for line in (root / "interactive_commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert command_rows
    assert command_rows[0]["command_id"] == "cmd-1"
    assert command_rows[0]["phase"] == "result"

    metric_rows = [
        json.loads(line)
        for line in (root / "interactive_runtime_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert metric_rows
    metric = metric_rows[0]
    assert metric["metric_type"] == "command_ack_latency"
    assert metric["unit"] == "ms"
    assert metric["value"] >= 0.0
    assert "timestamp" in metric
    assert "metadata" in metric

    update_rows = [
        json.loads(line)
        for line in (root / "model_updates.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert update_rows
    assert update_rows[0]["schema_version"] == MODEL_UPDATES_SCHEMA_VERSION

    drift_rows = [
        json.loads(line)
        for line in (root / "model_drift_summary.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert drift_rows
    assert drift_rows[0]["updates_total"] == 1


def test_search_runtime_artifacts_write_telemetry_outputs(tmp_path: Path) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-telemetry",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=False,
        telemetry_enabled=True,
    )
    try:
        artifacts.write_telemetry_event(
            {
                "schema_version": "telemetry",
                "event_type": "run_start",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "run_id": "run-telemetry",
                "runtime_seq": 1,
                "payload": {},
            }
        )
        artifacts.write_telemetry_generation_summary(
            {
                "schema_version": "telemetry",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "run_id": "run-telemetry",
                "generation": 0,
                "evaluated_count": 1,
                "success_count": 1,
                "error_count": 0,
                "pareto_front_size": 1,
                "objective_stats": {},
                "best_so_far": {},
                "hypervolume": None,
                "hypervolume_unavailable_reason": "telemetry_mode_basic",
            }
        )
        artifacts.write_telemetry_front_snapshot(
            {
                "schema_version": "telemetry",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "run_id": "run-telemetry",
                "generation": 0,
                "front_size": 1,
                "candidates": [],
            }
        )
        artifacts.write_telemetry_run_summary(
            {
                "schema_version": "telemetry",
                "run_id": "run-telemetry",
                "started_at": "2026-01-01T00:00:00+00:00",
                "ended_at": "2026-01-01T00:00:01+00:00",
                "termination_reason": "max_generations_reached",
                "total_generations": 1,
                "total_evaluated": 1,
                "final_pareto_front_size": 1,
                "best_so_far": {},
                "telemetry_mode": "basic",
                "telemetry_sinks": ["local"],
            }
        )
    finally:
        artifacts.close()

    root = tmp_path / "artifacts"
    assert (root / "telemetry_events.jsonl").exists()
    assert (root / "telemetry_generation_summary.jsonl").exists()
    assert (root / "telemetry_front_snapshots.jsonl").exists()
    assert (root / "telemetry_run_summary.json").exists()

    events_rows = [
        json.loads(line)
        for line in (root / "telemetry_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert events_rows
    assert events_rows[0]["schema_version"] == "telemetry"
