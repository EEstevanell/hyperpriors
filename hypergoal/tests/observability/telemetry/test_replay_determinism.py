from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from hypergoal.api.runtime.search_session import SearchSession
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.telemetry.aggregator import SearchTelemetryAggregator
from hypergoal.observability.telemetry.config import TelemetryConfig
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence


def _pipeline_json() -> dict[str, object]:
    return {
        "algorithms": [
            {
                "name": "Identity",
                "module": "hypergoal.tests.observability.telemetry.test_replay_determinism",
                "params": {},
            }
        ]
    }


def _event_from_payload(payload: dict[str, object]) -> RunEvent:
    metrics_raw = payload.get("metrics")
    metrics = None
    if isinstance(metrics_raw, dict):
        parsed_metrics: dict[str, float] = {}
        for key, value in metrics_raw.items():
            if isinstance(value, (int, float)):
                parsed_metrics[str(key)] = float(value)
        metrics = parsed_metrics

    nested_payload = payload.get("payload")
    event_payload = nested_payload if isinstance(nested_payload, dict) else None

    return RunEvent(
        event_type=str(payload["event_type"]),
        run_id=str(payload["run_id"]),
        timestamp=str(payload["timestamp"]),
        schema_version=str(payload.get("schema_version", "v1")),
        generation=(
            int(payload["generation"])
            if isinstance(payload.get("generation"), int)
            else None
        ),
        evaluation_id=(
            str(payload["evaluation_id"])
            if isinstance(payload.get("evaluation_id"), str)
            else None
        ),
        evaluation_seq=(
            int(payload["evaluation_seq"])
            if isinstance(payload.get("evaluation_seq"), int)
            else None
        ),
        pipeline_hash=(
            str(payload["pipeline_hash"])
            if isinstance(payload.get("pipeline_hash"), str)
            else None
        ),
        status=(
            str(payload["status"]) if isinstance(payload.get("status"), str) else None
        ),
        source=(
            str(payload["source"]) if isinstance(payload.get("source"), str) else None
        ),
        metrics=metrics,
        error_category=(
            str(payload["error_category"])
            if isinstance(payload.get("error_category"), str)
            else None
        ),
        error_message=(
            str(payload["error_message"])
            if isinstance(payload.get("error_message"), str)
            else None
        ),
        payload=event_payload,
    )


def test_replay_of_telemetry_events_reproduces_summaries(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-replay",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=2,
    )
    session.set_population_size(2)

    state = SimpleNamespace(
        objectives=(
            MetricSpec(
                name="acc",
                module="hypergoal.tests.observability.telemetry.test_replay_determinism",
                maximize=True,
                signature={},
            ),
        ),
        maximize=(True,),
    )

    success = PipelineEvidence(
        run_id="run-replay",
        evaluation_id="eval-success",
        generation=0,
        evaluation_seq=1,
        pipeline_repr="Identity()",
        pipeline_json=_pipeline_json(),
        pipeline_hash="hash-success",
        source="base",
        sampler_trace={},
        status="SUCCESS",
        fitness=(0.8,),
    )
    failure = PipelineEvidence(
        run_id="run-replay",
        evaluation_id="eval-failure",
        generation=0,
        evaluation_seq=2,
        pipeline_repr="Identity()",
        pipeline_json=_pipeline_json(),
        pipeline_hash="hash-failure",
        source="base",
        sampler_trace={},
        status="ERROR",
        fitness=None,
        error_message="boom",
    )

    observer = session.observer
    observer.on_run_start(state)
    observer.on_generation_start(state, 0)
    observer.on_evaluation_start(
        state,
        0,
        success.pipeline_hash,
        success.source,
        1,
        2,
        1,
    )
    observer.on_evaluation_end(success)
    observer.on_evaluation_start(
        state,
        0,
        failure.pipeline_hash,
        failure.source,
        2,
        2,
        2,
    )
    observer.on_evaluation_end(failure)
    observer.on_generation_end(Generation(number=0, evidence=(success, failure)))
    observer.on_run_end(())
    session.finalize_run(
        results=(success,),
        generation=0,
        termination_reason="max_generations_reached",
    )
    session.close()

    telemetry_events_path = artifacts_root / "telemetry_events.jsonl"
    generation_summary_path = artifacts_root / "telemetry_generation_summary.jsonl"
    run_summary_path = artifacts_root / "telemetry_run_summary.json"

    persisted_events = [
        json.loads(line)
        for line in telemetry_events_path.read_text(encoding="utf-8").splitlines()
    ]
    persisted_generation_summaries = [
        json.loads(line)
        for line in generation_summary_path.read_text(encoding="utf-8").splitlines()
    ]
    persisted_run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))

    aggregator = SearchTelemetryAggregator(
        run_id="run-replay",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
    )
    replay_state = RunViewState(run_id="run-replay", mode="plain")
    replayed_generation_summaries: list[dict[str, object]] = []
    replayed_run_summary: dict[str, object] | None = None

    for row in persisted_events:
        payload = row["payload"]
        assert isinstance(payload, dict)
        event = _event_from_payload(payload)
        emission = aggregator.ingest(
            runtime_seq=int(row["runtime_seq"]),
            event=event,
            state=replay_state,
        )
        if emission.generation_summary_row is not None:
            replayed_generation_summaries.append(emission.generation_summary_row)
        if emission.run_summary_row is not None:
            replayed_run_summary = emission.run_summary_row

    assert replayed_generation_summaries == persisted_generation_summaries
    assert replayed_run_summary == persisted_run_summary
