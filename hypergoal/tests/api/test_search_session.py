from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from hypergoal.api.runtime.search_runtime_config import (
    resolve_model_update_capture_level,
    resolve_model_update_export_to_telemetry,
    resolve_model_update_summary_level,
    resolve_model_update_top_contexts,
    resolve_search_observability_config,
    resolve_search_log_mode,
    resolve_search_tty_policy,
    resolve_telemetry_config,
)
from hypergoal.api.runtime.search_session import SearchSession
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.optimization.search.model_updates import (
    MODEL_UPDATES_SCHEMA_VERSION,
    ModelDriftSummary,
    ModelUpdateRecord,
)


def _pipeline_json() -> dict[str, object]:
    return {
        "algorithms": [
            {
                "name": "Identity",
                "module": "hypergoal.tests.api.test_search_session",
                "params": {},
            }
        ]
    }


def test_resolve_search_log_mode_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_SEARCH_LOG_MODE", raising=False)
    assert resolve_search_log_mode(None, default_mode="plain") == "plain"

    monkeypatch.setenv("HYPERGOAL_SEARCH_LOG_MODE", "jsonl")
    assert resolve_search_log_mode(None, default_mode="plain") == "jsonl"
    assert resolve_search_log_mode("interactive", default_mode="plain") == "interactive"


def test_resolve_search_tty_policy_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_SEARCH_TTY_POLICY", raising=False)
    assert resolve_search_tty_policy(None, default_policy="auto") == "auto"

    monkeypatch.setenv("HYPERGOAL_SEARCH_TTY_POLICY", "force")
    assert resolve_search_tty_policy(None, default_policy="auto") == "force"
    assert resolve_search_tty_policy("require", default_policy="auto") == "require"


def test_resolve_telemetry_config_defaults(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_TELEMETRY_MODE", raising=False)
    monkeypatch.delenv("HYPERGOAL_TELEMETRY_SINKS", raising=False)
    monkeypatch.delenv("HYPERGOAL_TELEMETRY_SNAPSHOT_PERIOD_S", raising=False)
    monkeypatch.delenv("HYPERGOAL_TELEMETRY_EMIT_PERIODIC_SNAPSHOTS", raising=False)
    monkeypatch.delenv("HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON", raising=False)

    config = resolve_telemetry_config(default_mode="basic")

    assert config.mode == "basic"
    assert config.sinks == ("local",)
    assert config.snapshot_period_s == 1.0
    assert config.emit_periodic_snapshots is True
    assert config.hypervolume_reference is None


def test_resolve_telemetry_config_env_precedence(monkeypatch) -> None:
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "full")
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_SINKS", "wandb")
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_SNAPSHOT_PERIOD_S", "2.5")
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_EMIT_PERIODIC_SNAPSHOTS", "false")
    monkeypatch.setenv(
        "HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON",
        "[0.1, 0.2]",
    )

    config = resolve_telemetry_config(default_mode="basic")

    assert config.mode == "full"
    assert config.sinks == ("local", "wandb")
    assert config.snapshot_period_s == 2.5
    assert config.emit_periodic_snapshots is False
    assert config.hypervolume_reference == (0.1, 0.2)


def test_resolve_telemetry_config_off_disables_sinks(monkeypatch) -> None:
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "off")
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_SINKS", "local,wandb")

    config = resolve_telemetry_config(default_mode="basic")

    assert config.mode == "off"
    assert config.sinks == ()


def test_resolve_telemetry_config_rejects_invalid_emit_periodic_snapshots(
    monkeypatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_EMIT_PERIODIC_SNAPSHOTS", "maybe")

    with pytest.raises(ValueError, match="EMIT_PERIODIC_SNAPSHOTS"):
        resolve_telemetry_config(default_mode="basic")


def test_resolve_model_update_capture_level_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", raising=False)
    assert (
        resolve_model_update_capture_level(default_capture_level="compact") == "compact"
    )

    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", "full")
    assert resolve_model_update_capture_level(default_capture_level="compact") == "full"


def test_resolve_model_update_capture_level_rejects_invalid(monkeypatch) -> None:
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", "invalid")
    with pytest.raises(ValueError, match="model_update_capture_level"):
        resolve_model_update_capture_level(default_capture_level="compact")


def test_resolve_model_update_summary_level_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_MODEL_UPDATE_SUMMARY_LEVEL", raising=False)
    assert resolve_model_update_summary_level(default_summary_level="basic") == "basic"

    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_SUMMARY_LEVEL", "detailed")
    assert (
        resolve_model_update_summary_level(default_summary_level="basic") == "detailed"
    )


def test_resolve_model_update_top_contexts_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS", raising=False)
    assert resolve_model_update_top_contexts(default_value=20) == 20

    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS", "12")
    assert resolve_model_update_top_contexts(default_value=20) == 12


def test_resolve_model_update_top_contexts_rejects_invalid(monkeypatch) -> None:
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        resolve_model_update_top_contexts(default_value=20)


def test_resolve_model_update_export_to_telemetry_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HYPERGOAL_MODEL_UPDATE_EXPORT_TO_TELEMETRY", raising=False)
    assert resolve_model_update_export_to_telemetry(default_value=True)

    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_EXPORT_TO_TELEMETRY", "0")
    assert not resolve_model_update_export_to_telemetry(default_value=True)


def test_resolve_search_observability_config_mapping_precedence(monkeypatch) -> None:
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "full")
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", "full")
    config = resolve_search_observability_config(
        observability={
            "telemetry": {"mode": "basic", "emit_periodic_snapshots": False},
            "model_updates": {
                "capture_level": "compact",
                "summary_level": "detailed",
                "top_contexts": 5,
                "export_to_telemetry": False,
            },
        }
    )
    assert config.telemetry.mode == "basic"
    assert config.telemetry.emit_periodic_snapshots is False
    assert config.model_updates.capture_level == "compact"
    assert config.model_updates.summary_level == "detailed"
    assert config.model_updates.top_contexts == 5
    assert not config.model_updates.export_to_telemetry


def test_search_session_interactive_falls_back_to_plain(tmp_path: Path) -> None:
    session = SearchSession.start(
        run_id="run-1",
        run_root=tmp_path / "run",
        artifacts_root=tmp_path / "run" / "artifacts",
        mode="interactive",
        level="INFO",
        max_generations=2,
    )
    try:
        assert session.effective_mode in {"interactive", "plain"}
    finally:
        session.close()


def test_search_session_close_closes_pipe_log_queue(tmp_path: Path) -> None:
    session = SearchSession.start(
        run_id="run-close-queue",
        run_root=tmp_path / "run",
        artifacts_root=tmp_path / "run" / "artifacts",
        mode="plain",
        level="INFO",
        max_generations=1,
    )

    queue = session.log_queue
    recv_conn = getattr(queue, "recv_conn")
    send_conn = getattr(queue, "send_conn")
    assert not recv_conn.closed
    assert not send_conn.closed

    session.close()

    assert recv_conn.closed
    assert send_conn.closed


def test_search_session_interactive_require_tty_raises(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.api.runtime.search_runtime_config.is_interactive_tty_available",
        lambda **kwargs: False,
    )

    with pytest.raises(RuntimeError, match="requires a TTY"):
        SearchSession.start(
            run_id="run-tty-require",
            run_root=tmp_path / "run",
            artifacts_root=tmp_path / "run" / "artifacts",
            mode="interactive",
            tty_policy="require",
            level="INFO",
            max_generations=2,
        )


def test_search_session_interactive_auto_non_tty_falls_back_to_plain(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.api.runtime.search_runtime_config.is_interactive_tty_available",
        lambda **kwargs: False,
    )

    session = SearchSession.start(
        run_id="run-auto-non-tty",
        run_root=tmp_path / "run",
        artifacts_root=tmp_path / "run" / "artifacts",
        mode="interactive",
        tty_policy="auto",
        level="INFO",
        max_generations=2,
    )
    try:
        assert session.effective_mode == "plain"
    finally:
        session.close()


def test_search_session_jsonl_and_artifacts(tmp_path: Path, capsys) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-jsonl",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="jsonl",
        level="INFO",
        max_generations=2,
    )
    session.set_population_size(2)

    state = SimpleNamespace(
        objectives=(
            MetricSpec(
                name="acc",
                module="hypergoal.tests.api.test_search_session",
                maximize=True,
                signature={},
            ),
        ),
        maximize=(True,),
    )

    success = PipelineEvidence(
        run_id="run-jsonl",
        evaluation_id="eval-1",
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
        run_id="run-jsonl",
        evaluation_id="eval-2",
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

    output = capsys.readouterr().out.strip().splitlines()
    assert output
    parsed = [json.loads(line) for line in output]
    assert all(event["schema_version"] == "v1" for event in parsed)
    assert sum(1 for event in parsed if event["event_type"] == "evaluation_start") == 2
    start_events = [
        event for event in parsed if event["event_type"] == "evaluation_start"
    ]
    assert [event["evaluation_seq"] for event in start_events] == [1, 2]
    end_events = [event for event in parsed if event["event_type"] == "evaluation_end"]
    assert [event["evaluation_seq"] for event in end_events] == [1, 2]
    success_end = next(event for event in end_events if event["evaluation_seq"] == 1)
    assert success_end["payload"]["objectives"]["acc"] == 0.8
    assert success_end["payload"]["observations"] == {}
    failure_end = next(event for event in end_events if event["evaluation_seq"] == 2)
    assert failure_end["payload"]["error_message"] == "boom"
    assert failure_end["payload"]["error_type"] is None
    assert sum(1 for event in parsed if event["event_type"] == "run_end") == 1
    run_end = next(event for event in parsed if event["event_type"] == "run_end")
    assert run_end["payload"]["termination_reason"] == "max_generations_reached"

    events_path = artifacts_root / "events.jsonl"
    errors_path = artifacts_root / "errors.jsonl"
    best_path = artifacts_root / "best_candidates.json"
    telemetry_events_path = artifacts_root / "telemetry_events.jsonl"
    telemetry_generation_summary_path = (
        artifacts_root / "telemetry_generation_summary.jsonl"
    )
    telemetry_front_snapshots_path = artifacts_root / "telemetry_front_snapshots.jsonl"
    telemetry_run_summary_path = artifacts_root / "telemetry_run_summary.json"

    assert events_path.exists()
    assert errors_path.exists()
    assert best_path.exists()
    assert telemetry_events_path.exists()
    assert telemetry_generation_summary_path.exists()
    assert telemetry_front_snapshots_path.exists()
    assert telemetry_run_summary_path.exists()

    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert events
    assert sum(1 for event in events if event["event_type"] == "run_end") == 1
    terminal = next(event for event in events if event["event_type"] == "run_end")
    assert terminal["payload"]["termination_reason"] == "max_generations_reached"

    errors = [
        json.loads(line)
        for line in errors_path.read_text(encoding="utf-8").splitlines()
    ]
    assert any(event["event_type"] == "error" for event in errors)

    best = json.loads(best_path.read_text(encoding="utf-8"))
    assert best["run_id"] == "run-jsonl"
    assert best["best_pipeline_hash"] == "hash-success"
    assert best["success_count"] == 1
    assert best["error_count"] == 1

    telemetry_events = [
        json.loads(line)
        for line in telemetry_events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert telemetry_events
    assert all(row["schema_version"] == "telemetry" for row in telemetry_events)
    assert any(row["event_type"] == "run_start" for row in telemetry_events)

    telemetry_run_summary = json.loads(
        telemetry_run_summary_path.read_text(encoding="utf-8")
    )
    assert telemetry_run_summary["schema_version"] == "telemetry"
    assert telemetry_run_summary["telemetry_mode"] == "basic"
    assert telemetry_run_summary["telemetry_sinks"] == ["local"]

    generation_summary_rows = [
        json.loads(line)
        for line in telemetry_generation_summary_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert generation_summary_rows
    summary = generation_summary_rows[0]
    assert summary["latency_p99_ms"] is not None
    assert "unique_pipeline_ratio" in summary
    assert "duplicate_pipeline_ratio" in summary
    assert summary["source_counts"] == {"base": 2}


def test_search_session_emits_pipeline_sampled_and_sample_seq_correlation(
    tmp_path: Path, capsys
) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-sampled",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="jsonl",
        level="INFO",
        max_generations=1,
    )

    state = SimpleNamespace(
        objectives=(
            MetricSpec(
                name="acc",
                module="hypergoal.tests.api.test_search_session",
                maximize=True,
                signature={},
            ),
        ),
        maximize=(True,),
    )
    evidence = PipelineEvidence(
        run_id="run-sampled",
        evaluation_id="eval-1",
        generation=0,
        evaluation_seq=1,
        pipeline_repr="Identity()",
        pipeline_json=_pipeline_json(),
        pipeline_hash="hash-1",
        source="base",
        sampler_trace={},
        status="SUCCESS",
        fitness=(0.9,),
    )

    observer = session.observer
    observer.on_run_start(state)
    observer.on_generation_start(state, 0)
    observer.on_pipeline_sampled(
        state,
        "Identity()",
        "base",
        "hash-1",
        _pipeline_json(),
        1,
    )
    observer.on_pipeline_sampled(
        state,
        "Identity()",
        "effective",
        "hash-2",
        _pipeline_json(),
        2,
    )
    observer.on_evaluation_start(
        state,
        0,
        "hash-1",
        "base",
        1,
        2,
        1,
        1,
    )
    observer.on_evaluation_end(evidence)
    observer.on_run_end(())
    session.close()

    parsed = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    sampled = [row for row in parsed if row["event_type"] == "pipeline_sampled"]
    assert len(sampled) == 2
    assert [row["sample_seq"] for row in sampled] == [1, 2]
    assert sampled[0]["source"] == "base"
    assert sampled[1]["source"] == "effective"
    assert sampled[0]["payload"]["pipeline_repr"] == "Identity()"
    assert sampled[0]["payload"]["pipeline_json"]["algorithms"][0]["name"] == "Identity"

    start = next(row for row in parsed if row["event_type"] == "evaluation_start")
    end = next(row for row in parsed if row["event_type"] == "evaluation_end")
    assert start["sample_seq"] == 1
    assert end["sample_seq"] == 1

    correlation_errors = [
        row
        for row in parsed
        if row["event_type"] == "error"
        and row.get("error_category") == "SAMPLING_CORRELATION_ERROR"
    ]
    assert not correlation_errors

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    sampled_rows = [row for row in events if row["event_type"] == "pipeline_sampled"]
    assert [row["sample_seq"] for row in sampled_rows] == [1, 2]


def test_search_session_emits_sampling_correlation_error_on_mismatch(
    tmp_path: Path, capsys
) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-mismatch",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="jsonl",
        level="INFO",
        max_generations=1,
    )

    state = SimpleNamespace(
        objectives=(
            MetricSpec(
                name="acc",
                module="hypergoal.tests.api.test_search_session",
                maximize=True,
                signature={},
            ),
        ),
        maximize=(True,),
    )
    evidence = PipelineEvidence(
        run_id="run-mismatch",
        evaluation_id="eval-1",
        generation=0,
        evaluation_seq=1,
        pipeline_repr="Identity()",
        pipeline_json=_pipeline_json(),
        pipeline_hash="hash-1",
        source="base",
        sampler_trace={},
        status="SUCCESS",
        fitness=(0.5,),
    )

    observer = session.observer
    observer.on_run_start(state)
    observer.on_generation_start(state, 0)
    observer.on_pipeline_sampled(
        state,
        "Identity()",
        "base",
        "hash-1",
        _pipeline_json(),
        1,
    )
    observer.on_evaluation_start(
        state,
        0,
        "hash-1",
        "base",
        1,
        1,
        1,
        2,
    )
    observer.on_evaluation_end(evidence)
    observer.on_run_end(())
    session.close()

    parsed = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    mismatch = [
        row
        for row in parsed
        if row["event_type"] == "error"
        and row.get("error_category") == "SAMPLING_CORRELATION_ERROR"
    ]
    assert mismatch
    assert "sample_seq" in mismatch[0].get("error_message", "")

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(
        row["event_type"] == "error"
        and row.get("error_category") == "SAMPLING_CORRELATION_ERROR"
        for row in events
    )


def test_search_session_correlation_maps_prune_with_lifecycle(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-prune",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        state = SimpleNamespace(
            objectives=(
                MetricSpec(
                    name="acc",
                    module="hypergoal.tests.api.test_search_session",
                    maximize=True,
                    signature={},
                ),
            ),
            maximize=(True,),
        )
        evidence = PipelineEvidence(
            run_id="run-prune",
            evaluation_id="eval-1",
            generation=0,
            evaluation_seq=1,
            pipeline_repr="Identity()",
            pipeline_json=_pipeline_json(),
            pipeline_hash="hash-1",
            source="base",
            sampler_trace={},
            status="SUCCESS",
            fitness=(0.9,),
        )

        observer = session.observer
        observer.on_run_start(state)
        observer.on_generation_start(state, 0)
        observer.on_pipeline_sampled(
            state,
            "Identity()",
            "base",
            "hash-1",
            _pipeline_json(),
            1,
        )
        assert getattr(observer, "pending_sampled_by_seq")[1] == ("hash-1", "base")

        observer.on_evaluation_start(state, 0, "hash-1", "base", 1, 1, 1, 1)
        assert 1 not in getattr(observer, "pending_sampled_by_seq")
        assert getattr(observer, "inflight_eval_to_sample")[1] == 1

        observer.on_evaluation_end(evidence)
        assert 1 not in getattr(observer, "inflight_eval_to_sample")

        # Unevaluated sampled rows are cleared at generation boundary.
        observer.on_pipeline_sampled(
            state,
            "Identity()",
            "effective",
            "hash-2",
            _pipeline_json(),
            2,
        )
        assert getattr(observer, "pending_sampled_by_seq")
        observer.on_generation_end(Generation(number=0, evidence=(evidence,)))
        assert getattr(observer, "pending_sampled_by_seq") == {}

        observer.on_run_end(())
        assert getattr(observer, "pending_sampled_by_seq") == {}
        assert getattr(observer, "inflight_eval_to_sample") == {}
    finally:
        session.close()


def test_search_session_evaluation_end_payload_extracts_crash_signal(
    tmp_path: Path, capsys
) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-crash",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="jsonl",
        level="INFO",
        max_generations=1,
    )

    state = SimpleNamespace(
        objectives=(
            MetricSpec(
                name="acc",
                module="hypergoal.tests.api.test_search_session",
                maximize=True,
                signature={},
            ),
        ),
        maximize=(True,),
    )
    crash = PipelineEvidence(
        run_id="run-crash",
        evaluation_id="eval-crash",
        generation=0,
        evaluation_seq=1,
        pipeline_repr="Identity()",
        pipeline_json=_pipeline_json(),
        pipeline_hash="hash-crash",
        source="base",
        sampler_trace={},
        status="CRASH",
        fitness=None,
        error_type="CRASH",
        error_message="Process crashed (exitcode=-9).",
        error_traceback="Traceback line 1\\nTraceback line 2",
    )

    observer = session.observer
    observer.on_run_start(state)
    observer.on_generation_start(state, 0)
    observer.on_evaluation_start(
        state,
        0,
        crash.pipeline_hash,
        crash.source,
        1,
        1,
        1,
    )
    observer.on_evaluation_end(crash)
    observer.on_run_end(())
    session.close()

    parsed = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    end_event = next(
        event for event in parsed if event["event_type"] == "evaluation_end"
    )
    assert end_event["status"] == "CRASH"
    assert end_event["payload"]["error_type"] == "CRASH"
    assert end_event["payload"]["crash_exit_code"] == -9
    assert end_event["payload"]["crash_signal"] == "SIGKILL"


def test_search_session_records_model_update_artifacts(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-model-updates",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
        model_update_capture_level="compact",
        model_update_top_contexts=20,
    )
    try:
        update = ModelUpdateRecord(
            schema_version=MODEL_UPDATES_SCHEMA_VERSION,
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="run-model-updates",
            generation=0,
            evaluation_id="eval-1",
            evaluation_seq=1,
            pipeline_hash="pipe-1",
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
        summary = ModelDriftSummary(
            schema_version=MODEL_UPDATES_SCHEMA_VERSION,
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="run-model-updates",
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
        session.record_model_updates(updates=[update], summary=summary)
    finally:
        session.close()

    updates_path = artifacts_root / "model_updates.jsonl"
    summaries_path = artifacts_root / "model_drift_summary.jsonl"
    assert updates_path.exists()
    assert summaries_path.exists()

    update_rows = [
        json.loads(line)
        for line in updates_path.read_text(encoding="utf-8").splitlines()
    ]
    summary_rows = [
        json.loads(line)
        for line in summaries_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(update_rows) == 1
    assert update_rows[0]["evaluation_id"] == "eval-1"
    assert len(summary_rows) == 1
    assert summary_rows[0]["parameter_counts"]["boolean"] == 1


def test_search_session_model_updates_off_disables_artifacts(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-model-updates-off",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
        model_update_capture_level="off",
    )
    try:
        observer = session.observer
        observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
        observer.on_run_end(())
    finally:
        session.close()

    assert not (artifacts_root / "model_updates.jsonl").exists()
    assert not (artifacts_root / "model_drift_summary.jsonl").exists()


def test_search_session_model_update_batch_enriches_option_catalog_from_surface(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    surface_dir = artifacts_root / "hyperpriors" / "gen_0000"
    surface_dir.mkdir(parents=True, exist_ok=True)
    (surface_dir / "action_surface_index.json").write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "kind": "categorical",
                        "target": "Algorithm_optimizer",
                        "option_catalog": [
                            {"option_idx": 0, "label": "adam"},
                            {"option_idx": 1, "label": "sgd"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    session = SearchSession.start(
        run_id="run-model-surface-catalog",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
        model_update_capture_level="full",
        model_update_summary_level="basic",
    )
    try:
        update = ModelUpdateRecord(
            schema_version=MODEL_UPDATES_SCHEMA_VERSION,
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="run-model-surface-catalog",
            generation=0,
            evaluation_id="eval-1",
            evaluation_seq=1,
            pipeline_hash="pipe-1",
            source="base",
            reward=1.0,
            method="categorical",
            target="Algorithm_optimizer",
            value=1,
            n_options=2,
            mode="full",
            before={
                "chosen_weight": 1.0,
                "chosen_probability": 0.5,
                "weights": [1.0, 1.0],
            },
            after={
                "chosen_weight": 2.0,
                "chosen_probability": 2.0 / 3.0,
                "weights": [1.0, 2.0],
            },
            delta={
                "chosen_weight": 1.0,
                "chosen_probability": 1.0 / 6.0,
                "weights": [0.0, 1.0],
                "abs_delta": 1.0,
                "signed_delta": 1.0,
            },
            option_label="sgd",
        )
        summary = ModelDriftSummary(
            schema_version=MODEL_UPDATES_SCHEMA_VERSION,
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="run-model-surface-catalog",
            generation=0,
            updates_total=1,
            updates_by_method={"categorical": 1},
            abs_delta_by_method={"categorical": 1.0},
            top_target_deltas=[
                {
                    "target": "Algorithm_optimizer",
                    "abs_delta": 1.0,
                    "signed_delta": 1.0,
                    "updates": 1,
                }
            ],
            source_counts={"base": 1},
            parameter_counts={"categorical": 1, "boolean": 0, "numeric": 0},
        )
        session.record_model_updates(updates=[update], summary=summary)
    finally:
        session.close()

    history = session.state.model_update_history
    assert history
    assert history[-1].target == "Algorithm_optimizer"
    assert history[-1].option_catalog == ("adam", "sgd")


def test_search_session_summary_off_keeps_updates_only(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-model-summary-off",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
        model_update_capture_level="compact",
        model_update_summary_level="off",
    )
    try:
        update = ModelUpdateRecord(
            schema_version=MODEL_UPDATES_SCHEMA_VERSION,
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="run-model-summary-off",
            generation=0,
            evaluation_id="eval-1",
            evaluation_seq=1,
            pipeline_hash="pipe-1",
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
        summary = ModelDriftSummary(
            schema_version=MODEL_UPDATES_SCHEMA_VERSION,
            timestamp="2026-01-01T00:00:00+00:00",
            run_id="run-model-summary-off",
            generation=0,
            updates_total=1,
            updates_by_method={"boolean": 1},
            abs_delta_by_method={"boolean": 0.3},
            top_target_deltas=[],
            source_counts={"base": 1},
            parameter_counts={"categorical": 0, "boolean": 1, "numeric": 0},
        )
        session.record_model_updates(updates=[update], summary=summary)
    finally:
        session.close()

    assert (artifacts_root / "model_updates.jsonl").exists()
    assert not (artifacts_root / "model_drift_summary.jsonl").exists()


def test_search_session_model_updates_telemetry_mirror_toggle(
    tmp_path: Path,
) -> None:
    def _run(export_to_telemetry: bool) -> dict[str, object]:
        run_root = tmp_path / ("run-on" if export_to_telemetry else "run-off")
        artifacts_root = run_root / "artifacts"
        session = SearchSession.start(
            run_id=f"run-mirror-{export_to_telemetry}",
            run_root=run_root,
            artifacts_root=artifacts_root,
            mode="plain",
            level="INFO",
            max_generations=1,
            model_update_capture_level="compact",
            model_update_summary_level="basic",
            model_update_export_to_telemetry=export_to_telemetry,
        )
        try:
            observer = session.observer
            observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
            update = ModelUpdateRecord(
                schema_version=MODEL_UPDATES_SCHEMA_VERSION,
                timestamp="2026-01-01T00:00:00+00:00",
                run_id=f"run-mirror-{export_to_telemetry}",
                generation=0,
                evaluation_id="eval-1",
                evaluation_seq=1,
                pipeline_hash="pipe-1",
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
            summary = ModelDriftSummary(
                schema_version=MODEL_UPDATES_SCHEMA_VERSION,
                timestamp="2026-01-01T00:00:00+00:00",
                run_id=f"run-mirror-{export_to_telemetry}",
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
            session.record_model_updates(updates=[update], summary=summary)
            observer.on_generation_end(Generation(number=0, evidence=()))
            observer.on_run_end(())
        finally:
            session.close()

        rows = [
            json.loads(line)
            for line in (artifacts_root / "telemetry_generation_summary.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert rows
        return rows[0]

    mirrored = _run(True)
    not_mirrored = _run(False)
    assert "model_updates" in mirrored
    assert mirrored["model_updates"]["updates_total"] == 1
    assert "model_updates" not in not_mirrored


def test_search_session_generation_extensions_flow_into_telemetry(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="run-generation-extension",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        observer = session.observer
        observer.on_run_start(SimpleNamespace(objectives=(), observables=(), maximize=()))
        session.record_generation_telemetry_extension(
            generation=0,
            name="hyperpriors",
            payload={
                "backend": "heuristic",
                "analysis_call_count": 1,
                "llm": {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "request_count": None,
                    "retry_count": None,
                    "parse_success": None,
                    "validation_success": None,
                    "provider_error_count": None,
                    "latency_ms": None,
                },
            },
        )
        observer.on_generation_end(Generation(number=0, evidence=()))
        observer.on_run_end(())
    finally:
        session.close()

    telemetry_events_path = artifacts_root / "telemetry_events.jsonl"
    telemetry_generation_summary_path = (
        artifacts_root / "telemetry_generation_summary.jsonl"
    )
    telemetry_events = [
        json.loads(line)
        for line in telemetry_events_path.read_text(encoding="utf-8").splitlines()
    ]
    generation_end = next(
        row for row in telemetry_events if row["event_type"] == "generation_end"
    )
    assert generation_end["payload"]["payload"]["generation_extensions"] == {
        "hyperpriors": {
            "backend": "heuristic",
            "analysis_call_count": 1,
            "llm": {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "request_count": None,
                "retry_count": None,
                "parse_success": None,
                "validation_success": None,
                "provider_error_count": None,
                "latency_ms": None,
            },
        }
    }

    generation_rows = [
        json.loads(line)
        for line in telemetry_generation_summary_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert generation_rows
    assert generation_rows[0]["hyperpriors"]["backend"] == "heuristic"
    assert generation_rows[0]["hyperpriors"]["analysis_call_count"] == 1


def test_search_session_telemetry_off_disables_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "off")

    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-no-telemetry",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        observer = session.observer
        observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
        observer.on_run_end(())
    finally:
        session.close()

    assert not (artifacts_root / "telemetry_events.jsonl").exists()
    assert not (artifacts_root / "telemetry_generation_summary.jsonl").exists()
    assert not (artifacts_root / "telemetry_front_snapshots.jsonl").exists()
    assert not (artifacts_root / "telemetry_run_summary.json").exists()


def test_search_session_wandb_sink_init_failure_isolated(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "basic")
    monkeypatch.setenv("HYPERGOAL_TELEMETRY_SINKS", "wandb")

    class _ExplodingWandbSink:
        def __init__(self, *, run_id: str) -> None:
            _ = run_id
            raise RuntimeError("wandb unavailable")

    monkeypatch.setattr(
        "hypergoal.observability.telemetry.dispatcher.WandbTelemetrySink",
        _ExplodingWandbSink,
    )

    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-wandb-fail",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        observer = session.observer
        observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
        observer.on_run_end(())
    finally:
        session.close()

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(
        event.get("event_type") == "error"
        and event.get("error_category") == "TELEMETRY_SINK_ERROR"
        for event in events
    )
    assert (artifacts_root / "telemetry_events.jsonl").exists()
    assert (artifacts_root / "telemetry_run_summary.json").exists()


def test_search_session_finalize_run_is_idempotent(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-finalize",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        session.finalize_run(
            results=(),
            generation=0,
            termination_reason="error",
            error_message="RuntimeError: boom",
        )
        session.finalize_run(
            results=(),
            generation=0,
            termination_reason="error",
            error_message="RuntimeError: boom",
        )
    finally:
        session.close()

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    terminal = [event for event in events if event["event_type"] == "run_end"]
    assert len(terminal) == 1
    assert terminal[0]["payload"]["termination_reason"] == "error"
    assert terminal[0]["payload"]["error_message"] == "RuntimeError: boom"


def test_search_session_finalize_run_does_not_duplicate_observer_terminal_event(
    tmp_path: Path,
) -> None:
    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-no-dup",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        observer = session.observer
        observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
        observer.on_run_end(())
        session.finalize_run(
            results=(),
            generation=0,
            termination_reason="max_generations_reached",
        )
    finally:
        session.close()

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    terminal = [event for event in events if event["event_type"] == "run_end"]
    assert len(terminal) == 1
    assert terminal[0]["payload"]["termination_reason"] == "max_generations_reached"


def test_search_session_renderer_failure_is_recorded_and_degrades(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class BoomRenderer:
        def on_event(self, event, state) -> None:  # noqa: ANN001
            _ = event, state
            raise RuntimeError("renderer boom")

        def on_state(self, state) -> None:  # noqa: ANN001
            _ = state

        def close(self, state) -> None:  # noqa: ANN001
            _ = state

    monkeypatch.setattr(
        "hypergoal.api.runtime.search_session._build_renderer",
        lambda mode: BoomRenderer(),
    )

    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-renderer",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="plain",
        level="INFO",
        max_generations=1,
    )
    try:
        session.observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
        session.finalize_run(
            results=(),
            generation=0,
            termination_reason="max_generations_reached",
        )
    finally:
        session.close()

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(
        event["event_type"] == "error"
        and event.get("error_category") == "RENDERER_ERROR"
        for event in events
    )
    assert sum(1 for event in events if event["event_type"] == "run_end") == 1


def test_search_session_interactive_keeps_plain_log_fallback(
    tmp_path: Path,
    monkeypatch,
    caplog,
) -> None:
    class QuietInteractive:
        def on_event(self, event, state) -> None:  # noqa: ANN001
            _ = event, state

        def on_state(self, state) -> None:  # noqa: ANN001
            _ = state

        def close(self, state) -> None:  # noqa: ANN001
            _ = state

    monkeypatch.setattr(
        "hypergoal.api.runtime.search_session._effective_mode",
        lambda mode, tty_policy: "interactive",
    )
    monkeypatch.setattr(
        "hypergoal.api.runtime.search_session._build_renderer",
        lambda mode: QuietInteractive(),
    )

    caplog.set_level(logging.INFO, logger="hypergoal.runtime.searchui")
    artifacts_root = tmp_path / "run" / "artifacts"
    session = SearchSession.start(
        run_id="run-fallback",
        run_root=tmp_path / "run",
        artifacts_root=artifacts_root,
        mode="interactive",
        level="INFO",
        max_generations=1,
    )
    try:
        observer = session.observer
        observer.on_run_start(SimpleNamespace(objectives=(), maximize=()))
    finally:
        session.close()

    assert any(
        record.name == "hypergoal.runtime.searchui"
        and "search_start" in record.getMessage()
        for record in caplog.records
    )
