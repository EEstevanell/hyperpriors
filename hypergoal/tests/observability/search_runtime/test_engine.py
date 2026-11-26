from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import pytest

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import NullRenderer, RunViewState
from hypergoal.observability.search_runtime.artifacts import SearchRuntimeArtifacts
from hypergoal.observability.search_runtime.engine import SearchRuntimeEngine
from hypergoal.observability.search_runtime.messages import SystemMessage
from hypergoal.observability.telemetry.aggregator import SearchTelemetryAggregator
from hypergoal.observability.telemetry.config import TelemetryConfig


def test_search_runtime_engine_processes_event_and_shuts_down(tmp_path: Path) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-engine",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=False,
    )
    engine = SearchRuntimeEngine.create(
        run_id="run-engine",
        mode="plain",
        max_generations=2,
        renderer=NullRenderer(),
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_event(
            RunEvent(
                event_type="run_start",
                run_id="run-engine",
                timestamp="2026-01-01T00:00:00+00:00",
                payload={"objectives": ["acc"], "maximize": [True]},
            )
        )
        state = engine.shutdown()
    finally:
        artifacts.close()

    assert state.runtime_seq >= 1
    events = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(row.get("event_type") == "run_start" for row in events)


def test_search_runtime_engine_publish_pipeline_sampled_includes_sample_seq(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-sampled-payload",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    engine = SearchRuntimeEngine.create(
        run_id="run-sampled-payload",
        mode="interactive",
        max_generations=1,
        renderer=NullRenderer(),
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_pipeline_sampled(
            pipeline_repr="Identity()",
            source="effective",
            pipeline_hash="hash-1",
            pipeline_json={"algorithms": [{"name": "Identity"}]},
            sample_seq=3,
        )

        deadline = time.time() + 1.0
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.sampled_repr_by_seq.get(3) == "Identity()":
                break
            time.sleep(0.02)

        snapshot = engine.snapshot_state()
        assert snapshot.sampled_repr_by_seq[3] == "Identity()"
        assert snapshot.sampled_source_by_seq[3] == "effective"
        assert snapshot.sampled_pipeline_json_by_seq[3]["algorithms"][0]["name"] == (
            "Identity"
        )
        engine.shutdown()
    finally:
        artifacts.close()


@dataclass
class _CountingRenderer:
    event_calls: int = 0
    state_calls: int = 0
    close_calls: int = 0

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        _ = event, state
        self.event_calls += 1

    def on_state(self, state: RunViewState) -> None:
        _ = state
        self.state_calls += 1

    def close(self, state: RunViewState) -> None:
        _ = state
        self.close_calls += 1


def test_search_runtime_engine_does_not_call_fallback_when_not_degraded(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-fallback-idle",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=False,
    )
    primary = _CountingRenderer()
    fallback = _CountingRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-fallback-idle",
        mode="interactive",
        max_generations=1,
        renderer=primary,
        fallback_renderer=fallback,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_event(
            RunEvent(
                event_type="run_start",
                run_id="run-fallback-idle",
                timestamp="2026-01-01T00:00:00+00:00",
                payload={"objectives": ["acc"], "maximize": [True]},
            )
        )
        engine.shutdown()
    finally:
        artifacts.close()

    assert primary.event_calls >= 1
    assert fallback.event_calls == 0


@dataclass
class _InteractiveBridgeRenderer:
    command_publisher: object | None = None
    state_calls: int = 0

    def attach_command_publisher(self, publisher) -> None:  # noqa: ANN001
        self.command_publisher = publisher

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        _ = event, state

    def on_state(self, state: RunViewState) -> None:
        _ = state
        self.state_calls += 1

    def close(self, state: RunViewState) -> None:
        _ = state


def _write_model_probabilities_payload(
    *,
    path: Path,
    artifact_type: str,
    generation: int,
    categorical: dict[str, list[float]],
    boolean: dict[str, float] | None = None,
    numeric: dict[str, tuple[float, float]] | None = None,
    numeric_clamp: dict[str, tuple[float, float]] | None = None,
) -> None:
    boolean_data = boolean or {}
    numeric_data = numeric or {}
    clamp_data = numeric_clamp or {}
    payload = {
        "artifact_type": artifact_type,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": "run-current-plane",
        "generation": int(generation),
        "distribution_counts": {
            "pipe_node": 0,
            "pipe_transition": 0,
            "categorical": len(categorical),
            "boolean": len(boolean_data),
            "numeric": len(numeric_data),
            "numeric_clamp": len(clamp_data),
        },
        "pipe_node_weight": {},
        "pipe_transition_delta": {},
        "categorical": {
            target: {"weights": [float(value) for value in weights]}
            for target, weights in sorted(categorical.items())
        },
        "boolean": {
            target: {"p_true": float(value)}
            for target, value in sorted(boolean_data.items())
        },
        "numeric": {
            target: {"mean": float(value[0]), "dev": float(value[1])}
            for target, value in sorted(numeric_data.items())
        },
        "numeric_clamp": {
            target: {"min": float(value[0]), "max": float(value[1])}
            for target, value in sorted(clamp_data.items())
        },
        "deltas": {
            "updates": [],
            "totals_by_target": [],
            "totals_by_method": {},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_search_runtime_engine_interactive_uses_renderer_command_bridge(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-interactive-bridge",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-interactive-bridge",
        mode="interactive",
        max_generations=1,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        publisher = renderer.command_publisher
        assert callable(publisher)
        publisher("pipelines off")

        deadline = time.time() + 1.5
        while time.time() < deadline:
            if engine.snapshot_state().show_pipelines is False:
                break
            time.sleep(0.02)

        assert engine.snapshot_state().show_pipelines is False
        state = engine.shutdown()
    finally:
        artifacts.close()

    assert state.mode == "interactive"
    commands = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "interactive_commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(row.get("phase") == "accepted" for row in commands)
    assert any(row.get("phase") == "result" for row in commands)
    runtime_metrics = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "interactive_runtime_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert runtime_metrics
    assert all(float(row["value"]) >= 0.0 for row in runtime_metrics)


def test_search_runtime_engine_command_ack_does_not_trigger_state_render(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-command-ack-render",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-command-ack-render",
        mode="interactive",
        max_generations=1,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        assert engine.snapshot_state().runtime_seq == 0
        assert renderer.state_calls == 0

        publisher = renderer.command_publisher
        assert callable(publisher)
        publisher("help")

        deadline = time.time() + 1.5
        while time.time() < deadline:
            if engine.snapshot_state().runtime_seq >= 1:
                break
            time.sleep(0.02)

        assert engine.snapshot_state().runtime_seq == 1
        assert renderer.state_calls == 1
        engine.shutdown()
    finally:
        artifacts.close()


def test_search_runtime_engine_writes_model_snapshot_from_update_batch(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-model-batch",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    engine = SearchRuntimeEngine.create(
        run_id="run-model-batch",
        mode="interactive",
        max_generations=1,
        renderer=NullRenderer(),
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_system(
            SystemMessage(
                kind="model_update_batch",
                payload={
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "generation": 0,
                    "updates_total": 1,
                    "parameter_counts": {
                        "categorical": 1,
                        "boolean": 0,
                        "numeric": 0,
                    },
                    "abs_delta_by_method": {"categorical": 0.2},
                    "top_target_deltas": [
                        {
                            "target": "TGT",
                            "abs_delta": 0.2,
                            "signed_delta": 0.2,
                            "updates": 1,
                        }
                    ],
                },
            )
        )
        deadline = time.time() + 1.0
        while time.time() < deadline:
            rows = (tmp_path / "artifacts" / "model_snapshots.jsonl").read_text(
                encoding="utf-8"
            )
            if rows.strip():
                break
            time.sleep(0.02)
        engine.shutdown()
    finally:
        artifacts.close()

    snapshot_rows = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "model_snapshots.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert snapshot_rows
    assert snapshot_rows[0]["categorical_count"] == 1


def test_search_runtime_engine_logs_when_interactive_bridge_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-interactive-no-bridge",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    renderer = _CountingRenderer()
    caplog.set_level("WARNING", logger="hypergoal.runtime.searchui")
    engine = SearchRuntimeEngine.create(
        run_id="run-interactive-no-bridge",
        mode="interactive",
        max_generations=1,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.shutdown()
    finally:
        artifacts.close()

    assert any(
        record.name == "hypergoal.runtime.searchui"
        and "interactive_command_bridge_unavailable" in record.getMessage()
        for record in caplog.records
    )


def test_search_runtime_engine_model_explorer_jump_sets_inspect_focus(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-model-explorer-jump",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-model-explorer-jump",
        mode="interactive",
        max_generations=2,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_event(
            RunEvent(
                event_type="evaluation_start",
                run_id="run-model-explorer-jump",
                timestamp="2026-01-01T00:00:00+00:00",
                generation=0,
                evaluation_seq=1,
                pipeline_hash="hash-1",
                source="base",
            )
        )
        engine.publish_system(
            SystemMessage(
                kind="model_update_batch",
                payload={
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "generation": 0,
                    "updates_total": 1,
                    "parameter_counts": {
                        "categorical": 0,
                        "boolean": 1,
                        "numeric": 0,
                    },
                    "abs_delta_by_method": {"boolean": 0.2},
                    "top_target_deltas": [
                        {
                            "target": "TGT",
                            "abs_delta": 0.2,
                            "signed_delta": 0.2,
                            "updates": 1,
                        }
                    ],
                    "updates": [
                        {
                            "generation": 0,
                            "evaluation_id": "eval-1",
                            "evaluation_seq": 1,
                            "pipeline_hash": "hash-1",
                            "source": "base",
                            "reward": 1.0,
                            "method": "boolean",
                            "target": "TGT",
                            "before": {"p_true": 0.5},
                            "after": {"p_true": 0.7},
                            "delta": {"abs_delta": 0.2, "signed_delta": 0.2},
                        }
                    ],
                },
            )
        )

        publisher = renderer.command_publisher
        assert callable(publisher)
        publisher("explorer targets generation=current")
        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.model_explorer_mode == "contexts":
                break
            time.sleep(0.02)
        assert engine.snapshot_state().model_explorer_mode == "contexts"

        publisher("explorer open 1")
        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.model_explorer_mode == "trace":
                break
            time.sleep(0.02)

        assert engine.snapshot_state().model_explorer_mode == "trace"

        publisher("explorer open 1")
        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.inspect_focus_seq == 1:
                break
            time.sleep(0.02)
        assert engine.snapshot_state().inspect_focus_seq == 1
        engine.shutdown()
    finally:
        artifacts.close()


def test_search_runtime_engine_explorer_graph_exports_artifacts(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-model-graph",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-model-graph",
        mode="interactive",
        max_generations=2,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_system(
            SystemMessage(
                kind="pipeline_sampled",
                payload={
                    "pipeline_hash": "hash-1",
                    "pipeline_repr": "Identity() -> PCA()",
                    "pipeline_json": {
                        "algorithms": [
                            {"name": "Identity", "module": "m1"},
                            {"name": "PCA", "module": "m2"},
                        ]
                    },
                },
            )
        )
        engine.publish_system(
            SystemMessage(
                kind="model_update_batch",
                payload={
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "generation": 0,
                    "updates_total": 1,
                    "parameter_counts": {
                        "categorical": 1,
                        "boolean": 0,
                        "numeric": 0,
                    },
                    "abs_delta_by_method": {"categorical": 0.2},
                    "top_target_deltas": [
                        {
                            "target": "TGT",
                            "abs_delta": 0.2,
                            "signed_delta": 0.2,
                            "updates": 1,
                        }
                    ],
                    "updates": [
                        {
                            "generation": 0,
                            "evaluation_id": "eval-1",
                            "evaluation_seq": 1,
                            "pipeline_hash": "hash-1",
                            "source": "base",
                            "reward": 1.0,
                            "method": "categorical",
                            "target": "TGT",
                            "before": {
                                "chosen_weight": 0.5,
                                "chosen_probability": 0.5,
                            },
                            "after": {
                                "chosen_weight": 0.7,
                                "chosen_probability": 0.7,
                            },
                            "delta": {"abs_delta": 0.2, "signed_delta": 0.2},
                        }
                    ],
                },
            )
        )
        publisher = renderer.command_publisher
        assert callable(publisher)
        publisher(
            "explorer graph generation=current mode=explored metric=empirical svg=off"
        )

        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.show_graph and snapshot.model_graph_generation is not None:
                break
            time.sleep(0.02)
        snapshot = engine.snapshot_state()
        assert snapshot.show_graph is True
        assert snapshot.graph_mode == "explored"
        assert snapshot.model_graph_generation == 0
        assert snapshot.model_graph_paths["json"].endswith(
            "model_graph.explored.g0.json"
        )
        assert snapshot.model_graph_paths["dot"].endswith("model_graph.explored.g0.dot")
        engine.shutdown()
    finally:
        artifacts.close()

    graph_json = tmp_path / "artifacts" / "model_graph.explored.g0.json"
    graph_dot = tmp_path / "artifacts" / "model_graph.explored.g0.dot"
    assert graph_json.exists()
    assert graph_dot.exists()


def test_search_runtime_engine_explorer_base_effective_target_current_generation(
    tmp_path: Path,
) -> None:
    artifacts_root = tmp_path / "artifacts"
    _write_model_probabilities_payload(
        path=(
            artifacts_root
            / "model_probabilities_raw"
            / "model_probabilities.raw.g0.json"
        ),
        artifact_type="model_probabilities.raw",
        generation=0,
        categorical={"Algorithm_optimizer": [1.0, 2.0, 1.0]},
        boolean={"Classifier_use_prob": 0.6},
    )
    _write_model_probabilities_payload(
        path=(
            artifacts_root
            / "model_probabilities_raw"
            / "model_probabilities.effective.g0.json"
        ),
        artifact_type="model_probabilities.effective",
        generation=0,
        categorical={"Algorithm_optimizer": [3.0, 1.0, 1.0]},
        boolean={"Classifier_use_prob": 0.8},
    )
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-current-plane",
        artifacts_root=artifacts_root,
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-current-plane",
        mode="interactive",
        max_generations=2,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_event(
            RunEvent(
                event_type="generation_start",
                run_id="run-current-plane",
                timestamp="2026-01-01T00:00:00+00:00",
                generation=0,
            )
        )
        publisher = renderer.command_publisher
        assert callable(publisher)

        publisher("explorer base")
        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.model_explorer_mode == "base_current":
                break
            time.sleep(0.02)
        snapshot = engine.snapshot_state()
        assert snapshot.model_explorer_mode == "base_current"
        assert any(
            row.get("target") == "Algorithm_optimizer"
            for row in snapshot.model_explorer_rows
        )

        publisher("explorer target target=Algorithm_optimizer")
        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.model_explorer_mode == "target_detail_current_plane":
                break
            time.sleep(0.02)
        snapshot = engine.snapshot_state()
        assert snapshot.model_explorer_mode == "target_detail_current_plane"
        assert snapshot.model_explorer_rows[0]["kind"] == "meta"
        assert snapshot.model_explorer_rows[1]["kind"] == "option"

        publisher("explorer effective")
        deadline = time.time() + 1.5
        while time.time() < deadline:
            snapshot = engine.snapshot_state()
            if snapshot.model_explorer_mode == "effective_current":
                break
            time.sleep(0.02)
        snapshot = engine.snapshot_state()
        assert snapshot.model_explorer_mode == "effective_current"
        assert "explorer effective generation=0" in snapshot.command_feedback
        engine.shutdown()
    finally:
        artifacts.close()


def test_search_runtime_engine_explorer_effective_missing_artifact_has_hint(
    tmp_path: Path,
) -> None:
    artifacts_root = tmp_path / "artifacts"
    _write_model_probabilities_payload(
        path=(
            artifacts_root
            / "model_probabilities_raw"
            / "model_probabilities.raw.g0.json"
        ),
        artifact_type="model_probabilities.raw",
        generation=0,
        categorical={"Algorithm_optimizer": [1.0, 1.0]},
    )
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-missing-effective",
        artifacts_root=artifacts_root,
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-missing-effective",
        mode="interactive",
        max_generations=1,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    try:
        engine.start()
        engine.publish_event(
            RunEvent(
                event_type="generation_start",
                run_id="run-missing-effective",
                timestamp="2026-01-01T00:00:00+00:00",
                generation=0,
            )
        )
        publisher = renderer.command_publisher
        assert callable(publisher)
        publisher("explorer effective")

        deadline = time.time() + 1.5
        while time.time() < deadline:
            feedback = engine.snapshot_state().command_feedback
            if "missing artifact" in feedback:
                break
            time.sleep(0.02)
        feedback = engine.snapshot_state().command_feedback
        assert "explorer effective missing artifact" in feedback
        assert "hyperpriors.enabled=true" in feedback
        assert "hyperpriors.audit.capture_model_probabilities_raw=true" in feedback
        engine.shutdown()
    finally:
        artifacts.close()


def test_search_runtime_engine_emits_result_when_command_execution_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-command-error",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=True,
    )
    renderer = _InteractiveBridgeRenderer()
    engine = SearchRuntimeEngine.create(
        run_id="run-command-error",
        mode="interactive",
        max_generations=1,
        renderer=renderer,
        fallback_renderer=None,
        artifacts=artifacts,
    )
    monkeypatch.setattr(
        "hypergoal.observability.search_runtime.engine.parse_command",
        lambda _: (_ for _ in ()).throw(RuntimeError("parse boom")),
    )

    try:
        engine.start()
        publisher = renderer.command_publisher
        assert callable(publisher)
        publisher("help")

        deadline = time.time() + 1.5
        while time.time() < deadline:
            rows = [
                json.loads(line)
                for line in (tmp_path / "artifacts" / "interactive_commands.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            if any(row.get("phase") == "result" for row in rows):
                break
            time.sleep(0.02)
        engine.shutdown()
    finally:
        artifacts.close()

    rows = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "interactive_commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    result_rows = [row for row in rows if row.get("phase") == "result"]
    assert result_rows
    assert result_rows[-1]["status"] == "error"
    assert "command execution failed" in result_rows[-1]["message"]


def test_search_runtime_engine_shutdown_writes_telemetry_summary_without_run_end(
    tmp_path: Path,
) -> None:
    artifacts = SearchRuntimeArtifacts.open(
        run_id="run-telemetry-finalize",
        artifacts_root=tmp_path / "artifacts",
        interactive_enabled=False,
        telemetry_enabled=True,
    )
    telemetry = SearchTelemetryAggregator(
        run_id="run-telemetry-finalize",
        config=TelemetryConfig(
            mode="basic",
            sinks=("local",),
            snapshot_period_s=1.0,
            hypervolume_reference=None,
        ),
    )
    engine = SearchRuntimeEngine.create(
        run_id="run-telemetry-finalize",
        mode="plain",
        max_generations=1,
        renderer=NullRenderer(),
        fallback_renderer=None,
        artifacts=artifacts,
        telemetry=telemetry,
    )
    try:
        engine.start()
        engine.publish_event(
            RunEvent(
                event_type="run_start",
                run_id="run-telemetry-finalize",
                timestamp="2026-01-01T00:00:00+00:00",
                payload={"objectives": ["acc"], "maximize": [True]},
            )
        )
        engine.publish_event(
            RunEvent(
                event_type="generation_start",
                run_id="run-telemetry-finalize",
                timestamp="2026-01-01T00:00:01+00:00",
                generation=0,
            )
        )
        engine.publish_event(
            RunEvent(
                event_type="evaluation_start",
                run_id="run-telemetry-finalize",
                timestamp="2026-01-01T00:00:02+00:00",
                generation=0,
                evaluation_seq=1,
                pipeline_hash="hash-1",
                source="base",
            )
        )
        engine.publish_event(
            RunEvent(
                event_type="evaluation_end",
                run_id="run-telemetry-finalize",
                timestamp="2026-01-01T00:00:03+00:00",
                generation=0,
                evaluation_seq=1,
                evaluation_id="eval-1",
                pipeline_hash="hash-1",
                source="base",
                status="SUCCESS",
                metrics={"acc": 0.9},
            )
        )
        engine.shutdown()
    finally:
        artifacts.close()

    run_summary_path = tmp_path / "artifacts" / "telemetry_run_summary.json"
    assert run_summary_path.exists()
    summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    assert summary["schema_version"] == "telemetry"
    assert summary["run_id"] == "run-telemetry-finalize"
    assert summary["total_evaluated"] == 1
    assert summary["telemetry_mode"] == "basic"
