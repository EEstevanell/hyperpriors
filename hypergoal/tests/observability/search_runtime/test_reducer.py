from __future__ import annotations

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.search_runtime.messages import (
    CommandExecutionMessage,
    RunEventMessage,
    SequencedMessage,
    SystemMessage,
)
from hypergoal.observability.search_runtime.reducer import reduce_runtime_state
from hypergoal.observability.search_runtime.state_models import (
    ModelDeltaRow,
    ModelSnapshotRow,
    ModelUpdateHistoryRow,
    PipelineActivityRow,
)


def test_reducer_marks_stop_requested_only_via_reducer() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=3)
    message = SequencedMessage(
        runtime_seq=1,
        message=CommandExecutionMessage(
            raw_command="stop",
            command_id="cmd-stop",
            phase="result",
            timestamp="2026-01-01T00:00:00+00:00",
            status="ok",
            action="stop",
            message="graceful stop requested",
            metadata={},
        ),
    )

    next_state = reduce_runtime_state(
        state,
        message,
        elapsed_s=1.0,
        max_generations=3,
    )

    assert state.stop_requested is False
    assert next_state.stop_requested is True


def test_reducer_handles_deterministic_hash_inspect_ambiguity() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=3)

    start_a = SequencedMessage(
        runtime_seq=1,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:00+00:00",
                generation=0,
                evaluation_seq=1,
                pipeline_hash="abc123000",
                source="base",
            )
        ),
    )
    start_b = SequencedMessage(
        runtime_seq=2,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:01+00:00",
                generation=0,
                evaluation_seq=2,
                pipeline_hash="abc999111",
                source="base",
            )
        ),
    )
    inspect = SequencedMessage(
        runtime_seq=3,
        message=CommandExecutionMessage(
            raw_command="inspect hash:abc",
            command_id="cmd-inspect",
            phase="result",
            timestamp="2026-01-01T00:00:02+00:00",
            status="ok",
            action="inspect",
            message="inspect hash:abc",
            metadata={"selector_type": "hash", "selector_value": "abc"},
        ),
    )

    s1 = reduce_runtime_state(state, start_a, elapsed_s=1.0, max_generations=3)
    s2 = reduce_runtime_state(s1, start_b, elapsed_s=2.0, max_generations=3)
    s3 = reduce_runtime_state(s2, inspect, elapsed_s=3.0, max_generations=3)

    assert "ambiguous" in s3.command_feedback


def test_reducer_updates_telemetry_diagnostics_fields() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)

    run_start = SequencedMessage(
        runtime_seq=1,
        message=RunEventMessage(
            event=RunEvent(
                event_type="run_start",
                run_id="run",
                timestamp="2026-01-01T00:00:00+00:00",
                payload={"objectives": ["acc"], "maximize": [True]},
            )
        ),
    )
    generation_start = SequencedMessage(
        runtime_seq=2,
        message=RunEventMessage(
            event=RunEvent(
                event_type="generation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:01+00:00",
                generation=0,
            )
        ),
    )
    evaluation_start = SequencedMessage(
        runtime_seq=3,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:02+00:00",
                generation=0,
                evaluation_seq=1,
                evaluation_id="eval-1",
                pipeline_hash="hash-1",
                source="base",
            )
        ),
    )
    evaluation_end = SequencedMessage(
        runtime_seq=4,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_end",
                run_id="run",
                timestamp="2026-01-01T00:00:03+00:00",
                generation=0,
                evaluation_seq=1,
                evaluation_id="eval-1",
                pipeline_hash="hash-1",
                source="base",
                status="SUCCESS",
                metrics={"acc": 0.8},
            )
        ),
    )

    s1 = reduce_runtime_state(state, run_start, elapsed_s=0.5, max_generations=2)
    s2 = reduce_runtime_state(s1, generation_start, elapsed_s=1.0, max_generations=2)
    s3 = reduce_runtime_state(s2, evaluation_start, elapsed_s=2.0, max_generations=2)
    s4 = reduce_runtime_state(s3, evaluation_end, elapsed_s=4.0, max_generations=2)

    assert s4.total_evaluated == 1
    assert s4.success_count == 1
    assert s4.pareto_front_size == 1
    assert s4.objective_generation_mean["acc"] == 0.8
    assert s4.objective_cumulative_mean["acc"] == 0.8
    assert s4.objective_generation_std["acc"] == 0.0
    assert s4.objective_cumulative_std["acc"] == 0.0
    assert "acc" in s4.objective_generation_moments
    assert "acc" in s4.objective_cumulative_moments
    assert s4.throughput_evals_per_s == 0.25
    assert s4.evaluation_latency_p50_ms == 1000.0
    assert s4.evaluation_latency_p95_ms == 1000.0
    assert s4.evaluation_latency_p99_ms == 1000.0
    assert 1 in s4.terminal_result_by_seq
    success_result = s4.terminal_result_by_seq[1]
    assert success_result.status == "SUCCESS"
    assert success_result.objectives == {"acc": 0.8}


def test_reducer_stores_terminal_failure_payload_for_inspect() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    evaluation_start = SequencedMessage(
        runtime_seq=1,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:02+00:00",
                generation=0,
                evaluation_seq=2,
                evaluation_id="eval-2",
                pipeline_hash="hash-2",
                source="base",
            )
        ),
    )
    evaluation_end = SequencedMessage(
        runtime_seq=2,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_end",
                run_id="run",
                timestamp="2026-01-01T00:00:03+00:00",
                generation=0,
                evaluation_seq=2,
                evaluation_id="eval-2",
                pipeline_hash="hash-2",
                source="base",
                status="CRASH",
                error_message="Process crashed (exitcode=-9).",
                payload={
                    "error_type": "CRASH",
                    "error_message": "Process crashed (exitcode=-9).",
                    "error_traceback": "Traceback\\nline2",
                    "crash_exit_code": -9,
                    "crash_signal": "SIGKILL",
                    "warnings": ["worker warning"],
                    "custom": {"epsilon_greed": False},
                    "observations": {"partial_time_ms": 123.0},
                },
            )
        ),
    )

    s1 = reduce_runtime_state(state, evaluation_start, elapsed_s=1.0, max_generations=2)
    s2 = reduce_runtime_state(s1, evaluation_end, elapsed_s=2.0, max_generations=2)

    assert 2 in s2.terminal_result_by_seq
    failure_result = s2.terminal_result_by_seq[2]
    assert failure_result.status == "CRASH"
    assert failure_result.error_type == "CRASH"
    assert failure_result.crash_exit_code == -9
    assert failure_result.crash_signal == "SIGKILL"
    assert failure_result.warnings == ("worker warning",)
    assert failure_result.observations["partial_time_ms"] == 123.0


def test_reducer_applies_model_update_batch_snapshot() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    message = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 3,
                "parameter_counts": {
                    "pipe_node": 11,
                    "pipe_transition": 21,
                    "categorical": 5,
                    "boolean": 2,
                    "numeric": 1,
                    "numeric_clamp": 3,
                },
                "abs_delta_by_method": {
                    "categorical": 0.8,
                    "boolean": 0.2,
                },
                "top_target_deltas": [
                    {
                        "target": "TGT",
                        "abs_delta": 0.6,
                        "signed_delta": 0.4,
                        "updates": 2,
                    }
                ],
            },
        ),
    )

    next_state = reduce_runtime_state(
        state,
        message,
        elapsed_s=1.0,
        max_generations=2,
    )

    assert len(next_state.model_snapshots) == 1
    snapshot = next_state.model_snapshots[0]
    assert snapshot.categorical_count == 5
    assert snapshot.boolean_count == 2
    assert snapshot.numeric_count == 1
    assert snapshot.pipe_node_count == 11
    assert snapshot.pipe_transition_count == 21
    assert snapshot.numeric_clamp_count == 3
    assert snapshot.updates_total == 3
    assert snapshot.abs_delta_total == 1.0
    assert snapshot.top_deltas[0].target == "TGT"


def test_reducer_pipeline_sampled_stores_structured_pipeline_json() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    message = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="pipeline_sampled",
            timestamp="2026-01-01T00:00:00+00:00",
            payload={
                "pipeline_hash": "hash-1",
                "pipeline_repr": "Identity()",
                "pipeline_json": {
                    "algorithms": [
                        {
                            "name": "Identity",
                            "module": "hypergoal.tests.observability.search_runtime",
                            "params": {"dropout": 0.1},
                        }
                    ]
                },
            },
        ),
    )

    next_state = reduce_runtime_state(
        state,
        message,
        elapsed_s=1.0,
        max_generations=2,
    )

    assert next_state.sampled_repr_by_hash["hash-1"] == "Identity()"
    pipeline_json = next_state.sampled_pipeline_json_by_hash["hash-1"]
    algorithms = pipeline_json["algorithms"]
    assert isinstance(algorithms, list)
    assert algorithms
    assert isinstance(algorithms[0], dict)
    assert algorithms[0]["name"] == "Identity"


def test_reducer_pipeline_sampled_preserves_source_and_sample_seq_identity() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)

    sampled_base = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="pipeline_sampled",
            payload={
                "pipeline_hash": "dup-hash",
                "pipeline_repr": "BasePipeline()",
                "source": "base",
                "sample_seq": 1,
                "pipeline_json": {"algorithms": [{"name": "Base"}]},
            },
        ),
    )
    sampled_effective = SequencedMessage(
        runtime_seq=2,
        message=SystemMessage(
            kind="pipeline_sampled",
            payload={
                "pipeline_hash": "dup-hash",
                "pipeline_repr": "EffectivePipeline()",
                "source": "effective",
                "sample_seq": 2,
                "pipeline_json": {"algorithms": [{"name": "Effective"}]},
            },
        ),
    )
    evaluation_start = SequencedMessage(
        runtime_seq=3,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:03+00:00",
                generation=0,
                evaluation_seq=11,
                sample_seq=2,
                pipeline_hash="dup-hash",
                source="effective",
            )
        ),
    )

    s1 = reduce_runtime_state(state, sampled_base, elapsed_s=1.0, max_generations=2)
    s2 = reduce_runtime_state(s1, sampled_effective, elapsed_s=2.0, max_generations=2)
    s3 = reduce_runtime_state(s2, evaluation_start, elapsed_s=3.0, max_generations=2)

    assert s3.sampled_repr_by_seq[1] == "BasePipeline()"
    assert s3.sampled_repr_by_seq[2] == "EffectivePipeline()"
    assert s3.sampled_source_by_seq[1] == "base"
    assert s3.sampled_source_by_seq[2] == "effective"
    assert s3.pipeline_activity
    row = s3.pipeline_activity[-1]
    assert row.sample_seq == 2
    assert row.source == "effective"
    assert row.short_repr == "EffectivePipeline()"


def test_reducer_inspect_clear_resets_focus_fields() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        max_generations=2,
        inspect_selector="seq:2",
        inspect_focus_seq=2,
        inspect_focus_hash="hash-2",
    )
    message = SequencedMessage(
        runtime_seq=1,
        message=CommandExecutionMessage(
            raw_command="inspect clear",
            command_id="cmd-clear",
            phase="result",
            timestamp="2026-01-01T00:00:00+00:00",
            status="ok",
            action="inspect_clear",
            message="inspect cleared",
            metadata={},
        ),
    )

    next_state = reduce_runtime_state(
        state,
        message,
        elapsed_s=1.0,
        max_generations=2,
    )

    assert next_state.inspect_selector is None
    assert next_state.inspect_focus_seq is None
    assert next_state.inspect_focus_hash is None


def test_reducer_model_explorer_contexts_open_then_trace_open_to_inspect_seq() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)

    start = SequencedMessage(
        runtime_seq=1,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:00+00:00",
                generation=0,
                evaluation_seq=1,
                pipeline_hash="hash-1",
                source="base",
            )
        ),
    )
    model_update = SequencedMessage(
        runtime_seq=2,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:01+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 0, "boolean": 1, "numeric": 0},
                "abs_delta_by_method": {"boolean": 0.4},
                "top_target_deltas": [
                    {
                        "target": "TGT",
                        "abs_delta": 0.4,
                        "signed_delta": 0.3,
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
                        "after": {"p_true": 0.8},
                        "delta": {"abs_delta": 0.4, "signed_delta": 0.3},
                    }
                ],
            },
        ),
    )
    contexts = SequencedMessage(
        runtime_seq=3,
        message=CommandExecutionMessage(
            raw_command="explorer contexts generation=current",
            command_id="cmd-model-contexts",
            phase="result",
            timestamp="2026-01-01T00:00:02+00:00",
            status="ok",
            action="explorer_contexts",
            message="explorer contexts generation=current",
            metadata={
                "generation": "current",
                "method": None,
                "min_abs": None,
                "limit": None,
            },
        ),
    )
    open_context = SequencedMessage(
        runtime_seq=4,
        message=CommandExecutionMessage(
            raw_command="explorer open 1",
            command_id="cmd-model-jump",
            phase="result",
            timestamp="2026-01-01T00:00:03+00:00",
            status="ok",
            action="explorer_open",
            message="explorer open 1",
            metadata={"row_index": 1},
        ),
    )
    open_trace = SequencedMessage(
        runtime_seq=5,
        message=CommandExecutionMessage(
            raw_command="explorer open 1",
            command_id="cmd-model-open-trace",
            phase="result",
            timestamp="2026-01-01T00:00:04+00:00",
            status="ok",
            action="explorer_open",
            message="explorer open 1",
            metadata={"row_index": 1},
        ),
    )

    s1 = reduce_runtime_state(state, start, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, model_update, elapsed_s=0.2, max_generations=2)
    s3 = reduce_runtime_state(s2, contexts, elapsed_s=0.3, max_generations=2)
    s4 = reduce_runtime_state(s3, open_context, elapsed_s=0.4, max_generations=2)
    s5 = reduce_runtime_state(s4, open_trace, elapsed_s=0.5, max_generations=2)

    assert s3.model_explorer_mode == "contexts"
    assert len(s3.model_explorer_rows) == 1
    assert s3.model_explorer_jumpable_seqs == [1]
    assert s4.model_explorer_mode == "trace"
    assert s5.inspect_selector == "seq:1"
    assert s5.inspect_focus_seq == 1
    assert s5.inspect_focus_hash == "hash-1"


def test_reducer_explorer_target_renders_nested_option_rows() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    model_update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 1, "boolean": 0, "numeric": 0},
                "updates": [
                    {
                        "generation": 0,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 1.0,
                        "method": "categorical",
                        "target": "Algorithm_optimizer",
                        "value": 1,
                        "n_options": 3,
                        "before": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.333333,
                            "weights": [1.0, 1.0, 1.0],
                        },
                        "after": {
                            "chosen_weight": 2.0,
                            "chosen_probability": 0.5,
                            "weights": [1.0, 2.0, 1.0],
                        },
                        "delta": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.166667,
                            "weights": [0.0, 1.0, 0.0],
                            "abs_delta": 1.0,
                            "signed_delta": 1.0,
                        },
                    }
                ],
            },
        ),
    )
    target = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer generation=current",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_target",
            message="explorer target target=Algorithm_optimizer",
            metadata={"target": "Algorithm_optimizer", "generation": "current"},
        ),
    )

    s1 = reduce_runtime_state(state, model_update, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, target, elapsed_s=0.2, max_generations=2)

    assert s2.model_explorer_mode == "target_detail"
    assert s2.model_explorer_rows[0]["kind"] == "meta"
    assert s2.model_explorer_rows[1]["kind"] == "option"
    assert s2.model_explorer_rows[1]["option_idx"] == 0
    assert s2.model_explorer_rows[3]["option_idx"] == 2
    assert s2.model_explorer_rows[1]["label_source"] == "unknown"
    assert s2.model_explorer_rows[1]["label"] == "idx:0"


def test_reducer_explorer_base_and_effective_modes_render_from_enriched_rows() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=3)
    explorer_base = SequencedMessage(
        runtime_seq=1,
        message=CommandExecutionMessage(
            raw_command="explorer base",
            command_id="cmd-base",
            phase="result",
            timestamp="2026-01-01T00:00:00+00:00",
            status="ok",
            action="explorer_base",
            message="explorer base generation=2 rows=1",
            metadata={
                "plane": "base",
                "generation": 2,
                "target_rows": [
                    {
                        "target": "Algorithm_optimizer",
                        "family": "categorical",
                        "summary": "n_options=2",
                        "generation": 2,
                        "plane": "base",
                    }
                ],
            },
        ),
    )
    explorer_target = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_target",
            message="explorer target target=Algorithm_optimizer plane=base generation=2 options=2",
            metadata={
                "target": "Algorithm_optimizer",
                "plane": "base",
                "generation": 2,
                "detail_rows": [
                    {
                        "kind": "meta",
                        "target": "Algorithm_optimizer",
                        "family": "categorical",
                        "n_options": 2,
                        "generation": 2,
                        "plane": "base",
                    },
                    {
                        "kind": "option",
                        "target": "Algorithm_optimizer",
                        "family": "categorical",
                        "generation": 2,
                        "option_idx": 0,
                        "label": "idx:0",
                        "label_source": "unknown",
                        "weight": 1.0,
                        "probability": 0.5,
                    },
                ],
            },
        ),
    )
    explorer_effective = SequencedMessage(
        runtime_seq=3,
        message=CommandExecutionMessage(
            raw_command="explorer effective",
            command_id="cmd-effective",
            phase="result",
            timestamp="2026-01-01T00:00:02+00:00",
            status="ok",
            action="explorer_effective",
            message="explorer effective generation=2 rows=1",
            metadata={
                "plane": "effective",
                "generation": 2,
                "target_rows": [
                    {
                        "target": "Algorithm_optimizer",
                        "family": "categorical",
                        "summary": "n_options=2",
                        "generation": 2,
                        "plane": "effective",
                    }
                ],
            },
        ),
    )

    s1 = reduce_runtime_state(state, explorer_base, elapsed_s=0.1, max_generations=3)
    s2 = reduce_runtime_state(s1, explorer_target, elapsed_s=0.2, max_generations=3)
    s3 = reduce_runtime_state(s2, explorer_effective, elapsed_s=0.3, max_generations=3)

    assert s1.model_explorer_mode == "base_current"
    assert s1.model_explorer_rows[0]["target"] == "Algorithm_optimizer"
    assert s2.model_explorer_mode == "target_detail_current_plane"
    assert s2.model_explorer_rows[0]["kind"] == "meta"
    assert s2.model_explorer_rows[0]["plane"] == "base"
    assert s3.model_explorer_mode == "effective_current"
    assert s3.model_explorer_rows[0]["plane"] == "effective"


def test_reducer_explorer_target_requires_active_plane_for_current_plane_view() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    target_error = SequencedMessage(
        runtime_seq=1,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:00+00:00",
            status="error",
            action="explorer_target",
            message=(
                "explorer target requires active plane; "
                "run explorer base or explorer effective first"
            ),
            metadata={"target": "Algorithm_optimizer", "error_type": "plane_unset"},
        ),
    )

    next_state = reduce_runtime_state(
        state,
        target_error,
        elapsed_s=0.1,
        max_generations=2,
    )

    assert next_state.model_explorer_mode == "summary"
    assert (
        "run explorer base or explorer effective first" in next_state.command_feedback
    )


def test_reducer_explorer_open_contexts_prefers_target_detail_for_categorical() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    model_update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 1, "boolean": 0, "numeric": 0},
                "updates": [
                    {
                        "generation": 0,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 1.0,
                        "method": "categorical",
                        "target": "Algorithm_optimizer",
                        "value": 1,
                        "n_options": 2,
                        "before": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.5,
                            "weights": [1.0, 1.0],
                        },
                        "after": {
                            "chosen_weight": 2.0,
                            "chosen_probability": 0.666667,
                            "weights": [1.0, 2.0],
                        },
                        "delta": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.166667,
                            "weights": [0.0, 1.0],
                            "abs_delta": 1.0,
                            "signed_delta": 1.0,
                        },
                    }
                ],
            },
        ),
    )
    contexts = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer targets generation=current method=categorical",
            command_id="cmd-targets",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_contexts",
            message="explorer targets generation=current",
            metadata={
                "generation": "current",
                "method": "categorical",
                "min_abs": None,
                "limit": None,
            },
        ),
    )
    open_row = SequencedMessage(
        runtime_seq=3,
        message=CommandExecutionMessage(
            raw_command="explorer open 1",
            command_id="cmd-open",
            phase="result",
            timestamp="2026-01-01T00:00:02+00:00",
            status="ok",
            action="explorer_open",
            message="explorer open 1",
            metadata={"row_index": 1},
        ),
    )

    s1 = reduce_runtime_state(state, model_update, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, contexts, elapsed_s=0.2, max_generations=2)
    s3 = reduce_runtime_state(s2, open_row, elapsed_s=0.3, max_generations=2)

    assert s2.model_explorer_mode == "contexts"
    assert s3.model_explorer_mode == "target_detail"
    assert s3.model_explorer_rows[0]["target"] == "Algorithm_optimizer"


def test_reducer_explorer_target_reports_compact_capture_limitation() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    model_update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 1, "boolean": 0, "numeric": 0},
                "updates": [
                    {
                        "generation": 0,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 1.0,
                        "method": "categorical",
                        "target": "Algorithm_optimizer",
                        "value": 1,
                        "n_options": 3,
                        "before": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.333333,
                        },
                        "after": {
                            "chosen_weight": 2.0,
                            "chosen_probability": 0.5,
                        },
                        "delta": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.166667,
                            "abs_delta": 1.0,
                            "signed_delta": 1.0,
                        },
                    }
                ],
            },
        ),
    )
    target = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer generation=current",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_target",
            message="explorer target target=Algorithm_optimizer",
            metadata={"target": "Algorithm_optimizer", "generation": "current"},
        ),
    )

    s1 = reduce_runtime_state(state, model_update, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, target, elapsed_s=0.2, max_generations=2)

    assert s2.model_explorer_mode == "target_detail"
    assert s2.model_explorer_rows[0]["kind"] == "meta"
    assert s2.model_explorer_rows[1]["kind"] == "info"
    assert "compact capture" in str(s2.model_explorer_rows[1]["message"])
    assert "requires full capture" in s2.command_feedback


def test_reducer_explorer_target_label_precedence_surface_trace_unknown() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    model_update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 1, "boolean": 0, "numeric": 0},
                "updates": [
                    {
                        "generation": 0,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 1.0,
                        "method": "categorical",
                        "target": "Algorithm_optimizer",
                        "value": 1,
                        "option_label": "sgd",
                        "n_options": 3,
                        "option_catalog": [
                            {"option_idx": 0, "label": "adam"},
                            {"option_idx": 1, "label": None},
                            {"option_idx": 2, "label": None},
                        ],
                        "before": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.333333,
                            "weights": [1.0, 1.0, 1.0],
                        },
                        "after": {
                            "chosen_weight": 2.0,
                            "chosen_probability": 0.5,
                            "weights": [1.0, 2.0, 1.0],
                        },
                        "delta": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.166667,
                            "weights": [0.0, 1.0, 0.0],
                            "abs_delta": 1.0,
                            "signed_delta": 1.0,
                        },
                    }
                ],
            },
        ),
    )
    target = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer generation=current",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_target",
            message="explorer target target=Algorithm_optimizer",
            metadata={"target": "Algorithm_optimizer", "generation": "current"},
        ),
    )

    s1 = reduce_runtime_state(state, model_update, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, target, elapsed_s=0.2, max_generations=2)

    option_rows = s2.model_explorer_rows[1:]
    assert [row["label"] for row in option_rows] == ["adam", "sgd", "idx:2"]
    assert [row["label_source"] for row in option_rows] == [
        "surface",
        "trace",
        "unknown",
    ]


def test_reducer_explorer_target_reports_malformed_vectors() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    model_update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 1, "boolean": 0, "numeric": 0},
                "updates": [
                    {
                        "generation": 0,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 1.0,
                        "method": "categorical",
                        "target": "Algorithm_optimizer",
                        "value": 1,
                        "n_options": 3,
                        "before": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.333333,
                            "weights": [1.0, 1.0, 1.0],
                        },
                        "after": {
                            "chosen_weight": 2.0,
                            "chosen_probability": 0.5,
                            "weights": [1.0, 2.0],
                        },
                        "delta": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.166667,
                            "weights": [0.0, 1.0, 0.0],
                            "abs_delta": 1.0,
                            "signed_delta": 1.0,
                        },
                    }
                ],
            },
        ),
    )
    target = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer generation=current",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_target",
            message="explorer target target=Algorithm_optimizer",
            metadata={"target": "Algorithm_optimizer", "generation": "current"},
        ),
    )

    s1 = reduce_runtime_state(state, model_update, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, target, elapsed_s=0.2, max_generations=2)

    assert s2.model_explorer_mode == "target_detail"
    assert s2.model_explorer_rows[1]["kind"] == "info"
    assert "malformed" in str(s2.model_explorer_rows[1]["message"]).lower()
    assert "malformed option vectors" in s2.command_feedback


def test_reducer_explorer_target_rejects_boolean_in_weight_vectors() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    model_update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 1, "boolean": 0, "numeric": 0},
                "updates": [
                    {
                        "generation": 0,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 1.0,
                        "method": "categorical",
                        "target": "Algorithm_optimizer",
                        "value": 1,
                        "n_options": 3,
                        "before": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.333333,
                            "weights": [1.0, 1.0, 1.0],
                        },
                        "after": {
                            "chosen_weight": 2.0,
                            "chosen_probability": 0.5,
                            "weights": [1.0, True, 1.0],
                        },
                        "delta": {
                            "chosen_weight": 1.0,
                            "chosen_probability": 0.166667,
                            "weights": [0.0, 1.0, 0.0],
                            "abs_delta": 1.0,
                            "signed_delta": 1.0,
                        },
                    }
                ],
            },
        ),
    )
    target = SequencedMessage(
        runtime_seq=2,
        message=CommandExecutionMessage(
            raw_command="explorer target target=Algorithm_optimizer generation=current",
            command_id="cmd-target",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="explorer_target",
            message="explorer target target=Algorithm_optimizer",
            metadata={"target": "Algorithm_optimizer", "generation": "current"},
        ),
    )

    s1 = reduce_runtime_state(state, model_update, elapsed_s=0.1, max_generations=2)
    s2 = reduce_runtime_state(s1, target, elapsed_s=0.2, max_generations=2)

    assert s2.model_explorer_mode == "target_detail"
    assert s2.model_explorer_rows[1]["kind"] == "info"
    assert "after.weights must be a numeric vector" in str(
        s2.model_explorer_rows[1]["message"]
    )
    assert "malformed option vectors" in s2.command_feedback


def test_reducer_model_explorer_trace_diff_and_back() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=3)

    update_gen0 = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 0,
                "updates_total": 1,
                "parameter_counts": {"categorical": 0, "boolean": 1, "numeric": 0},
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
                        "evaluation_id": "eval-0",
                        "evaluation_seq": 1,
                        "pipeline_hash": "hash-0",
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
        ),
    )
    update_gen1 = SequencedMessage(
        runtime_seq=2,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:01+00:00",
                "generation": 1,
                "updates_total": 1,
                "parameter_counts": {"categorical": 0, "boolean": 1, "numeric": 0},
                "abs_delta_by_method": {"boolean": 0.4},
                "top_target_deltas": [
                    {
                        "target": "TGT",
                        "abs_delta": 0.4,
                        "signed_delta": 0.1,
                        "updates": 1,
                    }
                ],
                "updates": [
                    {
                        "generation": 1,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 2,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 0.5,
                        "method": "boolean",
                        "target": "TGT",
                        "before": {"p_true": 0.7},
                        "after": {"p_true": 0.8},
                        "delta": {"abs_delta": 0.4, "signed_delta": 0.1},
                    }
                ],
            },
        ),
    )
    trace = SequencedMessage(
        runtime_seq=3,
        message=CommandExecutionMessage(
            raw_command="explorer trace target=TGT from=0 to=1",
            command_id="cmd-model-trace",
            phase="result",
            timestamp="2026-01-01T00:00:02+00:00",
            status="ok",
            action="explorer_trace",
            message="explorer trace target=TGT",
            metadata={
                "target": "TGT",
                "from_generation": 0,
                "to_generation": 1,
                "limit": None,
            },
        ),
    )
    diff = SequencedMessage(
        runtime_seq=4,
        message=CommandExecutionMessage(
            raw_command="explorer diff from=0 to=1",
            command_id="cmd-model-diff",
            phase="result",
            timestamp="2026-01-01T00:00:03+00:00",
            status="ok",
            action="explorer_diff",
            message="explorer diff from=0 to=1",
            metadata={"gen_a": 0, "gen_b": 1, "limit": None},
        ),
    )
    back = SequencedMessage(
        runtime_seq=5,
        message=CommandExecutionMessage(
            raw_command="explorer back",
            command_id="cmd-model-back",
            phase="result",
            timestamp="2026-01-01T00:00:04+00:00",
            status="ok",
            action="explorer_back",
            message="explorer back",
            metadata={},
        ),
    )

    s1 = reduce_runtime_state(state, update_gen0, elapsed_s=0.1, max_generations=3)
    s2 = reduce_runtime_state(s1, update_gen1, elapsed_s=0.2, max_generations=3)
    s3 = reduce_runtime_state(s2, trace, elapsed_s=0.3, max_generations=3)
    s4 = reduce_runtime_state(s3, diff, elapsed_s=0.4, max_generations=3)
    s5 = reduce_runtime_state(s4, back, elapsed_s=0.5, max_generations=3)

    assert s3.model_explorer_mode == "trace"
    assert len(s3.model_explorer_rows) == 2
    assert s4.model_explorer_mode == "diff"
    assert s4.model_explorer_rows
    assert s5.model_explorer_mode == "trace"


def test_reducer_shares_heavy_slices_for_non_mutating_messages() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        max_generations=2,
        sampled_pipeline_json_by_hash={"hash-1": {"algorithms": []}},
        model_update_history=[
            ModelUpdateHistoryRow(
                generation=0,
                evaluation_id="eval-1",
                evaluation_seq=1,
                pipeline_hash="hash-1",
                source="base",
                reward=1.0,
                method="boolean",
                target="TGT",
                abs_delta=0.1,
                signed_delta=0.1,
                before={"p_true": 0.5},
                after={"p_true": 0.6},
                delta={"abs_delta": 0.1, "signed_delta": 0.1},
            )
        ],
        model_snapshots=[
            ModelSnapshotRow(
                generation=0,
                captured_at="2026-01-01T00:00:00+00:00",
                categorical_count=0,
                boolean_count=1,
                numeric_count=0,
                top_deltas=[
                    ModelDeltaRow(
                        pipeline_hash="TGT",
                        generation=0,
                        score=0.1,
                        target="TGT",
                        signed_delta=0.1,
                        updates=1,
                    )
                ],
                updates_total=1,
                abs_delta_total=0.1,
                abs_delta_by_method={"boolean": 0.1},
            )
        ],
    )
    stop = SequencedMessage(
        runtime_seq=1,
        message=CommandExecutionMessage(
            raw_command="stop",
            command_id="cmd-stop",
            phase="result",
            timestamp="2026-01-01T00:00:01+00:00",
            status="ok",
            action="stop",
            message="graceful stop requested",
            metadata={},
        ),
    )

    next_state = reduce_runtime_state(state, stop, elapsed_s=1.0, max_generations=2)

    assert next_state.model_update_history is state.model_update_history
    assert next_state.model_snapshots is state.model_snapshots
    assert (
        next_state.sampled_pipeline_json_by_hash is state.sampled_pipeline_json_by_hash
    )


def test_reducer_model_update_batch_uses_copy_on_write_for_history() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        max_generations=2,
        model_update_history=[
            ModelUpdateHistoryRow(
                generation=0,
                evaluation_id="eval-0",
                evaluation_seq=1,
                pipeline_hash="hash-0",
                source="base",
                reward=1.0,
                method="boolean",
                target="TGT",
                abs_delta=0.2,
                signed_delta=0.2,
                before={"p_true": 0.5},
                after={"p_true": 0.7},
                delta={"abs_delta": 0.2, "signed_delta": 0.2},
            )
        ],
    )
    update = SequencedMessage(
        runtime_seq=1,
        message=SystemMessage(
            kind="model_update_batch",
            payload={
                "timestamp": "2026-01-01T00:00:00+00:00",
                "generation": 1,
                "updates_total": 1,
                "parameter_counts": {"categorical": 0, "boolean": 1, "numeric": 0},
                "updates": [
                    {
                        "generation": 1,
                        "evaluation_id": "eval-1",
                        "evaluation_seq": 2,
                        "pipeline_hash": "hash-1",
                        "source": "base",
                        "reward": 0.9,
                        "method": "boolean",
                        "target": "TGT",
                        "before": {"p_true": 0.7},
                        "after": {"p_true": 0.8},
                        "delta": {"abs_delta": 0.1, "signed_delta": 0.1},
                    }
                ],
            },
        ),
    )

    next_state = reduce_runtime_state(state, update, elapsed_s=1.0, max_generations=2)

    assert len(state.model_update_history) == 1
    assert len(next_state.model_update_history) == 2
    assert next_state.model_update_history is not state.model_update_history


def test_reducer_pipeline_json_cache_is_bounded_and_touches_inspected_hash() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    runtime_seq = 1
    for idx in range(1, 501):
        sampled = SequencedMessage(
            runtime_seq=runtime_seq,
            message=SystemMessage(
                kind="pipeline_sampled",
                payload={
                    "pipeline_hash": f"h{idx}",
                    "pipeline_repr": f"Pipeline({idx})",
                    "pipeline_json": {"algorithms": [{"name": f"A{idx}"}]},
                },
            ),
        )
        state = reduce_runtime_state(
            state, sampled, elapsed_s=float(runtime_seq), max_generations=2
        )
        runtime_seq += 1

    state.pipeline_activity = [
        PipelineActivityRow(
            evaluation_seq=1,
            generation=0,
            pipeline_hash="h1",
            source="base",
            status="SUCCESS",
            primary_score=1.0,
            short_repr="Pipeline(1)",
            repr_missing=False,
            repr_missing_reason="",
        )
    ]
    inspect = SequencedMessage(
        runtime_seq=runtime_seq,
        message=CommandExecutionMessage(
            raw_command="inspect hash:h1",
            command_id="cmd-inspect-h1",
            phase="result",
            timestamp="2026-01-01T00:10:00+00:00",
            status="ok",
            action="inspect",
            message="inspect hash:h1",
            metadata={"selector_type": "hash", "selector_value": "h1"},
        ),
    )
    state = reduce_runtime_state(
        state, inspect, elapsed_s=float(runtime_seq), max_generations=2
    )
    runtime_seq += 1

    sampled_501 = SequencedMessage(
        runtime_seq=runtime_seq,
        message=SystemMessage(
            kind="pipeline_sampled",
            payload={
                "pipeline_hash": "h501",
                "pipeline_repr": "Pipeline(501)",
                "pipeline_json": {"algorithms": [{"name": "A501"}]},
            },
        ),
    )
    next_state = reduce_runtime_state(
        state, sampled_501, elapsed_s=float(runtime_seq), max_generations=2
    )

    assert len(next_state.sampled_pipeline_json_by_hash) == 500
    assert "h1" in next_state.sampled_pipeline_json_by_hash
    assert "h2" not in next_state.sampled_pipeline_json_by_hash


def test_reducer_pipeline_activity_version_changes_on_row_updates() -> None:
    state = RunViewState(run_id="run", mode="interactive", max_generations=2)
    start = SequencedMessage(
        runtime_seq=1,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_start",
                run_id="run",
                timestamp="2026-01-01T00:00:00+00:00",
                generation=0,
                evaluation_seq=1,
                evaluation_id="eval-1",
                pipeline_hash="hash-1",
                source="base",
            )
        ),
    )
    end = SequencedMessage(
        runtime_seq=2,
        message=RunEventMessage(
            event=RunEvent(
                event_type="evaluation_end",
                run_id="run",
                timestamp="2026-01-01T00:00:01+00:00",
                generation=0,
                evaluation_seq=1,
                evaluation_id="eval-1",
                pipeline_hash="hash-1",
                source="base",
                status="SUCCESS",
                metrics={"objective_0": 1.0},
            )
        ),
    )

    s1 = reduce_runtime_state(state, start, elapsed_s=1.0, max_generations=2)
    s2 = reduce_runtime_state(s1, end, elapsed_s=2.0, max_generations=2)

    assert s1.pipeline_activity_version == 1
    assert s2.pipeline_activity_version == 2


def test_reducer_explorer_graph_sets_graph_mode_and_metadata() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        max_generations=3,
        model_explorer_mode="contexts",
        model_explorer_rows=[{"target": "TGT", "abs_delta": 0.2}],
    )
    command = SequencedMessage(
        runtime_seq=1,
        message=CommandExecutionMessage(
            raw_command="explorer graph generation=current",
            command_id="cmd-graph",
            phase="result",
            timestamp="2026-01-01T00:00:00+00:00",
            status="ok",
            action="explorer_graph",
            message="explorer graph generation=1 nodes=4 edges=5",
            metadata={
                "generation": 1,
                "graph_mode": "overlay",
                "metric": "empirical",
                "graph_rows": [
                    {
                        "source": "Start",
                        "target": "Identity",
                        "probability": 0.75,
                        "count": 3,
                        "weight_visual": 4.0,
                    }
                ],
                "graph_paths": {
                    "json": "/tmp/model_graph.overlay.g1.json",
                    "dot": "/tmp/model_graph.overlay.g1.dot",
                },
                "graph_summary": {
                    "nodes_total": 4,
                    "edges_total": 5,
                    "evaluations_total": 3,
                },
            },
        ),
    )

    next_state = reduce_runtime_state(state, command, elapsed_s=1.0, max_generations=3)

    assert next_state.model_explorer_mode == "contexts"
    assert next_state.show_graph is True
    assert next_state.graph_mode == "overlay"
    assert next_state.model_graph_generation == 1
    assert next_state.model_graph_metric == "empirical"
    assert next_state.model_graph_paths["json"].endswith("model_graph.overlay.g1.json")
    assert next_state.model_graph_summary["nodes_total"] == 4
    assert next_state.graph_rows[0]["source"] == "Start"
    assert next_state.show_model is False
