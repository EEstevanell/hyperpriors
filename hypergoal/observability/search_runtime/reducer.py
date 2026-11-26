"""Pure reducer for interactive search runtime state."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from datetime import UTC, datetime
import math

from hypergoal.observability.events import JsonValue
from hypergoal.observability.renderers.base import (
    CandidateSummary,
    ObjectiveMoment,
    RunViewState,
)
from hypergoal.observability.search_runtime.messages import (
    CommandExecutionMessage,
    RunEventMessage,
    SequencedMessage,
    SystemMessage,
)
from hypergoal.observability.search_runtime.state_models import (
    ModelDeltaRow,
    ModelExplorerView,
    ModelUpdateHistoryRow,
    ModelSnapshotRow,
    PipelineActivityRow,
    PipelineTerminalResult,
)

_PIPELINE_RING_MAX = 200
_TOP_CANDIDATES_MAX = 10
_LATENCY_RING_MAX = 2048
_MODEL_UPDATE_HISTORY_MAX = 5000
_MODEL_EXPLORER_ROW_LIMIT_DEFAULT = 20
_MODEL_EXPLORER_ROW_LIMIT_MAX = 200
_SAMPLED_PIPELINE_JSON_CACHE_MAX = 500
_PROBABILITY_FAMILY_KEYS = (
    "pipe_node",
    "pipe_transition",
    "categorical",
    "boolean",
    "numeric",
    "numeric_clamp",
)
_CATEGORICAL_METHODS = {"categorical", "choice"}


def reduce_runtime_state(
    state: RunViewState,
    message: SequencedMessage,
    *,
    elapsed_s: float,
    max_generations: int,
) -> RunViewState:
    """Apply one runtime message to produce the next state."""

    msg = message.message
    next_state = _copy_state(state)
    next_state.runtime_seq = int(message.runtime_seq)

    if isinstance(msg, RunEventMessage):
        _apply_run_event(next_state, msg.event)
    elif isinstance(msg, CommandExecutionMessage):
        _apply_command(next_state, msg)
    elif isinstance(msg, SystemMessage):
        _apply_system(next_state, msg)

    _refresh_timing(next_state, elapsed_s=elapsed_s, max_generations=max_generations)
    return next_state


def _copy_state(state: RunViewState) -> RunViewState:
    return replace(
        state,
        top_candidates=list(state.top_candidates),
        pareto_candidates=list(state.pareto_candidates),
        objective_generation_moments={
            key: moment.clone()
            for key, moment in state.objective_generation_moments.items()
        },
        objective_cumulative_moments={
            key: moment.clone()
            for key, moment in state.objective_cumulative_moments.items()
        },
        objective_generation_mean=dict(state.objective_generation_mean),
        objective_cumulative_mean=dict(state.objective_cumulative_mean),
        objective_generation_std=dict(state.objective_generation_std),
        objective_cumulative_std=dict(state.objective_cumulative_std),
        error_buckets=dict(state.error_buckets),
        evaluation_started_at_by_seq=dict(state.evaluation_started_at_by_seq),
        evaluation_latency_samples_ms=list(state.evaluation_latency_samples_ms),
        sampled_repr_by_seq=dict(state.sampled_repr_by_seq),
        sampled_source_by_seq=dict(state.sampled_source_by_seq),
        sampled_hash_by_seq=dict(state.sampled_hash_by_seq),
        sampled_repr_by_hash=dict(state.sampled_repr_by_hash),
        pipeline_activity=list(state.pipeline_activity),
        terminal_result_by_seq=dict(state.terminal_result_by_seq),
        graph_rows=[_clone_json_object(row) for row in state.graph_rows],
        model_graph_paths=dict(state.model_graph_paths),
        model_graph_summary=_clone_json_object(state.model_graph_summary),
        graph_space_nodes=[_clone_json_object(row) for row in state.graph_space_nodes],
        graph_space_edges=[_clone_json_object(row) for row in state.graph_space_edges],
    )


def _apply_run_event(state: RunViewState, event) -> None:  # noqa: ANN001
    et = event.event_type
    payload = event.payload or {}

    if et == "run_start":
        objectives = payload.get("objectives", [])
        maximize = payload.get("maximize", [])
        if isinstance(objectives, list):
            state.objective_names = tuple(str(x) for x in objectives)
        if isinstance(maximize, list):
            state.maximize = tuple(bool(x) for x in maximize)
        state.started_timestamp = event.timestamp
        state.pareto_candidates = []
        state.pareto_front_size = 0
        state.objective_generation_moments = {}
        state.objective_cumulative_moments = {}
        state.objective_generation_mean = {}
        state.objective_cumulative_mean = {}
        state.objective_generation_std = {}
        state.objective_cumulative_std = {}
        state.evaluation_started_at_by_seq = {}
        state.evaluation_latency_samples_ms = []
        state.sampled_repr_by_seq = {}
        state.sampled_source_by_seq = {}
        state.sampled_hash_by_seq = {}
        state.sampled_pipeline_json_by_seq = {}
        state.sampled_repr_by_hash = {}
        state.sampled_pipeline_json_by_hash = {}
        state.pipeline_activity = []
        state.pipeline_activity_version += 1
        state.terminal_result_by_seq = {}
        state.model_update_history = []
        _set_model_explorer_view(
            state,
            mode="summary",
            title="Model explorer: summary",
            rows=[],
            jumpable_seqs=[],
            reset_breadcrumbs=True,
        )
        state.model_explorer_plane = None
        state.model_graph_generation = None
        state.model_graph_metric = None
        state.model_graph_paths = {}
        state.model_graph_summary = {}
        state.graph_mode = None
        state.graph_rows = []
        state.graph_space_nodes = []
        state.graph_space_edges = []
        state.show_graph = False
        state.evaluation_latency_p50_ms = None
        state.evaluation_latency_p95_ms = None
        state.evaluation_latency_p99_ms = None
        state.throughput_evals_per_s = None
        return

    if et == "generation_start":
        state.current_generation = event.generation
        state.generation_started = 0
        state.generation_evaluated = 0
        state.objective_generation_moments = {}
        state.objective_generation_mean = {}
        state.objective_generation_std = {}
        return

    if et == "pipeline_sampled":
        payload_data = event.payload if isinstance(event.payload, dict) else {}
        _store_pipeline_sampled(
            state,
            pipeline_hash=event.pipeline_hash,
            pipeline_repr=payload_data.get("pipeline_repr"),
            pipeline_json=payload_data.get("pipeline_json"),
            source=event.source,
            sample_seq=event.sample_seq,
        )
        return

    if et == "evaluation_start":
        state.current_generation = event.generation
        state.generation_started += 1
        if event.evaluation_seq is not None:
            state.evaluation_started_at_by_seq[int(event.evaluation_seq)] = (
                event.timestamp
            )
        short_repr = None
        repr_missing = True
        repr_missing_reason = "sampled_repr_missing"
        if event.sample_seq is not None:
            sampled_repr = state.sampled_repr_by_seq.get(int(event.sample_seq))
            if sampled_repr is not None:
                short_repr = sampled_repr[:80]
                repr_missing = False
                repr_missing_reason = ""
        if (
            short_repr is None
            and event.pipeline_hash
            and event.pipeline_hash in state.sampled_repr_by_hash
        ):
            full_repr = state.sampled_repr_by_hash[event.pipeline_hash]
            short_repr = full_repr[:80]
            repr_missing = False
            repr_missing_reason = ""

        state.pipeline_activity.append(
            PipelineActivityRow(
                evaluation_seq=int(event.evaluation_seq or 0),
                sample_seq=(
                    int(event.sample_seq) if event.sample_seq is not None else None
                ),
                generation=event.generation,
                pipeline_hash=event.pipeline_hash,
                source=event.source,
                status="STARTED",
                primary_score=None,
                short_repr=short_repr,
                repr_missing=repr_missing,
                repr_missing_reason=repr_missing_reason,
            )
        )
        state.pipeline_activity_version += 1
        _trim_pipeline_buffers(state)
        return

    if et == "evaluation_end":
        state.total_evaluated += 1
        state.generation_evaluated += 1
        _update_latency_metrics(state, event)

        metrics = event.metrics or {}
        numeric_metrics = _finite_metrics(metrics)
        primary_name = _primary_metric_name(state)
        primary_value = metrics.get(primary_name)

        if event.status == "SUCCESS":
            state.success_count += 1
            if numeric_metrics:
                _record_objective_statistics(state, metrics=numeric_metrics)
                _update_pareto_candidates(
                    state,
                    generation=int(event.generation or 0),
                    pipeline_hash=event.pipeline_hash,
                    evaluation_id=event.evaluation_id,
                    metrics=numeric_metrics,
                )
            if primary_value is not None:
                maximize = True if not state.maximize else bool(state.maximize[0])
                is_better = state.best_score is None or (
                    float(primary_value) > state.best_score
                    if maximize
                    else float(primary_value) < state.best_score
                )
                if is_better:
                    state.best_score = float(primary_value)
                    state.best_pipeline_hash = event.pipeline_hash
                    state.best_generation = event.generation

            if event.pipeline_hash and event.evaluation_id and numeric_metrics:
                candidate = CandidateSummary(
                    pipeline_hash=event.pipeline_hash,
                    evaluation_id=event.evaluation_id,
                    generation=int(event.generation or 0),
                    metrics=dict(numeric_metrics),
                )
                updated = [
                    c
                    for c in state.top_candidates
                    if c.pipeline_hash != event.pipeline_hash
                ]
                updated.append(candidate)
                maximize = True if not state.maximize else bool(state.maximize[0])
                updated.sort(
                    key=lambda c: c.metrics.get(
                        primary_name,
                        float("-inf") if maximize else float("inf"),
                    ),
                    reverse=maximize,
                )
                state.top_candidates = updated[:_TOP_CANDIDATES_MAX]
        else:
            state.error_count += 1
            status = event.status or "ERROR"
            state.error_buckets[status] = state.error_buckets.get(status, 0) + 1
            if event.error_message:
                state.latest_error = event.error_message

        if event.evaluation_seq is not None:
            _store_terminal_result_for_end(state, event)
            _update_activity_for_end(state, event)
        return

    if et == "error":
        if event.error_message:
            state.latest_error = event.error_message
        return


def _update_activity_for_end(state: RunViewState, event) -> None:  # noqa: ANN001
    seq = int(event.evaluation_seq or 0)
    for idx in range(len(state.pipeline_activity) - 1, -1, -1):
        row = state.pipeline_activity[idx]
        if int(row.evaluation_seq) != seq:
            continue
        row.status = event.status or "UNKNOWN"
        metrics = event.metrics or {}
        primary_name = _primary_metric_name(state)
        score = metrics.get(primary_name)
        row.primary_score = float(score) if isinstance(score, (int, float)) else None
        if (
            row.short_repr is None
            and row.sample_seq is not None
            and int(row.sample_seq) in state.sampled_repr_by_seq
        ):
            row.short_repr = state.sampled_repr_by_seq[int(row.sample_seq)][:80]
            row.repr_missing = False
            row.repr_missing_reason = ""
        if (
            row.short_repr is None
            and event.pipeline_hash
            and event.pipeline_hash in state.sampled_repr_by_hash
        ):
            row.short_repr = state.sampled_repr_by_hash[event.pipeline_hash][:80]
            row.repr_missing = False
            row.repr_missing_reason = ""
        state.pipeline_activity_version += 1
        return


def _store_terminal_result_for_end(state: RunViewState, event) -> None:  # noqa: ANN001
    seq = int(event.evaluation_seq or 0)
    payload = event.payload if isinstance(event.payload, dict) else {}

    objectives_raw = payload.get("objectives")
    objectives = (
        _finite_metrics(objectives_raw)
        if isinstance(objectives_raw, dict)
        else _finite_metrics(event.metrics or {})
    )
    observations = _clone_json_object(payload.get("observations"))
    warnings = _json_string_list(payload.get("warnings"))
    custom = _clone_json_object(payload.get("custom"))
    state.terminal_result_by_seq[seq] = PipelineTerminalResult(
        evaluation_seq=seq,
        status=str(event.status or "UNKNOWN"),
        objectives=objectives,
        observations=observations,
        error_type=_optional_str(payload.get("error_type")),
        error_message=(
            _optional_str(payload.get("error_message"))
            or _optional_str(event.error_message)
        ),
        error_traceback=_optional_str(payload.get("error_traceback")),
        warnings=tuple(warnings),
        crash_exit_code=_to_int(payload.get("crash_exit_code")),
        crash_signal=_optional_str(payload.get("crash_signal")),
        custom=(custom if custom else None),
    )
    _trim_pipeline_buffers(state)


def _trim_pipeline_buffers(state: RunViewState) -> None:
    if len(state.pipeline_activity) > _PIPELINE_RING_MAX:
        state.pipeline_activity[:] = state.pipeline_activity[-_PIPELINE_RING_MAX:]

    if len(state.terminal_result_by_seq) <= _PIPELINE_RING_MAX:
        return

    keep = {
        int(row.evaluation_seq)
        for row in state.pipeline_activity
        if int(row.evaluation_seq) > 0
    }
    if keep:
        state.terminal_result_by_seq = {
            int(seq): result
            for seq, result in state.terminal_result_by_seq.items()
            if int(seq) in keep
        }
        return

    ordered_seq = sorted(state.terminal_result_by_seq)
    keep_seq = set(ordered_seq[-_PIPELINE_RING_MAX:])
    state.terminal_result_by_seq = {
        int(seq): result
        for seq, result in state.terminal_result_by_seq.items()
        if int(seq) in keep_seq
    }


def _apply_command(state: RunViewState, message: CommandExecutionMessage) -> None:
    state.command_feedback = message.message

    if message.action == "invalid":
        return

    if message.action == "help":
        return

    if message.action == "stop":
        state.stop_requested = True
        return

    if message.action == "pipelines_toggle":
        state.show_pipelines = bool(message.metadata.get("enabled"))
        return

    if message.action == "top_toggle":
        state.show_leaderboard = bool(message.metadata.get("enabled"))
        return

    if message.action == "errors_toggle":
        state.show_errors = bool(message.metadata.get("enabled"))
        return

    if message.action == "model_toggle":
        state.show_model = bool(message.metadata.get("enabled"))
        return

    if message.action == "graph_toggle":
        state.show_graph = bool(message.metadata.get("enabled"))
        return

    if message.action == "model_generation_select":
        generation = message.metadata.get("generation")
        if generation == "current":
            state.model_generation = state.current_generation
            state.command_feedback = (
                "model generation=current"
                if state.current_generation is not None
                else "model generation unavailable"
            )
            return
        if isinstance(generation, int):
            state.model_generation = int(generation)
        return

    if message.action == "explorer_list":
        _apply_explorer_list(state, message)
        return

    if message.action == "explorer_base":
        _apply_explorer_base(state, message)
        return

    if message.action == "explorer_effective":
        _apply_explorer_effective(state, message)
        return

    if message.action == "explorer_show":
        _apply_explorer_show(state, message)
        return

    if message.action == "explorer_contexts":
        _apply_explorer_contexts(state, message)
        return

    if message.action == "explorer_target":
        _apply_explorer_target(state, message)
        return

    if message.action == "explorer_trace":
        _apply_explorer_trace(state, message)
        return

    if message.action == "explorer_diff":
        _apply_explorer_diff(state, message)
        return

    if message.action == "explorer_graph":
        _apply_explorer_graph(state, message)
        return

    if message.action == "explorer_select":
        _apply_explorer_select(state, message)
        return

    if message.action == "explorer_open":
        _apply_explorer_open(state, message)
        return

    if message.action == "explorer_detail_toggle":
        _apply_explorer_detail_toggle(state, message)
        return

    if message.action == "explorer_back":
        _apply_explorer_back(state)
        return

    if message.action == "inspect_clear":
        _clear_inspect_focus(state)
        return

    if message.action == "inspect":
        _apply_inspect_selector(state, message)


def _apply_inspect_selector(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    selector_type = str(message.metadata.get("selector_type", ""))
    selector_value = message.metadata.get("selector_value")

    _clear_inspect_focus(state)

    if selector_type == "seq" and isinstance(selector_value, int):
        target = _find_activity_by_seq(state, selector_value)
        if target is None:
            state.command_feedback = f"inspect seq:{selector_value} not found"
            return
        state.inspect_selector = f"seq:{selector_value}"
        state.inspect_focus_seq = int(selector_value)
        if target.pipeline_hash is not None:
            state.inspect_focus_hash = target.pipeline_hash
        if target.sample_seq is not None:
            _touch_sampled_pipeline_json(state, int(target.sample_seq))
        elif target.pipeline_hash is not None:
            _touch_sampled_pipeline_json(state, target.pipeline_hash)
        state.command_feedback = (
            f"inspect seq:{selector_value} -> {str(target.pipeline_hash or '?')[:12]}"
        )
        return

    if selector_type == "hash" and isinstance(selector_value, str):
        prefix = selector_value.strip().lower()
        matches = _find_hash_matches(state, prefix)
        if not matches:
            state.command_feedback = f"inspect hash:{prefix} not found"
            return
        if len(matches) > 1:
            top = ", ".join(matches[:3])
            state.command_feedback = f"inspect hash:{prefix} ambiguous: {top}"
            return
        target_hash = matches[0]
        target = _find_activity_by_hash(state, target_hash)
        state.inspect_selector = f"hash:{prefix}"
        state.inspect_focus_hash = target_hash
        _touch_sampled_pipeline_json(state, target_hash)
        if target is not None:
            state.inspect_focus_seq = int(target.evaluation_seq)
        state.command_feedback = f"inspect hash:{prefix} -> {target_hash[:12]}"
        return


def _clear_inspect_focus(state: RunViewState) -> None:
    state.inspect_selector = None
    state.inspect_focus_seq = None
    state.inspect_focus_hash = None


def _find_activity_by_seq(state: RunViewState, seq: int) -> PipelineActivityRow | None:
    for row in state.pipeline_activity:
        if int(row.evaluation_seq) == int(seq):
            return row
    return None


def _find_activity_by_hash(
    state: RunViewState, pipeline_hash: str
) -> PipelineActivityRow | None:
    for row in state.pipeline_activity:
        value = row.pipeline_hash
        if isinstance(value, str) and value == pipeline_hash:
            return row
    return None


def _find_hash_matches(state: RunViewState, prefix: str) -> list[str]:
    values: list[str] = []
    for row in state.pipeline_activity:
        value = row.pipeline_hash
        if not isinstance(value, str):
            continue
        if value.lower().startswith(prefix):
            values.append(value)
    unique_sorted = sorted(dict.fromkeys(values))
    return unique_sorted


def _copy_pipeline_json_cache(
    state: RunViewState,
) -> OrderedDict[str, dict[str, JsonValue]]:
    copied: OrderedDict[str, dict[str, JsonValue]] = OrderedDict()
    for key, value in state.sampled_pipeline_json_by_hash.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        copied[key] = value
    state.sampled_pipeline_json_by_hash = copied
    return copied


def _copy_pipeline_json_cache_by_seq(
    state: RunViewState,
) -> OrderedDict[int, dict[str, JsonValue]]:
    copied: OrderedDict[int, dict[str, JsonValue]] = OrderedDict()
    for key, value in state.sampled_pipeline_json_by_seq.items():
        if not isinstance(key, int) or not isinstance(value, dict):
            continue
        copied[int(key)] = value
    state.sampled_pipeline_json_by_seq = copied
    return copied


def _touch_sampled_pipeline_json(state: RunViewState, pipeline_hash: object) -> None:
    if isinstance(pipeline_hash, int):
        if pipeline_hash not in state.sampled_pipeline_json_by_seq:
            return
        cache = _copy_pipeline_json_cache_by_seq(state)
        value = cache.pop(int(pipeline_hash))
        cache[int(pipeline_hash)] = value
        return
    if isinstance(pipeline_hash, str):
        if pipeline_hash not in state.sampled_pipeline_json_by_hash:
            return
        cache = _copy_pipeline_json_cache(state)
        value = cache.pop(pipeline_hash)
        cache[pipeline_hash] = value


def _store_pipeline_sampled(
    state: RunViewState,
    *,
    pipeline_hash: object,
    pipeline_repr: object,
    pipeline_json: object,
    source: object,
    sample_seq: object,
) -> None:
    sample_seq_int = int(sample_seq) if isinstance(sample_seq, int) else None
    source_text = source if isinstance(source, str) else None

    if sample_seq_int is not None and isinstance(pipeline_repr, str):
        state.sampled_repr_by_seq[sample_seq_int] = pipeline_repr
    if sample_seq_int is not None and source_text is not None:
        state.sampled_source_by_seq[sample_seq_int] = source_text
    if sample_seq_int is not None and isinstance(pipeline_hash, str):
        state.sampled_hash_by_seq[sample_seq_int] = pipeline_hash
    if sample_seq_int is not None and isinstance(pipeline_json, dict):
        seq_cache = _copy_pipeline_json_cache_by_seq(state)
        seq_cache.pop(sample_seq_int, None)
        seq_cache[sample_seq_int] = _clone_json_object(pipeline_json)
        while len(seq_cache) > _SAMPLED_PIPELINE_JSON_CACHE_MAX:
            oldest_seq, _ = seq_cache.popitem(last=False)
            state.sampled_repr_by_seq.pop(oldest_seq, None)
            state.sampled_source_by_seq.pop(oldest_seq, None)
            state.sampled_hash_by_seq.pop(oldest_seq, None)

    if isinstance(pipeline_hash, str) and isinstance(pipeline_repr, str):
        state.sampled_repr_by_hash[pipeline_hash] = pipeline_repr
        if isinstance(pipeline_json, dict):
            hash_cache = _copy_pipeline_json_cache(state)
            hash_cache.pop(pipeline_hash, None)
            hash_cache[pipeline_hash] = _clone_json_object(pipeline_json)
            while len(hash_cache) > _SAMPLED_PIPELINE_JSON_CACHE_MAX:
                hash_cache.popitem(last=False)


def _apply_system(state: RunViewState, message: SystemMessage) -> None:
    if message.kind == "set_population_size":
        value = message.payload.get("population_size")
        state.generation_population = int(value) if isinstance(value, int) else None
        return

    if message.kind == "stop_request":
        state.stop_requested = True
        return

    if message.kind == "pipeline_sampled":
        _store_pipeline_sampled(
            state,
            pipeline_hash=message.payload.get("pipeline_hash"),
            pipeline_repr=message.payload.get("pipeline_repr"),
            pipeline_json=message.payload.get("pipeline_json"),
            source=message.payload.get("source"),
            sample_seq=message.payload.get("sample_seq"),
        )
        return

    if message.kind == "search_space_graph":
        nodes = message.payload.get("nodes")
        edges = message.payload.get("edges")
        if isinstance(nodes, list):
            state.graph_space_nodes = [
                _clone_json_object(raw) for raw in nodes if isinstance(raw, dict)
            ]
        if isinstance(edges, list):
            state.graph_space_edges = [
                _clone_json_object(raw) for raw in edges if isinstance(raw, dict)
            ]
        return

    if message.kind == "model_update_batch":
        payload = message.payload
        generation = _to_int(payload.get("generation"))
        captured_at = payload.get("timestamp")
        if generation is None or not isinstance(captured_at, str):
            return

        counts = _parse_distribution_counts(payload.get("parameter_counts"))
        categorical_count = int(counts["categorical"])
        boolean_count = int(counts["boolean"])
        numeric_count = int(counts["numeric"])

        top_rows_raw = payload.get("top_target_deltas")
        if not isinstance(top_rows_raw, list):
            top_rows_raw = payload.get("top_context_deltas")
        top_rows: list[ModelDeltaRow] = []
        if isinstance(top_rows_raw, list):
            for row in top_rows_raw[:5]:
                if not isinstance(row, dict):
                    continue
                target = row.get("target")
                if not isinstance(target, str):
                    target = row.get("context_key")
                if not isinstance(target, str):
                    continue
                top_rows.append(
                    ModelDeltaRow(
                        pipeline_hash=target,
                        generation=generation,
                        score=_to_float(row.get("abs_delta")),
                        target=target,
                        signed_delta=_to_float(row.get("signed_delta")),
                        updates=_to_int(row.get("updates")),
                    )
                )

        update_rows_raw = payload.get("updates")
        if isinstance(update_rows_raw, list):
            state.model_update_history = list(state.model_update_history)
            for raw in update_rows_raw:
                parsed = _parse_model_update_history_row(raw)
                if parsed is None:
                    continue
                state.model_update_history.append(parsed)
            if len(state.model_update_history) > _MODEL_UPDATE_HISTORY_MAX:
                state.model_update_history[:] = state.model_update_history[
                    -_MODEL_UPDATE_HISTORY_MAX:
                ]

        snapshot = ModelSnapshotRow(
            generation=generation,
            captured_at=captured_at,
            categorical_count=categorical_count,
            boolean_count=boolean_count,
            numeric_count=numeric_count,
            top_deltas=top_rows,
            pipe_node_count=int(counts["pipe_node"]),
            pipe_transition_count=int(counts["pipe_transition"]),
            numeric_clamp_count=int(counts["numeric_clamp"]),
            updates_total=_to_int(payload.get("updates_total")),
            abs_delta_total=_sum_abs_delta(payload.get("abs_delta_by_method")),
            abs_delta_by_method=_float_mapping(payload.get("abs_delta_by_method")),
        )
        state.model_snapshots = list(state.model_snapshots)
        state.model_snapshots.append(snapshot)
        if len(state.model_snapshots) > 200:
            state.model_snapshots[:] = state.model_snapshots[-200:]
        return


def _metadata_rows(
    message: CommandExecutionMessage, *, key: str
) -> list[dict[str, JsonValue]]:
    rows_raw = message.metadata.get(key)
    rows: list[dict[str, JsonValue]] = []
    if not isinstance(rows_raw, list):
        return rows
    for raw in rows_raw:
        if not isinstance(raw, dict):
            continue
        rows.append(_clone_json_object(raw))
    return rows


def _apply_explorer_base(state: RunViewState, message: CommandExecutionMessage) -> None:
    if message.status != "ok":
        return
    generation = message.metadata.get("generation")
    if not isinstance(generation, int):
        state.command_feedback = "explorer base generation unavailable"
        return
    rows = _metadata_rows(message, key="target_rows")
    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="base_current",
        title=f"Model explorer: base current gen={generation}",
        rows=rows,
        jumpable_seqs=[None for _ in rows],
        selected_index=1 if rows else None,
    )
    state.model_generation = int(generation)
    state.model_explorer_plane = "base"
    state.show_model = True


def _apply_explorer_effective(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    if message.status != "ok":
        return
    generation = message.metadata.get("generation")
    if not isinstance(generation, int):
        state.command_feedback = "explorer effective generation unavailable"
        return
    rows = _metadata_rows(message, key="target_rows")
    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="effective_current",
        title=f"Model explorer: effective current gen={generation}",
        rows=rows,
        jumpable_seqs=[None for _ in rows],
        selected_index=1 if rows else None,
    )
    state.model_generation = int(generation)
    state.model_explorer_plane = "effective"
    state.show_model = True


def _apply_explorer_list(state: RunViewState, message: CommandExecutionMessage) -> None:
    limit = _normalize_model_explorer_limit(message.metadata.get("limit"))
    snapshots = sorted(
        state.model_snapshots, key=lambda row: int(row.generation), reverse=True
    )
    rows: list[dict[str, JsonValue]] = []
    for snapshot in snapshots[:limit]:
        top_target = (
            snapshot.top_deltas[0].target
            if snapshot.top_deltas and snapshot.top_deltas[0].target is not None
            else None
        )
        rows.append(
            {
                "generation": int(snapshot.generation),
                "captured_at": snapshot.captured_at,
                "updates_total": snapshot.updates_total,
                "abs_delta_total": snapshot.abs_delta_total,
                "top_target": top_target,
            }
        )

    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="list",
        title=f"Model explorer: generations (limit={limit})",
        rows=rows,
        jumpable_seqs=[None for _ in rows],
        selected_index=1 if rows else None,
    )
    state.show_model = True
    state.model_explorer_plane = None
    state.command_feedback = f"explorer list rows={len(rows)}"


def _apply_explorer_show(state: RunViewState, message: CommandExecutionMessage) -> None:
    generation = _resolve_model_generation_selector(
        state, message.metadata.get("generation")
    )
    if generation is None:
        state.command_feedback = "explorer show generation unavailable"
        return

    snapshot = _find_snapshot_by_generation(state, generation)
    if snapshot is None:
        state.command_feedback = f"explorer show generation={generation} unavailable"
        return

    rows: list[dict[str, JsonValue]] = []
    for delta in snapshot.top_deltas:
        rows.append(
            {
                "generation": int(generation),
                "target": delta.target or delta.pipeline_hash,
                "abs_delta": delta.score,
                "signed_delta": delta.signed_delta,
                "updates": delta.updates,
            }
        )

    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="show",
        title=f"Model explorer: generation {generation}",
        rows=rows,
        jumpable_seqs=[None for _ in rows],
        selected_index=1 if rows else None,
    )
    state.model_generation = int(generation)
    state.model_explorer_plane = None
    state.show_model = True
    state.command_feedback = (
        f"explorer show generation={generation} top_targets={len(rows)}"
    )


def _apply_explorer_contexts(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    generation = _resolve_model_generation_selector(
        state, message.metadata.get("generation")
    )
    if generation is None:
        state.command_feedback = "explorer contexts generation unavailable"
        return
    method = message.metadata.get("method")
    method_filter = method if isinstance(method, str) else None
    min_abs_raw = message.metadata.get("min_abs")
    min_abs = float(min_abs_raw) if isinstance(min_abs_raw, (int, float)) else None
    limit = _normalize_model_explorer_limit(message.metadata.get("limit"))

    aggregated: dict[tuple[str, str], dict[str, JsonValue]] = {}
    for row in state.model_update_history:
        if int(row.generation) != int(generation):
            continue
        if method_filter is not None and row.method != method_filter:
            continue
        abs_delta = row.abs_delta
        if abs_delta is None:
            continue
        if min_abs is not None and abs_delta < min_abs:
            continue
        key = (row.target, row.method)
        current = aggregated.setdefault(
            key,
            {
                "target": row.target,
                "method": row.method,
                "abs_delta": 0.0,
                "signed_delta": 0.0,
                "updates": 0,
                "evaluation_seq": None,
            },
        )
        current["abs_delta"] = float(current["abs_delta"]) + float(abs_delta)
        current["signed_delta"] = float(current["signed_delta"]) + float(
            row.signed_delta or 0.0
        )
        current["updates"] = int(current["updates"]) + 1
        if row.evaluation_seq is not None:
            current["evaluation_seq"] = int(row.evaluation_seq)

    ranked = sorted(
        aggregated.values(),
        key=lambda item: (
            -float(item.get("abs_delta", 0.0)),
            str(item.get("target", "")),
        ),
    )
    rows = ranked[:limit]
    jumpable_seqs = [
        (
            int(item["evaluation_seq"])
            if isinstance(item.get("evaluation_seq"), int)
            else None
        )
        for item in rows
    ]
    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="contexts",
        title=(
            f"Model explorer: targets gen={generation}"
            + ("" if method_filter is None else f" method={method_filter}")
        ),
        rows=[_clone_json_object(item) for item in rows],
        jumpable_seqs=jumpable_seqs,
        selected_index=1 if rows else None,
    )
    state.model_generation = int(generation)
    state.model_explorer_plane = None
    state.show_model = True
    state.command_feedback = (
        f"explorer targets generation={generation} rows={len(rows)}"
    )


def _apply_explorer_target(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    if message.status != "ok":
        return
    target = message.metadata.get("target")
    if not isinstance(target, str) or not target.strip():
        state.command_feedback = (
            "explorer target target=<target> requires non-empty key"
        )
        return
    detail_rows = _metadata_rows(message, key="detail_rows")
    plane = message.metadata.get("plane")
    generation_from_metadata = message.metadata.get("generation")
    if (
        detail_rows
        and isinstance(plane, str)
        and plane in {"base", "effective"}
        and isinstance(generation_from_metadata, int)
    ):
        _push_model_explorer_breadcrumb(state)
        _set_model_explorer_view(
            state,
            mode="target_detail_current_plane",
            title=(
                f"Model explorer: {plane} target {target} "
                f"gen={generation_from_metadata}"
            ),
            rows=detail_rows,
            jumpable_seqs=[None for _ in detail_rows],
            selected_index=2 if len(detail_rows) > 1 else 1,
        )
        state.model_generation = int(generation_from_metadata)
        state.model_explorer_plane = plane
        state.show_model = True
        return
    generation = _resolve_model_generation_selector(
        state, message.metadata.get("generation")
    )
    if generation is None:
        state.command_feedback = "explorer target generation unavailable"
        return

    generation_rows = [
        row
        for row in state.model_update_history
        if int(row.generation) == int(generation) and row.target == target
    ]
    if not generation_rows:
        state.command_feedback = (
            f"explorer target target={target} generation={generation} unavailable"
        )
        return

    categorical_rows = [
        row for row in generation_rows if row.method in _CATEGORICAL_METHODS
    ]
    if not categorical_rows:
        family = generation_rows[-1].method
        state.command_feedback = (
            "explorer target target="
            f"{target} generation={generation} unsupported family={family}"
        )
        return

    latest = categorical_rows[-1]
    n_options = _resolve_option_count_from_rows(categorical_rows)
    if n_options is None:
        state.command_feedback = (
            "explorer target target="
            f"{target} generation={generation} missing n_options metadata"
        )
        return

    after_weights = _float_sequence(latest.after.get("weights"))
    before_weights = _float_sequence(latest.before.get("weights"))
    delta_weights = _float_sequence(latest.delta.get("weights"))
    after_weights_raw = latest.after.get("weights")
    before_weights_raw = latest.before.get("weights")
    delta_weights_raw = latest.delta.get("weights")

    rows: list[dict[str, JsonValue]] = [
        {
            "kind": "meta",
            "target": target,
            "family": "categorical",
            "n_options": int(n_options),
            "generation": int(generation),
        }
    ]
    missing_vectors = after_weights_raw is None
    malformed_reason: str | None = None
    if missing_vectors and (
        before_weights_raw is not None or delta_weights_raw is not None
    ):
        malformed_reason = (
            "after.weights missing while before/delta vectors are present."
        )
    if not missing_vectors and after_weights is None:
        malformed_reason = "after.weights must be a numeric vector."
    elif after_weights is not None and len(after_weights) != int(n_options):
        malformed_reason = (
            "after.weights length mismatch: "
            f"expected={int(n_options)} got={len(after_weights)}."
        )
    elif before_weights_raw is not None and before_weights is None:
        malformed_reason = "before.weights must be a numeric vector when present."
    elif before_weights is not None and len(before_weights) != int(n_options):
        malformed_reason = (
            "before.weights length mismatch: "
            f"expected={int(n_options)} got={len(before_weights)}."
        )
    elif delta_weights_raw is not None and delta_weights is None:
        malformed_reason = "delta.weights must be a numeric vector when present."
    elif delta_weights is not None and len(delta_weights) != int(n_options):
        malformed_reason = (
            "delta.weights length mismatch: "
            f"expected={int(n_options)} got={len(delta_weights)}."
        )

    if missing_vectors or malformed_reason is not None:
        message: str
        feedback: str
        if missing_vectors and malformed_reason is None:
            message = (
                "Categorical option vectors unavailable under compact capture. "
                "Use HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL=full for nested option probabilities."
            )
            feedback = (
                "explorer target target="
                f"{target} generation={generation} requires full capture for option vectors"
            )
        else:
            message = (
                "Categorical option vectors malformed in model update payload. "
                f"{malformed_reason or 'Invalid vector payload.'}"
            )
            feedback = (
                "explorer target target="
                f"{target} generation={generation} contains malformed option vectors"
            )
        rows.append(
            {
                "kind": "info",
                "target": target,
                "family": "categorical",
                "generation": int(generation),
                "message": message,
            }
        )
        _push_model_explorer_breadcrumb(state)
        _set_model_explorer_view(
            state,
            mode="target_detail",
            title=f"Model explorer: target {target} gen={generation}",
            rows=rows,
            jumpable_seqs=[None for _ in rows],
            selected_index=1,
        )
        state.show_model = True
        state.model_generation = int(generation)
        state.model_explorer_plane = None
        state.command_feedback = feedback
        return

    probabilities = _weights_to_probabilities(after_weights)
    before_probabilities = (
        _weights_to_probabilities(before_weights)
        if before_weights is not None
        else None
    )
    surface_labels, catalog_diagnostics = _surface_option_labels(
        rows=categorical_rows,
        n_options=int(n_options),
    )
    trace_labels = _trace_option_labels(rows=categorical_rows)
    if catalog_diagnostics:
        rows[0]["catalog_diagnostics"] = list(catalog_diagnostics)

    for option_idx in range(int(n_options)):
        label = f"idx:{option_idx}"
        label_source = "unknown"
        surface_label = surface_labels.get(option_idx)
        trace_label = trace_labels.get(option_idx)
        if surface_label is not None:
            label = surface_label
            label_source = "surface"
        elif trace_label is not None:
            label = trace_label
            label_source = "trace"

        option_row: dict[str, JsonValue] = {
            "kind": "option",
            "target": target,
            "family": "categorical",
            "generation": int(generation),
            "option_idx": int(option_idx),
            "label": label,
            "label_source": label_source,
            "weight": float(after_weights[option_idx]),
            "probability": float(probabilities[option_idx]),
        }
        if delta_weights is not None:
            option_row["delta_weight"] = float(delta_weights[option_idx])
        if before_probabilities is not None:
            option_row["delta_probability"] = float(
                probabilities[option_idx] - before_probabilities[option_idx]
            )
        rows.append(option_row)

    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="target_detail",
        title=f"Model explorer: target {target} gen={generation}",
        rows=rows,
        jumpable_seqs=[None for _ in rows],
        selected_index=2 if len(rows) > 1 else 1,
    )
    state.model_generation = int(generation)
    state.model_explorer_plane = None
    state.show_model = True
    state.command_feedback = (
        "explorer target target="
        f"{target} generation={generation} options={n_options}"
    )


def _apply_explorer_trace(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    target = message.metadata.get("target")
    if not isinstance(target, str) or not target.strip():
        state.command_feedback = "explorer trace target=<target> requires non-empty key"
        return
    from_generation = _resolve_optional_generation_selector(
        state, message.metadata.get("from_generation")
    )
    to_generation = _resolve_optional_generation_selector(
        state, message.metadata.get("to_generation")
    )
    if (
        from_generation is not None
        and to_generation is not None
        and int(from_generation) > int(to_generation)
    ):
        state.command_feedback = "explorer trace requires from <= to"
        return
    limit = _normalize_model_explorer_limit(message.metadata.get("limit"))

    indexed = list(enumerate(state.model_update_history))
    filtered: list[tuple[int, ModelUpdateHistoryRow]] = []
    for idx, row in indexed:
        if row.target != target:
            continue
        if from_generation is not None and row.generation < int(from_generation):
            continue
        if to_generation is not None and row.generation > int(to_generation):
            continue
        filtered.append((idx, row))
    filtered.sort(key=lambda item: (int(item[1].generation), int(item[0])))
    if len(filtered) > limit:
        filtered = filtered[-limit:]

    rows: list[dict[str, JsonValue]] = []
    jumpable_seqs: list[int | None] = []
    for _, row in filtered:
        payload: dict[str, JsonValue] = {
            "generation": int(row.generation),
            "method": row.method,
            "abs_delta": row.abs_delta,
            "signed_delta": row.signed_delta,
            "reward": float(row.reward),
            "evaluation_seq": _history_row_evaluation_seq(row),
            "pipeline_hash": _history_row_pipeline_hash(row),
            "source": row.source,
            "delta": _clone_json_object(row.delta),
            "before": _clone_json_object(row.before),
            "after": _clone_json_object(row.after),
        }
        rows.append(payload)
        jumpable_seqs.append(_history_row_evaluation_seq(row))

    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="trace",
        title=f"Model explorer: trace {target}",
        rows=rows,
        jumpable_seqs=jumpable_seqs,
        selected_index=1 if rows else None,
    )
    state.show_model = True
    state.model_explorer_plane = None
    state.command_feedback = f"explorer trace {target} rows={len(rows)}"


def _apply_explorer_diff(state: RunViewState, message: CommandExecutionMessage) -> None:
    gen_a = message.metadata.get("gen_a")
    gen_b = message.metadata.get("gen_b")
    if not isinstance(gen_a, int) or not isinstance(gen_b, int):
        state.command_feedback = "explorer diff requires integer generations"
        return
    limit = _normalize_model_explorer_limit(message.metadata.get("limit"))
    by_target_a = _abs_delta_by_target_for_generation(state, int(gen_a))
    by_target_b = _abs_delta_by_target_for_generation(state, int(gen_b))
    targets = sorted(set(by_target_a) | set(by_target_b))
    rows: list[dict[str, JsonValue]] = []
    for target in targets:
        left = float(by_target_a.get(target, 0.0))
        right = float(by_target_b.get(target, 0.0))
        diff = right - left
        rows.append(
            {
                "target": target,
                "gen_a": int(gen_a),
                "gen_b": int(gen_b),
                f"abs_delta_gen_{gen_a}": left,
                f"abs_delta_gen_{gen_b}": right,
                "signed_diff": diff,
                "abs_diff": abs(diff),
            }
        )
    rows.sort(
        key=lambda item: (
            -float(item.get("abs_diff", 0.0)),
            str(item.get("target", "")),
        )
    )
    rows = rows[:limit]
    _push_model_explorer_breadcrumb(state)
    _set_model_explorer_view(
        state,
        mode="diff",
        title=f"Model explorer: diff {gen_a} -> {gen_b}",
        rows=rows,
        jumpable_seqs=[None for _ in rows],
        selected_index=1 if rows else None,
    )
    state.show_model = True
    state.model_explorer_plane = None
    state.command_feedback = f"explorer diff {gen_a} {gen_b} rows={len(rows)}"


def _apply_explorer_select(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    row_index = message.metadata.get("row_index")
    if not isinstance(row_index, int) or row_index <= 0:
        state.command_feedback = (
            "explorer select <row_index> expects a positive integer"
        )
        return
    if not state.model_explorer_rows:
        state.command_feedback = "explorer select unavailable (no rows)"
        return
    selected_index = _normalize_model_explorer_selected_index(
        selected_index=int(row_index),
        row_count=len(state.model_explorer_rows),
    )
    if selected_index is None:
        state.command_feedback = f"explorer select {row_index} out of range (rows={len(state.model_explorer_rows)})"
        return
    state.model_explorer_selected_index = selected_index
    state.command_feedback = f"explorer select {selected_index}"


def _apply_explorer_graph(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    if message.status != "ok":
        return

    generation = message.metadata.get("generation")
    if not isinstance(generation, int):
        state.command_feedback = "explorer graph generation unavailable"
        return

    metric = message.metadata.get("metric")
    metric_value = str(metric) if isinstance(metric, str) else "empirical"
    graph_mode = message.metadata.get("graph_mode")
    graph_mode_value = str(graph_mode) if isinstance(graph_mode, str) else "overlay"
    rows_raw = message.metadata.get("graph_rows")
    rows: list[dict[str, JsonValue]] = []
    if isinstance(rows_raw, list):
        for raw in rows_raw:
            if not isinstance(raw, dict):
                continue
            rows.append(_clone_json_object(raw))

    summary_raw = message.metadata.get("graph_summary")
    summary = _clone_json_object(summary_raw if isinstance(summary_raw, dict) else {})
    paths_raw = message.metadata.get("graph_paths")
    paths: dict[str, str] = {}
    if isinstance(paths_raw, dict):
        for key, value in paths_raw.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            paths[key] = value

    state.graph_mode = graph_mode_value
    state.graph_rows = rows
    state.model_graph_generation = int(generation)
    state.model_graph_metric = metric_value
    state.model_graph_paths = dict(paths)
    state.model_graph_summary = summary
    state.show_graph = True
    state.command_feedback = (
        "explorer graph generation="
        f"{generation} mode={graph_mode_value} rows={len(rows)} metric={metric_value}"
    )


def _apply_explorer_open(state: RunViewState, message: CommandExecutionMessage) -> None:
    row_index = message.metadata.get("row_index")
    selected_index = (
        int(row_index)
        if isinstance(row_index, int)
        else state.model_explorer_selected_index
    )
    if not state.model_explorer_rows:
        state.command_feedback = "explorer open unavailable (no rows)"
        return
    normalized_index = _normalize_model_explorer_selected_index(
        selected_index=selected_index,
        row_count=len(state.model_explorer_rows),
    )
    if normalized_index is None:
        state.command_feedback = (
            "explorer open requires a selected row. Use `explorer select <row_index>`."
        )
        return
    state.model_explorer_selected_index = normalized_index

    row = state.model_explorer_rows[normalized_index - 1]
    mode = state.model_explorer_mode
    if mode == "list":
        generation = row.get("generation")
        if not isinstance(generation, int):
            state.command_feedback = (
                f"explorer open {normalized_index} missing generation"
            )
            return
        _apply_explorer_show(
            state,
            _derived_explorer_command(
                metadata={"generation": int(generation)},
            ),
        )
        return

    if mode in {"base_current", "effective_current"}:
        target = row.get("target")
        family = row.get("family")
        generation = row.get("generation")
        plane = row.get("plane")
        if not isinstance(target, str) or not target:
            state.command_feedback = f"explorer open {normalized_index} missing target"
            return
        if family != "categorical":
            state.command_feedback = (
                f"explorer open {normalized_index} unsupported family={family}"
            )
            return
        if not isinstance(generation, int):
            generation = state.model_generation
        if not isinstance(generation, int):
            state.command_feedback = (
                f"explorer open {normalized_index} missing generation"
            )
            return
        if not isinstance(plane, str) or plane not in {"base", "effective"}:
            plane = state.model_explorer_plane
        if not isinstance(plane, str) or plane not in {"base", "effective"}:
            state.command_feedback = f"explorer open {normalized_index} missing plane"
            return
        weights = _float_sequence(row.get("weights"))
        if not weights:
            state.command_feedback = (
                f"explorer open {normalized_index} missing categorical weights"
            )
            return
        probabilities = _weights_to_probabilities(weights)
        detail_rows: list[dict[str, JsonValue]] = [
            {
                "kind": "meta",
                "target": target,
                "family": "categorical",
                "n_options": int(len(weights)),
                "generation": int(generation),
                "plane": plane,
            }
        ]
        for option_idx, weight in enumerate(weights):
            detail_rows.append(
                {
                    "kind": "option",
                    "target": target,
                    "family": "categorical",
                    "generation": int(generation),
                    "plane": plane,
                    "option_idx": int(option_idx),
                    "label": f"idx:{option_idx}",
                    "label_source": "unknown",
                    "weight": float(weight),
                    "probability": float(probabilities[option_idx]),
                }
            )
        _apply_explorer_target(
            state,
            _derived_explorer_command(
                metadata={
                    "target": target,
                    "plane": plane,
                    "generation": int(generation),
                    "detail_rows": detail_rows,
                },
            ),
        )
        return

    if mode in {"show", "contexts"}:
        target = row.get("target")
        if not isinstance(target, str) or not target:
            state.command_feedback = f"explorer open {normalized_index} missing target"
            return
        generation = row.get("generation")
        if not isinstance(generation, int):
            generation = state.model_generation
        method = row.get("method") if mode == "contexts" else None
        if (isinstance(method, str) and method in _CATEGORICAL_METHODS) or (
            method is None
            and isinstance(generation, int)
            and _target_has_categorical_family(
                state,
                target=target,
                generation=int(generation),
            )
        ):
            _apply_explorer_target(
                state,
                _derived_explorer_command(
                    metadata={
                        "target": target,
                        "generation": generation,
                    },
                ),
            )
            return
        from_generation = None
        to_generation = None
        if mode == "show":
            if isinstance(generation, int):
                from_generation = int(generation)
                to_generation = int(generation)
        _apply_explorer_trace(
            state,
            _derived_explorer_command(
                metadata={
                    "target": target,
                    "from_generation": from_generation,
                    "to_generation": to_generation,
                    "limit": None,
                },
            ),
        )
        return

    if mode == "trace":
        seq = row.get("evaluation_seq")
        if not isinstance(seq, int):
            state.command_feedback = (
                f"explorer open {normalized_index} has no linked evaluation sequence"
            )
            return
        target = _find_activity_by_seq(state, int(seq))
        if target is None:
            state.command_feedback = (
                f"explorer open {normalized_index} seq:{seq} not found"
            )
            return
        state.inspect_selector = f"seq:{int(seq)}"
        state.inspect_focus_seq = int(seq)
        state.inspect_focus_hash = target.pipeline_hash
        if target.sample_seq is not None:
            _touch_sampled_pipeline_json(state, int(target.sample_seq))
        else:
            _touch_sampled_pipeline_json(state, target.pipeline_hash)
        state.command_feedback = (
            f"explorer open {normalized_index} -> inspect seq:{seq} "
            f"({str(target.pipeline_hash or '?')[:12]})"
        )
        return

    if mode == "target_detail":
        target = row.get("target")
        generation = row.get("generation")
        if not isinstance(target, str) or not target:
            state.command_feedback = f"explorer open {normalized_index} missing target"
            return
        from_generation = int(generation) if isinstance(generation, int) else None
        to_generation = int(generation) if isinstance(generation, int) else None
        _apply_explorer_trace(
            state,
            _derived_explorer_command(
                metadata={
                    "target": target,
                    "from_generation": from_generation,
                    "to_generation": to_generation,
                    "limit": None,
                },
            ),
        )
        return

    if mode == "diff":
        target = row.get("target")
        gen_a = row.get("gen_a")
        gen_b = row.get("gen_b")
        if (
            not isinstance(target, str)
            or not target
            or not isinstance(gen_a, int)
            or not isinstance(gen_b, int)
        ):
            state.command_feedback = (
                f"explorer open {normalized_index} missing target/from/to metadata"
            )
            return
        _apply_explorer_trace(
            state,
            _derived_explorer_command(
                metadata={
                    "target": target,
                    "from_generation": int(gen_a),
                    "to_generation": int(gen_b),
                    "limit": None,
                },
            ),
        )
        return

    state.command_feedback = f"explorer open {normalized_index} unavailable in mode={state.model_explorer_mode}"


def _apply_explorer_detail_toggle(
    state: RunViewState, message: CommandExecutionMessage
) -> None:
    enabled = bool(message.metadata.get("enabled"))
    state.model_explorer_detail_enabled = enabled
    state.command_feedback = f"explorer detail={'on' if enabled else 'off'}"


def _apply_explorer_back(state: RunViewState) -> None:
    if not state.model_explorer_breadcrumbs:
        state.command_feedback = "explorer back unavailable"
        return
    state.model_explorer_breadcrumbs = list(state.model_explorer_breadcrumbs)
    previous = state.model_explorer_breadcrumbs.pop()
    _set_model_explorer_view(
        state,
        mode=previous.mode,
        title=previous.title,
        rows=previous.rows,
        jumpable_seqs=previous.jumpable_seqs,
        selected_index=previous.selected_index,
    )
    state.model_explorer_plane = _infer_plane_from_view(
        mode=previous.mode,
        rows=previous.rows,
    )
    state.command_feedback = f"explorer back -> {previous.mode}"


def _derived_explorer_command(
    *,
    metadata: dict[str, JsonValue],
) -> CommandExecutionMessage:
    return CommandExecutionMessage(
        raw_command="<derived>",
        command_id="<derived>",
        phase="result",
        timestamp=datetime.now(UTC).isoformat(),
        status="ok",
        action="<derived>",
        message="<derived>",
        metadata=metadata,
    )


def _resolve_model_generation_selector(
    state: RunViewState, value: object
) -> int | None:
    if isinstance(value, int):
        return int(value)

    if isinstance(value, str) and value == "current":
        if state.model_generation is not None:
            return int(state.model_generation)
        if state.current_generation is not None:
            return int(state.current_generation)
        if state.model_snapshots:
            return int(state.model_snapshots[-1].generation)
        return None

    if value is None:
        if state.model_generation is not None:
            return int(state.model_generation)
        if state.model_snapshots:
            return int(state.model_snapshots[-1].generation)
    return None


def _resolve_optional_generation_selector(
    state: RunViewState, value: object
) -> int | None:
    if value is None:
        return None
    return _resolve_model_generation_selector(state, value)


def _find_snapshot_by_generation(
    state: RunViewState, generation: int
) -> ModelSnapshotRow | None:
    for row in reversed(state.model_snapshots):
        if int(row.generation) == int(generation):
            return row
    return None


def _normalize_model_explorer_limit(value: object) -> int:
    if isinstance(value, int) and value > 0:
        return min(int(value), _MODEL_EXPLORER_ROW_LIMIT_MAX)
    return _MODEL_EXPLORER_ROW_LIMIT_DEFAULT


def _normalize_model_explorer_selected_index(
    *, selected_index: int | None, row_count: int
) -> int | None:
    if row_count <= 0:
        return None
    if selected_index is None:
        return 1
    if int(selected_index) <= 0 or int(selected_index) > row_count:
        return None
    return int(selected_index)


def _set_model_explorer_view(
    state: RunViewState,
    *,
    mode: str,
    title: str,
    rows: list[dict[str, JsonValue]],
    jumpable_seqs: list[int | None],
    selected_index: int | None = None,
    reset_breadcrumbs: bool = False,
) -> None:
    state.model_explorer_mode = mode
    state.model_explorer_title = title
    state.model_explorer_rows = [_clone_json_object(row) for row in rows]
    state.model_explorer_jumpable_seqs = [
        (int(seq) if isinstance(seq, int) else None) for seq in jumpable_seqs
    ]
    state.model_explorer_selected_index = _normalize_model_explorer_selected_index(
        selected_index=selected_index,
        row_count=len(state.model_explorer_rows),
    )
    if reset_breadcrumbs:
        state.model_explorer_breadcrumbs = []


def _push_model_explorer_breadcrumb(state: RunViewState) -> None:
    state.model_explorer_breadcrumbs = list(state.model_explorer_breadcrumbs)
    compact_rows = _compact_model_explorer_rows(
        mode=state.model_explorer_mode,
        rows=state.model_explorer_rows,
    )
    view = ModelExplorerView(
        mode=str(state.model_explorer_mode),
        title=str(state.model_explorer_title),
        rows=compact_rows,
        jumpable_seqs=[
            (int(seq) if isinstance(seq, int) else None)
            for seq in state.model_explorer_jumpable_seqs
        ],
        selected_index=(
            int(state.model_explorer_selected_index)
            if isinstance(state.model_explorer_selected_index, int)
            else None
        ),
    )
    state.model_explorer_breadcrumbs.append(view)
    if len(state.model_explorer_breadcrumbs) > 32:
        state.model_explorer_breadcrumbs[:] = state.model_explorer_breadcrumbs[-32:]


def _compact_model_explorer_rows(
    *, mode: str, rows: list[dict[str, JsonValue]]
) -> list[dict[str, JsonValue]]:
    if mode != "trace":
        return [_clone_json_object(row) for row in rows]

    compacted: list[dict[str, JsonValue]] = []
    for row in rows:
        compact = _clone_json_object(row)
        compact.pop("before", None)
        compact.pop("after", None)
        compact.pop("delta", None)
        compacted.append(compact)
    return compacted


def _infer_plane_from_view(
    *, mode: str, rows: list[dict[str, JsonValue]]
) -> str | None:
    if mode == "base_current":
        return "base"
    if mode == "effective_current":
        return "effective"
    if mode != "target_detail_current_plane":
        return None
    for row in rows:
        plane = row.get("plane")
        if isinstance(plane, str) and plane in {"base", "effective"}:
            return plane
    return None


def _parse_distribution_counts(value: object) -> dict[str, int]:
    counts: dict[str, int] = {key: 0 for key in _PROBABILITY_FAMILY_KEYS}
    if not isinstance(value, dict):
        return counts
    for key in _PROBABILITY_FAMILY_KEYS:
        counts[key] = _dict_int(value, key)
    return counts


def _target_has_categorical_family(
    state: RunViewState, *, target: str, generation: int
) -> bool:
    for row in state.model_update_history:
        if int(row.generation) != int(generation):
            continue
        if row.target != target:
            continue
        if row.method in _CATEGORICAL_METHODS:
            return True
    return False


def _resolve_option_count_from_rows(rows: list[ModelUpdateHistoryRow]) -> int | None:
    for row in reversed(rows):
        count = _resolve_target_option_count(row)
        if count is not None:
            return int(count)
    return None


def _resolve_target_option_count(row: ModelUpdateHistoryRow) -> int | None:
    if isinstance(row.n_options, int) and row.n_options > 0:
        return int(row.n_options)
    after = _float_sequence(row.after.get("weights"))
    if after is not None and len(after) > 0:
        return len(after)
    before = _float_sequence(row.before.get("weights"))
    if before is not None and len(before) > 0:
        return len(before)
    return None


def _float_sequence(value: object) -> list[float] | None:
    if not isinstance(value, list):
        return None
    parsed: list[float] = []
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        parsed.append(float(raw))
    return parsed


def _weights_to_probabilities(weights: list[float]) -> list[float]:
    total = float(sum(weights))
    if total <= 0.0:
        if not weights:
            return []
        uniform = 1.0 / float(len(weights))
        return [uniform for _ in weights]
    return [float(weight) / total for weight in weights]


def _surface_option_labels(
    *, rows: list[ModelUpdateHistoryRow], n_options: int
) -> tuple[dict[int, str], list[str]]:
    labels: dict[int, str] = {}
    diagnostics: list[str] = []
    for row in rows:
        catalog = row.option_catalog
        if catalog is None:
            continue
        if len(catalog) != int(n_options):
            diagnostics.append(
                f"catalog_size_mismatch expected={n_options} got={len(catalog)}"
            )
            continue
        for option_idx, raw_label in enumerate(catalog):
            if not isinstance(raw_label, str) or not raw_label.strip():
                continue
            labels.setdefault(option_idx, raw_label.strip())
    return labels, diagnostics


def _trace_option_labels(*, rows: list[ModelUpdateHistoryRow]) -> dict[int, str]:
    labels: dict[int, str] = {}
    for row in rows:
        if not isinstance(row.option_index, int):
            continue
        if not isinstance(row.option_label, str) or not row.option_label.strip():
            continue
        labels.setdefault(int(row.option_index), row.option_label.strip())
    return labels


def _parse_option_catalog(raw: object) -> tuple[str | None, ...] | None:
    if not isinstance(raw, list):
        return None
    labels_by_idx: dict[int, str | None] = {}
    max_idx = -1
    for item in raw:
        if not isinstance(item, dict):
            continue
        option_idx = _to_int(item.get("option_idx"))
        if option_idx is None or option_idx < 0:
            continue
        max_idx = max(max_idx, int(option_idx))
        label = _optional_str(item.get("label"))
        labels_by_idx[int(option_idx)] = label
    if max_idx < 0:
        return None
    return tuple(labels_by_idx.get(idx) for idx in range(max_idx + 1))


def _parse_model_update_history_row(raw: object) -> ModelUpdateHistoryRow | None:
    if not isinstance(raw, dict):
        return None
    generation = _to_int(raw.get("generation"))
    evaluation_id = _optional_str(raw.get("evaluation_id"))
    pipeline_hash = _optional_str(raw.get("pipeline_hash"))
    source = _optional_str(raw.get("source"))
    method = _optional_str(raw.get("method"))
    target = _optional_str(raw.get("target")) or _optional_str(raw.get("context_key"))
    reward = _to_float(raw.get("reward"))
    contributors = _parse_update_contributors(raw.get("contributors"))
    has_identity = (evaluation_id is not None and pipeline_hash is not None) or bool(
        contributors
    )
    if (
        generation is None
        or not has_identity
        or source is None
        or method is None
        or target is None
        or reward is None
    ):
        return None

    delta = _clone_json_object(raw.get("delta"))
    before = _clone_json_object(raw.get("before"))
    after = _clone_json_object(raw.get("after"))
    abs_delta = _to_float(delta.get("abs_delta"))
    signed_delta = _to_float(delta.get("signed_delta"))
    if abs_delta is None and signed_delta is not None:
        abs_delta = abs(float(signed_delta))
    n_options = _to_int(raw.get("n_options"))
    if n_options is not None and n_options <= 0:
        n_options = None
    option_index = _to_int(raw.get("value"))
    if method not in _CATEGORICAL_METHODS:
        option_index = None
    option_label = _optional_str(raw.get("option_label"))
    if option_label is None:
        option_label = _optional_str(raw.get("label"))
    return ModelUpdateHistoryRow(
        generation=int(generation),
        evaluation_id=evaluation_id,
        evaluation_seq=_to_int(raw.get("evaluation_seq")),
        pipeline_hash=pipeline_hash,
        source=source,
        reward=float(reward),
        method=method,
        target=target,
        abs_delta=abs_delta,
        signed_delta=signed_delta,
        before=before,
        after=after,
        delta=delta,
        n_options=n_options,
        option_index=option_index,
        option_label=option_label,
        option_catalog=_parse_option_catalog(raw.get("option_catalog")),
        contributors=contributors,
        contributor_seqs=_parse_update_contributor_seqs(raw.get("contributors")),
    )


def _history_row_evaluation_seq(row: ModelUpdateHistoryRow) -> int | None:
    """Own evaluation, or the first elite behind a generation-level update."""

    if row.evaluation_seq is not None:
        return row.evaluation_seq
    return row.contributor_seqs[0] if row.contributor_seqs else None


def _history_row_pipeline_hash(row: ModelUpdateHistoryRow) -> str | None:
    if row.pipeline_hash is not None:
        return row.pipeline_hash
    return row.contributors[0][1] if row.contributors else None


def _parse_update_contributor_seqs(raw: object) -> tuple[int, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[int] = []
    for item in raw:
        if isinstance(item, dict):
            seq = _to_int(item.get("evaluation_seq"))
            if seq is not None:
                out.append(seq)
    return tuple(out)


def _parse_update_contributors(raw: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list):
        return ()
    out: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        evaluation_id = _optional_str(item.get("evaluation_id"))
        pipeline_hash = _optional_str(item.get("pipeline_hash"))
        if evaluation_id is not None and pipeline_hash is not None:
            out.append((evaluation_id, pipeline_hash))
    return tuple(out)


def _abs_delta_by_target_for_generation(
    state: RunViewState, generation: int
) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in state.model_update_history:
        if int(row.generation) != int(generation):
            continue
        if row.abs_delta is None:
            continue
        out[row.target] = out.get(row.target, 0.0) + float(row.abs_delta)
    return out


def _primary_metric_name(state: RunViewState) -> str:
    if state.objective_names:
        return state.objective_names[0]
    return "objective_0"


def _refresh_timing(
    state: RunViewState,
    *,
    elapsed_s: float,
    max_generations: int,
) -> None:
    state.elapsed_s = float(elapsed_s)
    state.throughput_evals_per_s = (
        state.total_evaluated / max(float(elapsed_s), 1e-6)
        if state.total_evaluated > 0
        else None
    )

    pop = state.generation_population
    if pop is None or pop <= 0 or state.total_evaluated <= 0:
        state.eta_s = None
        return

    expected_total = int(max_generations) * int(pop)
    if expected_total <= 0:
        state.eta_s = None
        return

    remaining = max(expected_total - int(state.total_evaluated), 0)
    rate = state.total_evaluated / max(float(elapsed_s), 1e-6)
    state.eta_s = None if rate <= 0 else (remaining / rate)


def _record_objective_statistics(
    state: RunViewState,
    *,
    metrics: dict[str, float],
) -> None:
    for name, value in metrics.items():
        generation_moment = state.objective_generation_moments.setdefault(
            name, ObjectiveMoment()
        )
        generation_moment.observe(float(value))

        cumulative_moment = state.objective_cumulative_moments.setdefault(
            name, ObjectiveMoment()
        )
        cumulative_moment.observe(float(value))

    for name, moment in state.objective_generation_moments.items():
        if moment.count > 0:
            state.objective_generation_mean[name] = float(moment.mean)
        generation_std = moment.std()
        if generation_std is not None:
            state.objective_generation_std[name] = float(generation_std)

    for name, moment in state.objective_cumulative_moments.items():
        if moment.count > 0:
            state.objective_cumulative_mean[name] = float(moment.mean)
        cumulative_std = moment.std()
        if cumulative_std is not None:
            state.objective_cumulative_std[name] = float(cumulative_std)


def _update_pareto_candidates(
    state: RunViewState,
    *,
    generation: int,
    pipeline_hash: str | None,
    evaluation_id: str | None,
    metrics: dict[str, float],
) -> None:
    if pipeline_hash is None or evaluation_id is None:
        return

    objective_names = state.objective_names or tuple(sorted(metrics))
    if not objective_names:
        return

    point: dict[str, float] = {}
    for name in objective_names:
        value = metrics.get(name)
        if value is None:
            return
        point[name] = float(value)

    candidate = CandidateSummary(
        pipeline_hash=pipeline_hash,
        evaluation_id=evaluation_id,
        generation=int(generation),
        metrics=point,
    )

    all_candidates = [
        c for c in state.pareto_candidates if c.evaluation_id != evaluation_id
    ]
    all_candidates.append(candidate)
    maximize = (
        state.maximize if state.maximize else tuple(True for _ in objective_names)
    )
    state.pareto_candidates = _pareto_front(
        candidates=all_candidates,
        objective_names=objective_names,
        maximize=maximize,
    )
    state.pareto_front_size = len(state.pareto_candidates)


def _update_latency_metrics(state: RunViewState, event) -> None:  # noqa: ANN001
    if event.evaluation_seq is None:
        return
    started = state.evaluation_started_at_by_seq.pop(int(event.evaluation_seq), None)
    if started is None:
        return
    latency_ms = _latency_ms(started, event.timestamp)
    if latency_ms is None:
        return
    state.evaluation_latency_samples_ms.append(latency_ms)
    if len(state.evaluation_latency_samples_ms) > _LATENCY_RING_MAX:
        state.evaluation_latency_samples_ms[:] = state.evaluation_latency_samples_ms[
            -_LATENCY_RING_MAX:
        ]
    state.evaluation_latency_p50_ms = _quantile(
        state.evaluation_latency_samples_ms, 0.50
    )
    state.evaluation_latency_p95_ms = _quantile(
        state.evaluation_latency_samples_ms, 0.95
    )
    state.evaluation_latency_p99_ms = _quantile(
        state.evaluation_latency_samples_ms, 0.99
    )


def _finite_metrics(metrics: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in metrics.items():
        number = _as_finite_float(value)
        if number is not None:
            out[str(key)] = number
    return out


def _pareto_front(
    *,
    candidates: list[CandidateSummary],
    objective_names: tuple[str, ...],
    maximize: tuple[bool, ...],
) -> list[CandidateSummary]:
    filtered = [
        row
        for row in candidates
        if all(name in row.metrics for name in objective_names)
    ]
    front: list[CandidateSummary] = []
    for idx, current in enumerate(filtered):
        dominated = False
        for jdx, other in enumerate(filtered):
            if idx == jdx:
                continue
            if _dominates(
                left=other.metrics,
                right=current.metrics,
                objective_names=objective_names,
                maximize=maximize,
            ):
                dominated = True
                break
        if not dominated:
            front.append(current)
    front.sort(
        key=lambda row: (
            int(row.generation),
            str(row.evaluation_id),
            str(row.pipeline_hash),
        )
    )
    return front


def _dominates(
    *,
    left: dict[str, float],
    right: dict[str, float],
    objective_names: tuple[str, ...],
    maximize: tuple[bool, ...],
) -> bool:
    better_or_equal = True
    strictly_better = False
    for idx, name in enumerate(objective_names):
        lval = float(left[name])
        rval = float(right[name])
        maximize_objective = True
        if idx < len(maximize):
            maximize_objective = bool(maximize[idx])
        if maximize_objective:
            if lval < rval:
                better_or_equal = False
                break
            if lval > rval:
                strictly_better = True
        else:
            if lval > rval:
                better_or_equal = False
                break
            if lval < rval:
                strictly_better = True
    return better_or_equal and strictly_better


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if q < 0.0 or q > 1.0:
        raise ValueError(f"quantile q must be in [0,1] (got {q!r}).")
    ordered = sorted(float(x) for x in values if math.isfinite(float(x)))
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] + ((ordered[hi] - ordered[lo]) * weight)


def _latency_ms(started_at: str, ended_at: str) -> float | None:
    try:
        started = datetime.fromisoformat(started_at)
        ended = datetime.fromisoformat(ended_at)
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    if ended.tzinfo is None:
        ended = ended.replace(tzinfo=UTC)
    return max(0.0, (ended - started).total_seconds() * 1000.0)


def _as_finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _clone_json_object(value: object) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        return {}
    cloned: dict[str, JsonValue] = {}
    for key, raw in value.items():
        if not isinstance(key, str):
            continue
        converted = _clone_json_value(raw)
        if converted is None:
            continue
        cloned[key] = converted
    return cloned


def _clone_json_value(value: object) -> JsonValue | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        out: list[JsonValue] = []
        for item in value:
            converted = _clone_json_value(item)
            if converted is None:
                continue
            out.append(converted)
        return out
    if isinstance(value, tuple):
        out: list[JsonValue] = []
        for item in value:
            converted = _clone_json_value(item)
            if converted is None:
                continue
            out.append(converted)
        return out
    if isinstance(value, dict):
        return _clone_json_object(value)
    return None


def _to_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _json_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _to_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _dict_int(payload: dict[str, object], key: str) -> int:
    value = _to_int(payload.get(key))
    return 0 if value is None else value


def _sum_abs_delta(value: object) -> float | None:
    if not isinstance(value, dict):
        return None
    total = 0.0
    seen = False
    for item in value.values():
        number = _to_float(item)
        if number is None:
            continue
        total += abs(number)
        seen = True
    return total if seen else None


def _float_mapping(value: object) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    mapped: dict[str, float] = {}
    for key, raw in value.items():
        if not isinstance(key, str):
            continue
        number = _to_float(raw)
        if number is None:
            continue
        mapped[key] = float(number)
    return mapped or None
