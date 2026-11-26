"""Inspect panel helpers for Textual interactive UI."""

from __future__ import annotations

import hashlib
import json

from textual.widgets import Tree

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.search_runtime.state_models import (
    PipelineActivityRow,
    PipelineTerminalResult,
)


def inspect_content_key(state: RunViewState) -> tuple[object, ...]:
    """Return key used to decide when the inspect tree must be rebuilt."""

    row = _selected_row(state)
    pipeline_json = _selected_pipeline_json(state, row)
    repr_text = _selected_pipeline_repr(state, row)
    terminal_result = _selected_terminal_result(state)
    return (
        state.inspect_selector,
        state.inspect_focus_seq,
        state.inspect_focus_hash,
        (row.source if row is not None else None),
        (row.sample_seq if row is not None else None),
        _json_fingerprint(pipeline_json),
        repr_text,
        _json_fingerprint(_terminal_result_payload(terminal_result)),
    )


def inspect_header_label(state: RunViewState) -> str:
    """Build compact inspect summary shown as the tree root label."""

    selector = state.inspect_selector
    if selector is None:
        return "Inspect: none (run `inspect <selector>`)."

    row = _selected_row(state)
    if row is None:
        return f"Inspect: {selector}"

    score = "n/a" if row.primary_score is None else f"{float(row.primary_score):.6f}"
    generation = "?" if row.generation is None else str(int(row.generation))
    source = row.source or "?"
    sample = "?" if row.sample_seq is None else str(int(row.sample_seq))
    return (
        f"Inspect: {selector} | seq={row.evaluation_seq} | "
        f"hash={(row.pipeline_hash or '?')[:12]} | gen={generation} | "
        f"source={source} | sample={sample} | status={row.status} | score={score}"
    )


def build_inspect_tree(tree: Tree[str], state: RunViewState) -> None:
    """Rebuild inspect tree from current runtime state."""

    root = tree.root
    root.set_label(inspect_header_label(state))
    root.remove_children()

    if state.inspect_selector is None:
        root.allow_expand = False
        root.add_leaf("Use `inspect seq:<n>` or `inspect hash:<prefix>`.")
        root.expand()
        return

    root.allow_expand = True
    _render_pipeline_section(root=root, state=state)
    _render_result_section(root=root, state=state)
    root.expand()


def _render_pipeline_section(*, root, state: RunViewState) -> None:  # noqa: ANN001
    node = root.add("Pipeline")
    row = _selected_row(state)
    selected_hash = row.pipeline_hash if row is not None else state.inspect_focus_hash
    if not isinstance(selected_hash, str):
        node.add_leaf("Selected evaluation does not have a pipeline hash.")
        node.expand()
        return

    pipeline_json = _selected_pipeline_json(state, row)
    if pipeline_json is None:
        repr_text = _selected_pipeline_repr(state, row)
        if isinstance(repr_text, str):
            node.add_leaf(f"repr: {repr_text}")
        node.add_leaf("Structured algorithm parameters unavailable.")
        node.expand()
        return

    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, list) or not algorithms:
        node.add_leaf("pipeline_json.algorithms is missing or empty.")
        node.expand()
        return

    for index, algorithm in enumerate(algorithms, start=1):
        view = _algorithm_view(algorithm)
        if view is None:
            node.add_leaf(f"{index:02d}. ? [unknown]")
            continue
        name, module, params = view
        step_node = node.add(_algorithm_label(name=name, module=module, index=index))
        _render_param_mapping(step_node, params)
        step_node.collapse()
    node.expand()


def _render_result_section(*, root, state: RunViewState) -> None:  # noqa: ANN001
    node = root.add("Result")
    result = _selected_terminal_result(state)
    if result is None:
        node.add_leaf("Terminal result unavailable for selected evaluation.")
        node.expand()
        return

    node.add_leaf(f"status={result.status}")
    if result.status == "SUCCESS":
        _add_json_value(node, "objectives", result.objectives)
        _add_json_value(node, "observations", result.observations)
        node.expand()
        return

    summary = {
        "error_type": result.error_type,
        "error_message": result.error_message,
        "crash_exit_code": result.crash_exit_code,
        "crash_signal": result.crash_signal,
    }
    _add_json_value(node, "summary", summary)

    crash_payload = {
        "error_type": result.error_type,
        "error_message": result.error_message,
        "error_traceback": result.error_traceback,
        "warnings": list(result.warnings),
        "crash_exit_code": result.crash_exit_code,
        "crash_signal": result.crash_signal,
        "custom": result.custom,
        "objectives": result.objectives,
        "observations": result.observations,
    }
    crash_node = node.add("Crash details")
    for key, value in sorted(crash_payload.items()):
        if value is None:
            continue
        _add_json_value(crash_node, key, value)
    crash_node.collapse()
    node.expand()


def _selected_row(state: RunViewState) -> PipelineActivityRow | None:
    if state.inspect_focus_seq is not None:
        for row in state.pipeline_activity:
            if int(row.evaluation_seq) == int(state.inspect_focus_seq):
                return row

    if state.inspect_focus_hash is not None:
        for row in state.pipeline_activity:
            if row.pipeline_hash == state.inspect_focus_hash:
                return row

    return None


def _selected_terminal_result(state: RunViewState) -> PipelineTerminalResult | None:
    row = _selected_row(state)
    seq = state.inspect_focus_seq if state.inspect_focus_seq is not None else None
    if seq is None and row is not None:
        seq = int(row.evaluation_seq)
    if seq is None:
        return None
    return state.terminal_result_by_seq.get(int(seq))


def _selected_pipeline_json(
    state: RunViewState, row: PipelineActivityRow | None
) -> dict[str, object] | None:
    if row is not None and row.sample_seq is not None:
        seq_payload = state.sampled_pipeline_json_by_seq.get(int(row.sample_seq))
        if isinstance(seq_payload, dict):
            return seq_payload
    selected_hash = row.pipeline_hash if row is not None else state.inspect_focus_hash
    if isinstance(selected_hash, str):
        hash_payload = state.sampled_pipeline_json_by_hash.get(selected_hash)
        if isinstance(hash_payload, dict):
            return hash_payload
    return None


def _selected_pipeline_repr(
    state: RunViewState, row: PipelineActivityRow | None
) -> str | None:
    if row is not None and row.sample_seq is not None:
        seq_repr = state.sampled_repr_by_seq.get(int(row.sample_seq))
        if isinstance(seq_repr, str):
            return seq_repr
    selected_hash = row.pipeline_hash if row is not None else state.inspect_focus_hash
    if isinstance(selected_hash, str):
        hash_repr = state.sampled_repr_by_hash.get(selected_hash)
        if isinstance(hash_repr, str):
            return hash_repr
    return None


def _algorithm_view(payload: object) -> tuple[str, str, dict[str, object]] | None:
    if not isinstance(payload, dict):
        return None

    raw_name = payload.get("name")
    raw_module = payload.get("module")
    raw_params = payload.get("params")
    if isinstance(raw_name, str) and isinstance(raw_module, str):
        params = raw_params if isinstance(raw_params, dict) else {}
        return raw_name, raw_module, params

    raw_fqcn = payload.get("algorithm")
    if isinstance(raw_fqcn, str):
        module, _, name = raw_fqcn.rpartition(".")
        params = raw_params if isinstance(raw_params, dict) else {}
        return (name or raw_fqcn), (module or "?"), params

    return None


def _algorithm_label(*, name: str, module: str, index: int | None = None) -> str:
    display_name = _humanize_algorithm_name(name=name, module=module)
    provider = _provider_tag(name=name, module=module)
    provider_or_module = provider if provider is not None else module
    if index is None:
        return f"{display_name} ({provider_or_module})"
    return f"{index:02d}. {display_name} ({provider_or_module})"


def _render_param_mapping(parent, params: dict[str, object]) -> None:  # noqa: ANN001
    if not params:
        parent.add_leaf("<no params>")
        return
    for key in sorted(params):
        _add_param_value(parent, key, params[key])


def _add_param_value(parent, key: str, value: object) -> None:  # noqa: ANN001
    nested_algorithm = _algorithm_view(value)
    if nested_algorithm is not None:
        name, module, params = nested_algorithm
        algo_node = parent.add(f"{key}: {_algorithm_label(name=name, module=module)}")
        _render_param_mapping(algo_node, params)
        algo_node.collapse()
        return

    if isinstance(value, dict):
        mapping_node = parent.add(f"{key}{{...}}")
        if not value:
            mapping_node.add_leaf("<empty>")
        else:
            for nested_key in sorted(value):
                _add_param_value(mapping_node, nested_key, value[nested_key])
        mapping_node.collapse()
        return

    if isinstance(value, list):
        sequence_node = parent.add(f"{key}[{len(value)}]")
        if not value:
            sequence_node.add_leaf("<empty>")
        else:
            for idx, item in enumerate(value):
                _add_param_value(sequence_node, f"[{idx}]", item)
        sequence_node.collapse()
        return

    parent.add_leaf(f"{key}={_format_json(value)}")


def _add_json_value(parent, key: str, value: object) -> None:  # noqa: ANN001
    if isinstance(value, dict):
        node = parent.add(key)
        if not value:
            node.add_leaf("<empty>")
        else:
            for nested_key in sorted(value):
                _add_json_value(node, nested_key, value[nested_key])
        node.collapse()
        return

    if isinstance(value, list):
        node = parent.add(f"{key}[{len(value)}]")
        if not value:
            node.add_leaf("<empty>")
        else:
            for idx, item in enumerate(value):
                _add_json_value(node, f"[{idx}]", item)
        node.collapse()
        return

    if isinstance(value, str) and "\n" in value:
        node = parent.add(key)
        for line in value.splitlines() or [""]:
            node.add_leaf(line or "<blank>")
        node.collapse()
        return

    parent.add_leaf(f"{key}={_format_json(value)}")


def _format_json(value: object) -> str:
    try:
        rendered = json.dumps(value, sort_keys=True, ensure_ascii=True)
    except TypeError:
        rendered = repr(value)
    if len(rendered) <= 120:
        return rendered
    return f"{rendered[:117]}..."


def _json_fingerprint(value: object) -> str | None:
    if value is None:
        return None
    try:
        rendered = json.dumps(value, sort_keys=True, ensure_ascii=True)
    except TypeError:
        rendered = repr(value)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _terminal_result_payload(
    result: PipelineTerminalResult | None,
) -> dict[str, object] | None:
    if result is None:
        return None
    return {
        "evaluation_seq": result.evaluation_seq,
        "status": result.status,
        "objectives": dict(result.objectives),
        "observations": dict(result.observations),
        "error_type": result.error_type,
        "error_message": result.error_message,
        "error_traceback": result.error_traceback,
        "warnings": list(result.warnings),
        "crash_exit_code": result.crash_exit_code,
        "crash_signal": result.crash_signal,
        "custom": dict(result.custom) if isinstance(result.custom, dict) else None,
    }


def _humanize_algorithm_name(*, name: str, module: str) -> str:
    if module.startswith("hypergoal_sklearn") and name.startswith("Sklearn"):
        return name.removeprefix("Sklearn") or name
    if module.startswith("hypergoal_nltk") and name.startswith("Nltk"):
        return name.removeprefix("Nltk") or name
    if module.startswith("hypergoal_transformers") and name.startswith("Transformers"):
        return name.removeprefix("Transformers") or name
    return name


def _provider_tag(*, name: str, module: str) -> str | None:
    if module.startswith("hypergoal_sklearn") or name.startswith("Sklearn"):
        return "sklearn"
    if module.startswith("hypergoal_nltk") or name.startswith("Nltk"):
        return "nltk"
    if module.startswith("hypergoal_transformers") or name.startswith("Transformers"):
        return "transformers"
    return None
