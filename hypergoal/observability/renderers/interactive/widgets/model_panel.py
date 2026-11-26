"""Model summary/meta panel renderer for Textual interactive UI."""

from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.search_runtime.state_models import ModelSnapshotRow


def render_model_summary_panel(state: RunViewState) -> str:
    """Render bounded model snapshot summary."""

    generation_label = (
        "current" if state.model_generation is None else str(state.model_generation)
    )
    lines = [f"generation         {generation_label}"]

    latest = _select_snapshot(state)
    if latest is None:
        lines.append("snapshot           n/a")
        return "\n".join(lines)

    lines.extend(
        [
            f"captured_at        {latest.captured_at}",
            f"pipe_node_count    {latest.pipe_node_count}",
            f"pipe_transition_count {latest.pipe_transition_count}",
            f"categorical_count  {latest.categorical_count}",
            f"boolean_count      {latest.boolean_count}",
            f"numeric_count      {latest.numeric_count}",
            f"numeric_clamp_count {latest.numeric_clamp_count}",
        ]
    )
    if latest.updates_total is not None:
        lines.append(f"updates_total      {latest.updates_total}")
    if latest.abs_delta_total is not None:
        lines.append(f"abs_delta_total    {latest.abs_delta_total:.6f}")
    if latest.top_deltas:
        lines.append("top_target_deltas")
        for row in latest.top_deltas[:5]:
            label = row.target or row.pipeline_hash
            score = "n/a" if row.score is None else f"{row.score:.6f}"
            lines.append(f"  {label[:36]:<36}  {score}")
    return "\n".join(lines)


def render_model_explorer_meta_panel(state: RunViewState) -> str:
    """Render explorer metadata and keyboard hints for table mode."""

    lines = [
        state.model_explorer_title,
        f"detail             {'on' if state.model_explorer_detail_enabled else 'off'}",
        (
            "Open row with Enter/click. Navigate with Up/Down. "
            "Use `explorer select <row>` and `explorer open <row>`."
        ),
    ]
    selected = state.model_explorer_selected_index
    lines.append(
        "selected_row       n/a"
        if selected is None
        else f"selected_row       {selected}"
    )
    if state.model_explorer_plane is not None:
        lines.append(f"active_plane       {state.model_explorer_plane}")
    rows = state.model_explorer_rows
    lines.append(f"rows               {len(rows)}")
    if not rows:
        lines.append("No explorer rows loaded. Use `explorer list`.")
        return "\n".join(lines)
    if state.model_explorer_mode == "trace" and state.model_explorer_detail_enabled:
        lines.append("Detail mode is on. Table rows keep payload compact.")
    if state.model_explorer_mode in {
        "target_detail",
        "target_detail_current_plane",
    }:
        lines.append(
            "Target detail rows show one meta row plus nested categorical options."
        )
    return "\n".join(lines)


def render_model_graph_panel(state: RunViewState) -> str:
    """Render full-size graph metadata and ranked edge preview."""

    generation = (
        str(state.model_graph_generation)
        if state.model_graph_generation is not None
        else "n/a"
    )
    graph_mode = state.graph_mode or "n/a"
    metric = state.model_graph_metric or "n/a"
    summary = state.model_graph_summary

    lines = [
        f"generation          {generation}",
        f"mode                {graph_mode}",
        f"metric              {metric}",
        "orientation         Start (left) -> End (right)",
        f"nodes               {summary.get('nodes_total', 'n/a')}",
        f"edges               {summary.get('edges_total', 'n/a')}",
        f"evaluations_total   {summary.get('evaluations_total', 'n/a')}",
        (
            "structured/missing  "
            f"{summary.get('evaluations_with_structure', 'n/a')}/"
            f"{summary.get('evaluations_missing_structure', 'n/a')}"
        ),
    ]
    svg_error = summary.get("svg_error")
    if isinstance(svg_error, str) and svg_error:
        lines.append(f"svg_status          unavailable ({svg_error})")
    elif bool(summary.get("svg_enabled")):
        lines.append("svg_status          ok")

    if state.model_graph_paths:
        lines.append("artifacts")
        for key in ("json", "dot", "svg"):
            value = state.model_graph_paths.get(key)
            if isinstance(value, str):
                lines.append(f"  {key:<16} {value}")

    rows = state.graph_rows
    if not rows:
        lines.append("No graph rows available.")
        return "\n".join(lines)

    lines.append("top_edges")
    for row in rows[:20]:
        source = str(row.get("source", ""))[:24]
        target = str(row.get("target", ""))[:24]
        prob = row.get("probability")
        count = row.get("count")
        p_text = f"{float(prob):.4f}" if isinstance(prob, (int, float)) else "n/a"
        c_text = str(int(count)) if isinstance(count, int) else "n/a"
        lines.append(f"  {source:<24} -> {target:<24}  p={p_text}  n={c_text}")
    return "\n".join(lines)


def render_model_panel(state: RunViewState) -> str:
    """Backward-compatible renderer wrapper used in tests."""

    if state.model_explorer_mode == "summary":
        return render_model_summary_panel(state)
    return render_model_explorer_meta_panel(state)


def _select_snapshot(state: RunViewState) -> ModelSnapshotRow | None:
    snapshots = state.model_snapshots
    if not snapshots:
        return None
    if state.model_generation is None:
        return snapshots[-1]
    for row in reversed(snapshots):
        if int(row.generation) == int(state.model_generation):
            return row
    return None
