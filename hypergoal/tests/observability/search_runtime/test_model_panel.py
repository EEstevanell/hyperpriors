from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets.model_panel import (
    render_model_graph_panel,
    render_model_panel,
)
from hypergoal.observability.search_runtime.state_models import (
    ModelDeltaRow,
    ModelSnapshotRow,
)


def test_render_model_panel_summary_mode() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        model_snapshots=[
            ModelSnapshotRow(
                generation=1,
                captured_at="2026-01-01T00:00:00+00:00",
                categorical_count=5,
                boolean_count=2,
                numeric_count=1,
                pipe_node_count=8,
                pipe_transition_count=13,
                numeric_clamp_count=1,
                updates_total=4,
                abs_delta_total=1.2,
                top_deltas=[
                    ModelDeltaRow(
                        pipeline_hash="TGT",
                        generation=1,
                        score=0.6,
                        target="TGT",
                        signed_delta=0.2,
                        updates=2,
                    )
                ],
            )
        ],
    )

    rendered = render_model_panel(state)

    assert "generation         current" in rendered
    assert "pipe_node_count    8" in rendered
    assert "pipe_transition_count 13" in rendered
    assert "categorical_count  5" in rendered
    assert "numeric_clamp_count 1" in rendered
    assert "updates_total      4" in rendered
    assert "top_target_deltas" in rendered


def test_render_model_panel_trace_mode_with_detail_toggle() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        model_explorer_mode="trace",
        model_explorer_title="Model explorer: trace CTX",
        model_explorer_rows=[
            {
                "generation": 1,
                "method": "boolean",
                "abs_delta": 0.4,
                "signed_delta": 0.1,
                "reward": 1.0,
                "evaluation_seq": 5,
                "pipeline_hash": "hash-1",
                "delta": {"abs_delta": 0.4},
                "before": {"p_true": 0.7},
                "after": {"p_true": 0.8},
            }
        ],
        model_explorer_jumpable_seqs=[5],
        model_explorer_selected_index=1,
        model_explorer_detail_enabled=True,
    )

    rendered = render_model_panel(state)

    assert "Model explorer: trace CTX" in rendered
    assert "detail             on" in rendered
    assert "selected_row       1" in rendered
    assert "rows               1" in rendered
    assert "explorer open <row>" in rendered


def test_render_model_panel_graph_mode() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        show_graph=True,
        graph_mode="overlay",
        model_graph_generation=3,
        model_graph_metric="empirical",
        model_graph_paths={
            "json": "/tmp/model_graph.overlay.g3.json",
            "dot": "/tmp/model_graph.overlay.g3.dot",
        },
        model_graph_summary={
            "nodes_total": 4,
            "edges_total": 5,
            "evaluations_total": 6,
            "evaluations_with_structure": 5,
            "evaluations_missing_structure": 1,
        },
        graph_rows=[
            {
                "source": "Start",
                "target": "Identity",
                "probability": 0.75,
                "count": 3,
                "weight_visual": 4.0,
            }
        ],
    )

    rendered = render_model_graph_panel(state)

    assert "orientation         Start (left) -> End (right)" in rendered
    assert "generation          3" in rendered
    assert "mode                overlay" in rendered
    assert "top_edges" in rendered
