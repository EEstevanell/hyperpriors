from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets.status_panel import (
    render_status_panel,
)


def test_render_status_panel_includes_telemetry_diagnostics() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        objective_names=("acc",),
        total_evaluated=4,
        success_count=3,
        error_count=1,
        pareto_front_size=2,
        throughput_evals_per_s=1.5,
        evaluation_latency_p50_ms=120.0,
        evaluation_latency_p95_ms=300.0,
        evaluation_latency_p99_ms=500.0,
        objective_generation_mean={"acc": 0.8},
        objective_generation_std={"acc": 0.1},
        objective_cumulative_mean={"acc": 0.75},
        objective_cumulative_std={"acc": 0.2},
    )

    text = render_status_panel(state)

    assert "pareto_front    2" in text
    assert "throughput      1.50 eval/s" in text
    assert "latency p50/p95/p99 120.0ms / 300.0ms / 500.0ms" in text
    assert (
        "stats[acc] gen_mean=0.800000 gen_std=0.100000 "
        "cum_mean=0.750000 cum_std=0.200000"
    ) in text
