"""Status panel renderer for the Textual interactive UI."""

from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState


def render_status_panel(state: RunViewState) -> str:
    """Render status panel content."""

    generation = (
        "?" if state.current_generation is None else str(state.current_generation)
    )
    if state.max_generations is not None:
        generation = f"{generation}/{state.max_generations}"

    elapsed = "n/a" if state.elapsed_s is None else f"{state.elapsed_s:.1f}s"
    eta = "n/a" if state.eta_s is None else f"{state.eta_s:.1f}s"
    best = "n/a" if state.best_score is None else f"{state.best_score:.6f}"
    throughput = (
        "n/a"
        if state.throughput_evals_per_s is None
        else f"{state.throughput_evals_per_s:.2f} eval/s"
    )
    latency_p50 = (
        "n/a"
        if state.evaluation_latency_p50_ms is None
        else f"{state.evaluation_latency_p50_ms:.1f}ms"
    )
    latency_p95 = (
        "n/a"
        if state.evaluation_latency_p95_ms is None
        else f"{state.evaluation_latency_p95_ms:.1f}ms"
    )
    latency_p99 = (
        "n/a"
        if state.evaluation_latency_p99_ms is None
        else f"{state.evaluation_latency_p99_ms:.1f}ms"
    )

    error_rate = 0.0
    if state.total_evaluated > 0:
        error_rate = (state.error_count / state.total_evaluated) * 100.0

    lines = [
        f"run_id          {state.run_id}",
        f"mode            {state.mode}",
        f"runtime_seq     {state.runtime_seq}",
        f"generation      {generation}",
    ]

    if state.generation_population is not None:
        lines.append(
            "generation_eval "
            f"{state.generation_started}/{state.generation_population} started, "
            f"{state.generation_evaluated} finished"
        )

    lines.extend(
        [
            f"evaluations     {state.total_evaluated}",
            f"success/error   {state.success_count}/{state.error_count} ({error_rate:.1f}% errors)",
            f"pareto_front    {state.pareto_front_size}",
            f"throughput      {throughput}",
            f"latency p50/p95/p99 {latency_p50} / {latency_p95} / {latency_p99}",
            f"best            {best}",
            f"elapsed         {elapsed}",
            f"eta             {eta}",
            f"stop_requested  {state.stop_requested}",
        ]
    )

    for objective_name in state.objective_names:
        generation_mean = state.objective_generation_mean.get(objective_name)
        cumulative_mean = state.objective_cumulative_mean.get(objective_name)
        generation_std = state.objective_generation_std.get(objective_name)
        cumulative_std = state.objective_cumulative_std.get(objective_name)
        generation_text = "n/a" if generation_mean is None else f"{generation_mean:.6f}"
        cumulative_text = "n/a" if cumulative_mean is None else f"{cumulative_mean:.6f}"
        generation_std_text = (
            "n/a" if generation_std is None else f"{generation_std:.6f}"
        )
        cumulative_std_text = (
            "n/a" if cumulative_std is None else f"{cumulative_std:.6f}"
        )
        lines.append(
            "stats["
            f"{objective_name}] "
            f"gen_mean={generation_text} gen_std={generation_std_text} "
            f"cum_mean={cumulative_text} cum_std={cumulative_std_text}"
        )

    if state.inspect_selector is not None:
        lines.append(f"inspect         {state.inspect_selector}")

    return "\n".join(lines)
