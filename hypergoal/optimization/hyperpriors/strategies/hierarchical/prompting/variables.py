"""Prompt-variable text assembly helpers for hierarchical Hyperpriors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    format_generation_range,
    format_signed_change,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    render_optional_metric,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    PriorMemoryEntry,
)


def _primary_objective_name(objectives: Sequence[MetricSpec]) -> str:
    """Return the objective that evidence ``fitness[0]`` reports."""

    if not objectives:
        raise ValueError("The search state declares no objectives.")
    return objectives[0].name


def _render_prior_memories(
    prior_memories: tuple[PriorMemoryEntry, ...],
    *,
    current_generation: int,
    objective_name: str,
) -> str:
    if not prior_memories:
        return "No prior continuity records."

    gens = [entry.generation for entry in prior_memories]
    first, last = gens[0], gens[-1]

    # Records are loaded newest first up to the memory size, so generations before the
    # first shown record are omitted, while gaps after it have no stored record.
    header_parts = [
        f"Showing decision {format_generation_range((first, last))} "
        f"of {current_generation}"
    ]
    if first > 0:
        header_parts.append(
            f"decision {format_generation_range((0, first - 1))} omitted"
        )
    recorded = set(gens)
    missing = [
        generation
        for generation in range(first, current_generation)
        if generation not in recorded
    ]
    if missing:
        noun = "gen" if len(missing) == 1 else "gens"
        header_parts.append(
            f"no continuity record for decision {noun} "
            + ", ".join(str(generation) for generation in missing)
        )

    lines: list[str] = ["; ".join(header_parts) + ":"]
    previous: PriorMemoryEntry | None = None
    for entry in prior_memories:
        tag = _render_prior_memory_tag(
            entry, objective_name=objective_name, previous=previous
        )
        lines.append(f"- [{tag}] {entry.summary}")
        previous = entry
    return "\n".join(lines)


def _render_prior_memory_tag(
    entry: PriorMemoryEntry,
    *,
    objective_name: str,
    previous: PriorMemoryEntry | None,
) -> str:
    """Tag a continuity record with the decision gen and the evidence it observed.

    The best-so-far change is shown only against the record of the immediately
    preceding decision generation.
    """

    decision = f"decision gen {entry.generation}"
    if entry.observed_generation is None:
        return f"{decision} | no prior evidence"
    observed = f"after observing gen {entry.observed_generation}"
    if entry.generation_best_fitness is None and entry.best_so_far_fitness is None:
        return f"{decision} | {observed}: fitness not recorded"
    change = ""
    if (
        previous is not None
        and previous.generation == entry.generation - 1
        and previous.best_so_far_fitness is not None
        and entry.best_so_far_fitness is not None
    ):
        change = (
            " ("
            + format_signed_change(
                entry.best_so_far_fitness - previous.best_so_far_fitness
            )
            + ")"
        )
    return (
        f"{decision} | {observed}: generation best {objective_name}="
        f"{render_optional_metric(entry.generation_best_fitness)}, "
        f"best-so-far={render_optional_metric(entry.best_so_far_fitness)}{change}"
    )


def _aggregate_cluster_summaries(
    summaries: list[tuple[str, str]],
) -> str:
    if len(summaries) == 0:
        return "No successful clusters."
    ordered = sorted(summaries, key=lambda item: item[0])
    if len(ordered) == 1:
        return ordered[0][1]
    return "\n".join(
        f"cluster.{cluster_id}: {summary}" for cluster_id, summary in ordered
    )


def _render_cluster_assessment_budget_text(
    *,
    max_algorithm_actions: int,
    max_parameter_actions: int,
    max_focused_clusters: int,
) -> str:
    return (
        f"- focus at most {max_focused_clusters} clusters\n"
        f"- allow at most {max_algorithm_actions} algorithm-level actions downstream\n"
        f"- allow at most {max_parameter_actions} parameter-level actions downstream"
    )


def _render_algorithm_quota_text(*, algorithm_quota: int) -> str:
    return (
        "You may assign at most "
        f"{algorithm_quota} non-neutral verdicts in this cluster."
    )


def _render_parameter_quota_text(*, parameter_quota: int) -> str:
    return (
        "You may emit at most " f"{parameter_quota} parameter actions for this cluster."
    )


def _render_coarse_search_state_text(coarse_state: Mapping[str, object]) -> str:
    best = coarse_state.get("best_fitness")
    best_found_generation = coarse_state.get("best_found_generation")
    plateau_generations = coarse_state.get(
        "consecutive_generations_without_improvement",
        coarse_state.get("consecutive_generations_without_best_so_far_improvement", 0),
    )
    evaluations_since_last_improvement = coarse_state.get(
        "evaluations_since_last_improvement", 0
    )
    coverage_evaluated = coarse_state.get("algorithm_coverage_evaluated", 0)
    coverage_active = coarse_state.get("algorithm_coverage_active", 0)
    coverage_pct = coarse_state.get("algorithm_coverage_pct", 0.0)

    def _fmt_metric(value: object) -> str:
        if isinstance(value, (int, float)):
            return f"{float(value):.3f}"
        return "none"

    def _fmt_generation(value: object) -> str:
        if isinstance(value, int):
            return str(value)
        return "none"

    return "\n".join(
        (
            f"- best fitness: {_fmt_metric(best)} (found in gen {_fmt_generation(best_found_generation)})",
            "- consecutive generations without best-so-far improvement: "
            f"{int(plateau_generations) if isinstance(plateau_generations, (int, float)) else 0}",
            f"- evaluations since last improvement: {int(evaluations_since_last_improvement) if isinstance(evaluations_since_last_improvement, (int, float)) else 0}",
            "- algorithm coverage: "
            f"{int(coverage_evaluated) if isinstance(coverage_evaluated, (int, float)) else 0} "
            f"of {int(coverage_active) if isinstance(coverage_active, (int, float)) else 0} active algorithms evaluated "
            f"({float(coverage_pct):.1f}%)",
        )
    )


def _best_fitness(evidence_window) -> float | None:
    values = [
        float(evidence.fitness[0])
        for evidence in evidence_window
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    return max(values) if values else None


def _mean_fitness(evidence_window) -> float | None:
    values = [
        float(evidence.fitness[0])
        for evidence in evidence_window
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    if not values:
        return None
    return sum(values) / len(values)
