"""Generation-memory stage for hierarchical Hyperpriors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace

from hypergoal.optimization.evidence.types import Generation
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.artifacts.audit import (
    stage_dir_for,
    write_input_artifact,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    count_evaluations_by_generation,
    format_signed_change,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.memory import (
    validate_generation_memory_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalMemoryOutputRejectedError,
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _primary_objective_name,
    _render_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.executor import (
    HierarchicalStageExecutor,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    EFFECT_HISTORY_LOOKBACK_GENS,
    render_algorithm_request_history,
    render_parameter_effect_history,
    render_prior_parameter_effects,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    GenerationMemoryRecord,
    PriorMemoryEntry,
)
from hypergoal.optimization.search.state import SearchState

_MEMORY_PRIOR_EFFECT_LIMIT = 16


def resolve_generation_memory(
    *,
    stage_executor: HierarchicalStageExecutor,
    state: SearchState,
    common_prompt_vars: Mapping[str, object],
    prior_memories: tuple[PriorMemoryEntry, ...],
    generation: int,
    gen_dir,
    now: str,
    cluster_assessment_summary: str,
    algorithm_assessment_summary: str,
    parameter_refinement_summary: str,
    cluster_trajectory_digest_text: str,
    algorithm_trajectory_digest_text: str,
    algorithm_coverage_text: str,
    nested_algorithm_ids: frozenset[str],
    observed_generation: int | None,
    generation_best_fitness: float | None,
    best_so_far_fitness: float | None,
) -> GenerationMemoryRecord:
    """Run the continuity/memory stage and return the record persisted for later generations.

    ``nested_algorithm_ids`` are the algorithms sampled only inside a host step, whose
    odds requests have no effect on their selection.

    Raises:
        HierarchicalMemoryOutputRejectedError: If the LLM output fails schema or content
            validation.
    """

    variables = {
        **common_prompt_vars,
        "generation_number": generation,
        "prior_memories_text": _render_prior_memories(
            prior_memories,
            current_generation=generation,
            objective_name=_primary_objective_name(state.objectives),
        ),
        "cluster_assessment_summary_text": cluster_assessment_summary,
        "algorithm_assessment_summary_text": algorithm_assessment_summary,
        "parameter_refinement_summary_text": parameter_refinement_summary,
        "cluster_trajectory_digest_text": cluster_trajectory_digest_text,
        "algorithm_trajectory_digest_text": algorithm_trajectory_digest_text,
        "algorithm_coverage_text": algorithm_coverage_text,
        "prior_realized_effects_text": render_prior_parameter_effects(
            gen_dir, generation, max_effects=_MEMORY_PRIOR_EFFECT_LIMIT
        ),
        "algorithm_effect_history_text": render_algorithm_request_history(
            gen_dir,
            generation,
            evaluation_counts=count_evaluations_by_generation(
                evidence
                for recent_generation in state.recent_generations(
                    EFFECT_HISTORY_LOOKBACK_GENS
                )
                for evidence in recent_generation.evidence
            ),
            nested_algorithm_ids=nested_algorithm_ids,
        ),
        "parameter_effect_history_text": render_parameter_effect_history(
            gen_dir, generation
        ),
        "generation_outcome_deltas_text": _render_generation_outcome_deltas_text(
            state=state
        ),
    }
    stage_dir = stage_dir_for(gen_dir, stage_name="generation_memory")
    write_input_artifact(
        stage_dir=stage_dir,
        payload={
            "cluster_assessment_summary": cluster_assessment_summary,
            "algorithm_assessment_summary": algorithm_assessment_summary,
            "parameter_refinement_summary": parameter_refinement_summary,
            "cluster_trajectory_digest_text": cluster_trajectory_digest_text,
            "algorithm_trajectory_digest_text": algorithm_trajectory_digest_text,
            "algorithm_coverage_text": algorithm_coverage_text,
            "prior_realized_effects_text": variables["prior_realized_effects_text"],
            "algorithm_effect_history_text": variables["algorithm_effect_history_text"],
            "parameter_effect_history_text": variables["parameter_effect_history_text"],
            "generation_outcome_deltas_text": variables[
                "generation_outcome_deltas_text"
            ],
            "prior_memories": [asdict(m) for m in prior_memories],
        },
    )
    try:
        payload = stage_executor.execute(
            stage_name="generation_memory",
            variables=variables,
            generation=generation,
            stage_dir=stage_dir,
            now=now,
            run_id=state.run_id,
        )
    except HyperpriorsSchemaValidationError as exc:
        raise _rejected_memory_output(exc) from exc
    try:
        record = parse_generation_memory_payload(
            payload=payload,
            cluster_assessment_summary=cluster_assessment_summary,
            algorithm_assessment_summary=algorithm_assessment_summary,
            parameter_refinement_summary=parameter_refinement_summary,
        )
    except HierarchicalStageValidationError as exc:
        raise _rejected_memory_output(exc) from exc
    return replace(
        record,
        observed_generation=observed_generation,
        generation_best_fitness=generation_best_fitness,
        best_so_far_fitness=best_so_far_fitness,
    )


def parse_generation_memory_payload(
    *,
    payload: Mapping[str, object],
    cluster_assessment_summary: str,
    algorithm_assessment_summary: str,
    parameter_refinement_summary: str,
) -> GenerationMemoryRecord:
    return validate_generation_memory_payload(
        payload=dict(payload),
        cluster_assessment_summary=cluster_assessment_summary,
        algorithm_assessment_summary=algorithm_assessment_summary,
        parameter_refinement_summary=parameter_refinement_summary,
    )


def _rejected_memory_output(
    exc: HyperpriorsSchemaValidationError | HierarchicalStageValidationError,
) -> HierarchicalMemoryOutputRejectedError:
    return HierarchicalMemoryOutputRejectedError(
        f"generation_memory output rejected ({type(exc).__name__}): {exc}",
        details={**exc.details, "rejected_by": type(exc).__name__},
    )


def _render_generation_outcome_deltas_text(*, state: SearchState) -> str:
    generations = tuple(state.generations)
    if len(generations) < 2:
        return (
            "Generation-over-generation outcome deltas:\n"
            "- No previous completed generation is available."
        )

    previous_generation = generations[-2]
    current_generation = generations[-1]
    previous_best_so_far = _best_so_far_until(generations[:-1])
    current_best_so_far = _best_so_far_until(generations)

    return "\n".join(
        (
            "Generation-over-generation outcome deltas "
            f"(gen {previous_generation.number} → gen {current_generation.number}):",
            "- best-so-far delta vs previous completed generation: "
            + _format_delta(current_best_so_far, previous_best_so_far),
            "- generation-best delta vs previous completed generation: "
            + _format_delta(
                _generation_best_fitness(current_generation),
                _generation_best_fitness(previous_generation),
            ),
            "- generation-mean delta vs previous completed generation: "
            + _format_delta(
                _generation_mean_fitness(current_generation),
                _generation_mean_fitness(previous_generation),
            ),
        )
    )


def _best_so_far_until(generations: tuple[Generation, ...]) -> float | None:
    best_values = [
        generation_best
        for generation in generations
        if (generation_best := _generation_best_fitness(generation)) is not None
    ]
    return max(best_values) if best_values else None


def _generation_best_fitness(generation: Generation) -> float | None:
    values = [
        float(evidence.fitness[0])
        for evidence in generation.evidence
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    return max(values) if values else None


def _generation_mean_fitness(generation: Generation) -> float | None:
    values = [
        float(evidence.fitness[0])
        for evidence in generation.evidence
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _format_delta(current: float | None, previous: float | None) -> str:
    if current is None or previous is None:
        return "unavailable"
    return f"{format_signed_change(current - previous)} ({previous:.3f}→{current:.3f})"
