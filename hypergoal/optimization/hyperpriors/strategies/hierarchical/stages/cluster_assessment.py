"""Stage-1 cluster assessment for hierarchical Hyperpriors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from hypergoal.optimization.hyperpriors.strategies.hierarchical.artifacts.audit import (
    stage_dir_for,
    write_input_artifact,
    write_stage_artifact,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.budgeting import (
    FocusedClusterInput,
    allocate_cluster_quotas,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    active_algorithms_in_pipeline_evidence,
    build_cluster_digest,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _best_fitness,
    _render_cluster_assessment_budget_text,
    _render_coarse_search_state_text,
    _primary_objective_name,
    _render_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.executor import (
    HierarchicalStageExecutor,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.cluster_assessment_normalization import (
    ClusterAssessmentNormalizationResult,
    normalize_cluster_assessment_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    render_cluster_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterAssessmentDecision,
    ClusterInventorySurface,
    ExcludedCluster,
    ExploratoryCluster,
    PriorMemoryEntry,
)
from hypergoal.optimization.search.state import SearchState

_EXPLORATORY_ALGORITHM_QUOTA = 2
_EXPLORATORY_PARAMETER_QUOTA = 0


def resolve_cluster_assessment(
    *,
    stage_executor: HierarchicalStageExecutor,
    state: SearchState,
    cluster_inventory: ClusterInventorySurface,
    semantic_type_glossary: Mapping[str, object],
    evidence_window: tuple[object, ...],
    common_prompt_vars: Mapping[str, object],
    prior_memories: tuple[PriorMemoryEntry, ...],
    generation: int,
    gen_dir,
    now: str,
    max_algorithm_actions: int,
    max_parameter_actions: int,
    max_focused_clusters: int,
) -> ClusterAssessmentDecision:
    """Run Stage 1 and return the focused-cluster decision."""

    known_cluster_ids = tuple(
        cluster.cluster_id for cluster in cluster_inventory.clusters
    )
    cluster_digest = build_cluster_digest(
        evidence_window=evidence_window,
        clusters=cluster_inventory.clusters,
        all_evidence=tuple(
            evidence
            for completed_generation in state.generations
            for evidence in completed_generation.evidence
        ),
    )
    coarse_state = _build_coarse_search_state(
        state=state,
        cluster_inventory=cluster_inventory,
    )
    variables = {
        **common_prompt_vars,
        "generation_number": generation,
        "budgets_text": _render_cluster_assessment_budget_text(
            max_algorithm_actions=max_algorithm_actions,
            max_parameter_actions=max_parameter_actions,
            max_focused_clusters=max_focused_clusters,
        ),
        "prior_memories_text": _render_prior_memories(
            prior_memories,
            current_generation=generation,
            objective_name=_primary_objective_name(state.objectives),
        ),
        "cluster_cards_text": render_cluster_cards_text(
            cluster_inventory,
            semantic_type_glossary=dict(semantic_type_glossary),
            cluster_digest=cluster_digest,
        ),
        "coarse_search_state_text": _render_coarse_search_state_text(coarse_state),
    }
    stage_dir = stage_dir_for(gen_dir, stage_name="cluster_assessment")
    write_input_artifact(
        stage_dir=stage_dir,
        payload={
            "cluster_inventory": cluster_inventory_payload(cluster_inventory),
            "cluster_evidence_digest": cluster_digest,
            "coarse_probability_model_state": coarse_state,
            "prior_memories": [asdict(m) for m in prior_memories],
        },
    )
    payload = stage_executor.execute(
        stage_name="cluster_assessment",
        variables=variables,
        generation=generation,
        stage_dir=stage_dir,
        now=now,
        run_id=state.run_id,
    )
    normalization = normalize_cluster_assessment_payload(
        payload=payload,
        known_cluster_ids=known_cluster_ids,
        max_focused_clusters=max_focused_clusters,
        max_algorithm_actions=max_algorithm_actions,
        max_parameter_actions=max_parameter_actions,
    )
    _write_normalization_artifacts(
        stage_executor=stage_executor,
        stage_dir=stage_dir,
        normalization=normalization,
    )
    normalized_payload = normalization.normalized_payload
    focused_raw = normalized_payload.get("focused_clusters")
    exploratory_raw = normalized_payload.get("exploratory_clusters")
    if (
        isinstance(focused_raw, list)
        and isinstance(exploratory_raw, list)
        and len(focused_raw) == 0
        and len(exploratory_raw) == 0
    ):
        raise HierarchicalStageValidationError(
            "cluster_assessment normalization left no usable focused or exploratory routing.",
        )
    decision = parse_cluster_assessment_payload(
        payload=normalized_payload,
        known_cluster_ids=known_cluster_ids,
        max_focused_clusters=max_focused_clusters,
        max_algorithm_actions=max_algorithm_actions,
        max_parameter_actions=max_parameter_actions,
    )
    if stage_dir is not None:
        write_stage_artifact(
            stage_dir / "decision.json",
            cluster_assessment_payload(decision),
        )
    return decision


def cluster_inventory_payload(surface: ClusterInventorySurface) -> dict[str, object]:
    return {
        "run_id": surface.run_id,
        "generation": surface.generation,
        "clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "normalized_input_types": list(cluster.normalized_input_types),
                "normalized_output_type": cluster.normalized_output_type,
                "algorithm_ids": list(cluster.algorithm_ids),
                "reachable_from_root": cluster.reachable_from_root,
                "can_reach_end": cluster.can_reach_end,
                "min_depth_from_root": cluster.min_depth_from_root,
                "min_depth_to_end": cluster.min_depth_to_end,
                "nested_selectors": [
                    {
                        "host_algorithm_id": ref.host_algorithm_id,
                        "selector": ref.selector,
                        "gate": ref.gate,
                    }
                    for ref in cluster.nested_selectors
                ],
            }
            for cluster in surface.clusters
        ],
    }


def cluster_assessment_payload(
    decision: ClusterAssessmentDecision,
) -> dict[str, object]:
    return {
        "reasoning": decision.reasoning,
        "focused_clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "priority_ratio": cluster.priority_ratio,
                "rationale": cluster.rationale,
                "algorithm_quota": cluster.algorithm_quota,
                "parameter_quota": cluster.parameter_quota,
            }
            for cluster in decision.focused_clusters
        ],
        "exploratory_clusters": [
            {"cluster_id": cluster.cluster_id, "rationale": cluster.rationale}
            for cluster in decision.exploratory_clusters
        ],
        "excluded_clusters": [
            {"cluster_id": cluster.cluster_id, "rationale": cluster.rationale}
            for cluster in decision.excluded_clusters
        ],
        "cluster_assessment_summary": decision.cluster_assessment_summary,
        "confidence": decision.confidence,
    }


def _write_normalization_artifacts(
    *,
    stage_executor: HierarchicalStageExecutor,
    stage_dir,
    normalization: ClusterAssessmentNormalizationResult,
) -> None:
    if not (
        normalization.changed
        and stage_executor.config.audit_enabled
        and stage_executor.config.audit_capture_llm_io
        and stage_dir is not None
    ):
        return
    write_stage_artifact(
        stage_dir / "llm_response_normalized.json",
        normalization.normalized_payload,
    )
    if normalization.report is not None:
        write_stage_artifact(
            stage_dir / "llm_normalization_report.json",
            normalization.report,
        )


def parse_cluster_assessment_payload(
    *,
    payload: Mapping[str, object],
    known_cluster_ids: tuple[str, ...],
    max_focused_clusters: int,
    max_algorithm_actions: int,
    max_parameter_actions: int,
) -> ClusterAssessmentDecision:
    reasoning = payload.get("reasoning")
    focused_raw = payload.get("focused_clusters")
    exploratory_raw = payload.get("exploratory_clusters")
    excluded_raw = payload.get("excluded_clusters")
    summary = payload.get("cluster_assessment_summary")
    confidence = payload.get("confidence")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise HierarchicalStageValidationError(
            "cluster_assessment reasoning must be a non-empty string.",
        )
    if (
        not isinstance(focused_raw, list)
        or not isinstance(exploratory_raw, list)
        or not isinstance(excluded_raw, list)
    ):
        raise HierarchicalStageValidationError(
            "cluster_assessment payload must include focused_clusters, exploratory_clusters, and excluded_clusters arrays.",
            details={"payload": dict(payload)},
        )
    if not isinstance(summary, str) or not summary.strip():
        raise HierarchicalStageValidationError(
            "cluster_assessment_summary must be a non-empty string.",
        )
    if not isinstance(confidence, (int, float)):
        raise HierarchicalStageValidationError(
            "cluster_assessment confidence must be numeric.",
        )
    focused_inputs: list[FocusedClusterInput] = []
    seen: set[str] = set()
    for item in focused_raw:
        if not isinstance(item, Mapping):
            raise HierarchicalStageValidationError(
                "focused_clusters entries must be objects.",
            )
        cluster_id = item.get("cluster_id")
        priority_ratio = item.get("priority_ratio")
        rationale = item.get("rationale")
        if not isinstance(cluster_id, str) or cluster_id not in known_cluster_ids:
            raise HierarchicalStageValidationError(
                "cluster_assessment referenced an unknown focused cluster_id.",
                details={"cluster_id": cluster_id},
            )
        if cluster_id in seen:
            raise HierarchicalStageValidationError(
                "cluster_assessment duplicated a focused cluster_id.",
                details={"cluster_id": cluster_id},
            )
        seen.add(cluster_id)
        if not isinstance(priority_ratio, (int, float)):
            raise HierarchicalStageValidationError(
                "focused cluster priority_ratio must be numeric.",
                details={"cluster_id": cluster_id},
            )
        if not isinstance(rationale, str) or not rationale.strip():
            raise HierarchicalStageValidationError(
                "focused cluster rationale must be a non-empty string.",
                details={"cluster_id": cluster_id},
            )
        focused_inputs.append(
            FocusedClusterInput(
                cluster_id=cluster_id,
                priority_ratio=float(priority_ratio),
                rationale=rationale.strip(),
            )
        )
    if len(focused_inputs) > max_focused_clusters:
        raise HierarchicalStageValidationError(
            "cluster_assessment exceeded max_focused_clusters.",
            details={
                "max_focused_clusters": max_focused_clusters,
                "focused_clusters": [cluster.cluster_id for cluster in focused_inputs],
            },
        )
    exploratory_clusters: list[ExploratoryCluster] = []
    for item in exploratory_raw:
        if not isinstance(item, Mapping):
            raise HierarchicalStageValidationError(
                "exploratory_clusters entries must be objects.",
            )
        cluster_id = item.get("cluster_id")
        rationale = item.get("rationale")
        if not isinstance(cluster_id, str) or cluster_id not in known_cluster_ids:
            raise HierarchicalStageValidationError(
                "cluster_assessment referenced an unknown exploratory cluster_id.",
                details={"cluster_id": cluster_id},
            )
        if cluster_id in seen:
            raise HierarchicalStageValidationError(
                "cluster_assessment emitted the same cluster in multiple routing outputs.",
                details={"cluster_id": cluster_id},
            )
        seen.add(cluster_id)
        if not isinstance(rationale, str) or not rationale.strip():
            raise HierarchicalStageValidationError(
                "exploratory cluster rationale must be a non-empty string.",
                details={"cluster_id": cluster_id},
            )
        exploratory_clusters.append(
            ExploratoryCluster(
                cluster_id=cluster_id,
                rationale=rationale.strip(),
                algorithm_quota=_EXPLORATORY_ALGORITHM_QUOTA,
                parameter_quota=_EXPLORATORY_PARAMETER_QUOTA,
            )
        )

    excluded_clusters: list[ExcludedCluster] = []
    for item in excluded_raw:
        if not isinstance(item, Mapping):
            raise HierarchicalStageValidationError(
                "excluded_clusters entries must be objects.",
            )
        cluster_id = item.get("cluster_id")
        rationale = item.get("rationale")
        if not isinstance(cluster_id, str) or cluster_id not in known_cluster_ids:
            raise HierarchicalStageValidationError(
                "cluster_assessment referenced an unknown excluded cluster_id.",
                details={"cluster_id": cluster_id},
            )
        if cluster_id in seen:
            raise HierarchicalStageValidationError(
                "cluster_assessment emitted the same cluster in focused and excluded outputs.",
                details={"cluster_id": cluster_id},
            )
        seen.add(cluster_id)
        if not isinstance(rationale, str) or not rationale.strip():
            raise HierarchicalStageValidationError(
                "excluded cluster rationale must be a non-empty string.",
                details={"cluster_id": cluster_id},
            )
        excluded_clusters.append(
            ExcludedCluster(cluster_id=cluster_id, rationale=rationale.strip())
        )
    if seen != set(known_cluster_ids):
        raise HierarchicalStageValidationError(
            "cluster_assessment must cover every cluster exactly once.",
            details={
                "covered_clusters": sorted(seen),
                "known_cluster_ids": sorted(known_cluster_ids),
            },
        )
    exploratory_budget = sum(
        cluster.algorithm_quota for cluster in exploratory_clusters
    )
    remaining_algorithm_budget = max_algorithm_actions - exploratory_budget
    if remaining_algorithm_budget < 0:
        raise HierarchicalStageValidationError(
            "cluster_assessment exploratory_clusters exceeded max_algorithm_actions.",
            details={
                "max_algorithm_actions": max_algorithm_actions,
                "exploratory_algorithm_budget": exploratory_budget,
            },
        )
    focused_clusters = (
        allocate_cluster_quotas(
            focused_clusters=tuple(focused_inputs),
            max_algorithm_actions=remaining_algorithm_budget,
            max_parameter_actions=max_parameter_actions,
        )
        if focused_inputs
        else ()
    )
    return ClusterAssessmentDecision(
        reasoning=reasoning.strip(),
        focused_clusters=focused_clusters,
        exploratory_clusters=tuple(exploratory_clusters),
        excluded_clusters=tuple(excluded_clusters),
        cluster_assessment_summary=summary.strip(),
        confidence=float(confidence),
    )


def _build_coarse_search_state(
    *,
    state: SearchState,
    cluster_inventory: ClusterInventorySurface,
) -> dict[str, object]:
    all_evidence = tuple(
        evidence
        for completed_generation in state.generations
        for evidence in completed_generation.evidence
    )
    best_fitness = _best_fitness(all_evidence)
    best_found_generation: int | None = None
    evaluations_since_last_improvement = 0
    if best_fitness is not None:
        running_best: float | None = None
        last_improvement_generation: int | None = None
        for generation in state.generations:
            generation_best = _best_fitness(generation.evidence)
            if generation_best is None:
                continue
            if running_best is None or generation_best > running_best:
                running_best = generation_best
                last_improvement_generation = generation.number
        best_found_generation = last_improvement_generation
        if last_improvement_generation is not None:
            evaluations_since_last_improvement = sum(
                len(generation.evidence)
                for generation in state.generations
                if generation.number > last_improvement_generation
            )
    last_completed_generation = (
        state.generations[-1].number if len(state.generations) > 0 else None
    )
    plateau_generations = (
        max(0, last_completed_generation - best_found_generation)
        if (
            isinstance(last_completed_generation, int)
            and isinstance(best_found_generation, int)
        )
        else 0
    )
    active_algorithm_ids = {
        algorithm_id
        for cluster in cluster_inventory.clusters
        for algorithm_id in cluster.algorithm_ids
    }
    evaluated_algorithm_ids = {
        algorithm_id
        for evidence in all_evidence
        for parsed_algorithm_id in active_algorithms_in_pipeline_evidence(evidence)
        for algorithm_id in active_algorithm_ids
        if algorithm_id == parsed_algorithm_id
    }
    coverage_active = len(active_algorithm_ids)
    coverage_evaluated = len(evaluated_algorithm_ids)
    coverage_pct = (
        (coverage_evaluated / coverage_active) * 100.0 if coverage_active > 0 else 0.0
    )
    return {
        "best_fitness": best_fitness,
        "best_found_generation": best_found_generation,
        "consecutive_generations_without_improvement": plateau_generations,
        "evaluations_since_last_improvement": evaluations_since_last_improvement,
        "algorithm_coverage_evaluated": coverage_evaluated,
        "algorithm_coverage_active": coverage_active,
        "algorithm_coverage_pct": coverage_pct,
    }
