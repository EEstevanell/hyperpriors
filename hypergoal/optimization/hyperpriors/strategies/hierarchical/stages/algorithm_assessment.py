"""Stage-2 algorithm assessment for hierarchical Hyperpriors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict

from hypergoal.optimization.hyperpriors.actions.types import ActionSurfaceIndex
from hypergoal.optimization.hyperpriors.actions.proposal_validation import (
    validate_action_confidence,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.artifacts.audit import (
    stage_dir_for,
    write_input_artifact,
    write_stage_artifact,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    build_algorithm_summaries,
    count_evaluations_by_generation,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _render_algorithm_quota_text,
    _primary_objective_name,
    _render_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.executor import (
    HierarchicalStageExecutor,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    build_algorithm_assessment_surface,
    build_parameter_refinement_surface,
    render_algorithm_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    load_algorithm_odds_requests,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessment,
    AlgorithmAssessmentDecision,
    ClusterDescriptor,
    ExploratoryCluster,
    FocusedCluster,
    PriorMemoryEntry,
    RejectedAlgorithmAssessment,
)
from hypergoal.optimization.search.state import SearchState


def resolve_algorithm_assessment(
    *,
    stage_executor: HierarchicalStageExecutor,
    state: SearchState,
    cluster: ClusterDescriptor,
    focused_cluster: FocusedCluster | ExploratoryCluster,
    full_surface: ActionSurfaceIndex,
    evidence_window: tuple[object, ...],
    common_prompt_vars: Mapping[str, object],
    prior_memories: tuple[PriorMemoryEntry, ...],
    cluster_assessment_summary: str,
    generation: int,
    gen_dir,
    now: str,
) -> AlgorithmAssessmentDecision:
    """Run Stage 2 for one focused cluster."""

    surface_payload = build_algorithm_assessment_surface(
        cluster=cluster,
        full_surface=full_surface,
    )
    algorithm_evidence = build_algorithm_summaries(
        evidence_window=evidence_window,
        cluster=cluster,
        all_evidence=tuple(
            evidence
            for completed_generation in state.generations
            for evidence in completed_generation.evidence
        ),
        exclude_inactive_nested=True,
        attribute_failures=True,
    )
    cluster_parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=cluster.algorithm_ids,
    )
    evaluation_counts = count_evaluations_by_generation(evidence_window)
    algorithm_odds_requests = load_algorithm_odds_requests(
        gen_dir, generations=evaluation_counts
    )

    variables = {
        **common_prompt_vars,
        "generation_number": generation,
        "cluster_id": cluster.cluster_id,
        "algorithm_quota_text": _render_algorithm_quota_text(
            algorithm_quota=focused_cluster.algorithm_quota
        ),
        "prior_memories_text": _render_prior_memories(
            prior_memories,
            current_generation=generation,
            objective_name=_primary_objective_name(state.objectives),
        ),
        "cluster_assessment_summary_text": cluster_assessment_summary,
        "algorithm_cards_text": render_algorithm_cards_text(
            surface=surface_payload,
            parameter_surface=cluster_parameter_surface,
            algorithm_evidence=algorithm_evidence,
            evaluation_counts=evaluation_counts,
            algorithm_odds_requests=algorithm_odds_requests,
            cluster=cluster,
        ),
    }
    stage_dir = stage_dir_for(
        gen_dir,
        stage_name="algorithm_assessment",
        cluster_id=cluster.cluster_id,
    )
    write_input_artifact(
        stage_dir=stage_dir,
        payload={
            "cluster_assessment_summary": cluster_assessment_summary,
            "prior_memories": [asdict(m) for m in prior_memories],
            "algorithm_evidence": list(algorithm_evidence),
            "evidence_window": [
                {
                    "generation": generation_number,
                    "evaluations": counts.total,
                    "evaluations_by_algorithm": dict(counts.by_algorithm),
                }
                for generation_number, counts in evaluation_counts.items()
            ],
            "algorithm_odds_requests": {
                algorithm_id: [asdict(request) for request in requests]
                for algorithm_id, requests in algorithm_odds_requests.items()
            },
            "surface": surface_payload,
        },
    )
    payload = stage_executor.execute(
        stage_name="algorithm_assessment",
        variables=variables,
        generation=generation,
        stage_dir=stage_dir,
        now=now,
        run_id=state.run_id,
        post_schema_validator=_algorithm_assessment_semantic_validator(
            cluster_id=cluster.cluster_id,
            algorithm_ids=cluster.algorithm_ids,
        ),
    )
    decision = parse_algorithm_assessment_payload(
        payload=payload,
        cluster_id=cluster.cluster_id,
        algorithm_ids=cluster.algorithm_ids,
    )
    if stage_dir is not None:
        write_stage_artifact(
            stage_dir / "decision.json",
            algorithm_assessment_payload(decision),
        )
    return decision


def algorithm_assessment_payload(
    decision: AlgorithmAssessmentDecision,
) -> dict[str, object]:
    return {
        "reasoning": decision.reasoning,
        "cluster_id": decision.cluster_id,
        "algorithm_assessments": [
            {
                "algorithm_id": assessment.algorithm_id,
                "verdict": assessment.verdict,
                "strength": assessment.strength,
                "confidence": assessment.confidence,
                "rationale": assessment.rationale,
            }
            for assessment in decision.algorithm_assessments
        ],
        "accepted_assessment_count": len(decision.algorithm_assessments),
        "rejected_assessment_count": len(decision.rejected_assessments),
        "all_assessments_rejected": (
            len(decision.algorithm_assessments) == 0
            and len(decision.rejected_assessments) > 0
        ),
        "rejected_assessments": [
            asdict(assessment) for assessment in decision.rejected_assessments
        ],
        "algorithm_assessment_summary": decision.algorithm_assessment_summary,
        "confidence": decision.confidence,
    }


def parse_algorithm_assessment_payload(
    *,
    payload: Mapping[str, object],
    cluster_id: str,
    algorithm_ids: tuple[str, ...],
) -> AlgorithmAssessmentDecision:
    reasoning, items, summary, confidence = _parse_algorithm_assessment_header(payload)
    seen: set[str] = set()
    assessments: list[AlgorithmAssessment] = []
    rejected_assessments: list[RejectedAlgorithmAssessment] = []
    for item in items:
        assessment, rejected = _try_parse_algorithm_assessment_entry(
            item=item,
            algorithm_ids=algorithm_ids,
            seen=seen,
        )
        if rejected is not None:
            rejected_assessments.append(rejected)
            continue
        assert assessment is not None
        assessments.append(assessment)
    return AlgorithmAssessmentDecision(
        reasoning=reasoning.strip(),
        cluster_id=cluster_id,
        algorithm_assessments=tuple(assessments),
        algorithm_assessment_summary=summary.strip(),
        confidence=float(confidence),
        rejected_assessments=tuple(rejected_assessments),
    )


def _parse_algorithm_assessment_header(
    payload: Mapping[str, object],
) -> tuple[str, list[object], str, float]:
    reasoning = payload.get("reasoning")
    items = payload.get("algorithm_assessments")
    summary = payload.get("algorithm_assessment_summary")
    confidence = payload.get("confidence")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise HierarchicalStageValidationError(
            "algorithm_assessment reasoning must be a non-empty string.",
        )
    if not isinstance(items, list):
        raise HierarchicalStageValidationError(
            "algorithm_assessment payload must include an algorithm_assessments array.",
            details={"payload": dict(payload)},
        )
    if not isinstance(summary, str) or not summary.strip():
        raise HierarchicalStageValidationError(
            "algorithm_assessment_summary must be a non-empty string.",
        )
    if not isinstance(confidence, (int, float)):
        raise HierarchicalStageValidationError(
            "algorithm_assessment confidence must be numeric.",
        )
    return reasoning, items, summary, float(confidence)


def _algorithm_assessment_semantic_validator(
    *,
    cluster_id: str,
    algorithm_ids: tuple[str, ...],
) -> Callable[[dict[str, object]], None]:
    def validate(payload: dict[str, object]) -> None:
        try:
            _ = parse_algorithm_assessment_payload(
                payload=payload,
                cluster_id=cluster_id,
                algorithm_ids=algorithm_ids,
            )
        except HierarchicalStageValidationError as exc:
            raise HyperpriorsSchemaValidationError(
                f"stage=algorithm_assessment semantic validation failed: {exc}",
                details={
                    "stage": "algorithm_assessment",
                    "semantic_validation_error": str(exc),
                    **exc.details,
                },
            ) from exc

    return validate


def _algorithm_assessment_partial_error_message(
    rejected_assessments: tuple[RejectedAlgorithmAssessment, ...],
) -> str:
    examples = []
    for rejected in rejected_assessments[:3]:
        algorithm_id = rejected.details.get("algorithm_id")
        examples.append(
            f"algorithm_assessments algorithm_id={algorithm_id!r} "
            f"reason={rejected.reason}"
        )
    sample = "; ".join(examples) if examples else "unknown invalid assessment"
    return (
        "stage=algorithm_assessment semantic validation failed: "
        f"{sample}. Remove or correct invalid entries and keep valid entries unchanged."
    )


def _try_parse_algorithm_assessment_entry(
    *,
    item: object,
    algorithm_ids: tuple[str, ...],
    seen: set[str],
) -> tuple[AlgorithmAssessment | None, RejectedAlgorithmAssessment | None]:
    if not isinstance(item, Mapping):
        return (
            None,
            RejectedAlgorithmAssessment(
                assessment={"raw_value": item},
                reason="malformed_assessment",
                details={
                    "message": "algorithm_assessments entries must be objects.",
                },
            ),
        )
    assessment_payload = dict(item)
    algorithm_id = assessment_payload.get("algorithm_id")
    verdict = assessment_payload.get("verdict")
    strength = assessment_payload.get("strength")
    entry_confidence = assessment_payload.get("confidence")
    rationale = assessment_payload.get("rationale")
    if not isinstance(algorithm_id, str) or algorithm_id not in algorithm_ids:
        return (
            None,
            RejectedAlgorithmAssessment(
                assessment=assessment_payload,
                reason="unknown_algorithm",
                details={
                    "algorithm_id": algorithm_id,
                    "message": (
                        "algorithm_assessment referenced an unknown algorithm_id."
                    ),
                },
            ),
        )
    if algorithm_id in seen:
        return (
            None,
            RejectedAlgorithmAssessment(
                assessment=assessment_payload,
                reason="duplicate_algorithm_id",
                details={
                    "algorithm_id": algorithm_id,
                    "message": "algorithm_assessment duplicated an algorithm_id.",
                },
            ),
        )
    if verdict not in {"exploit", "explore", "rescue", "avoid", "neutral"}:
        return (
            None,
            RejectedAlgorithmAssessment(
                assessment=assessment_payload,
                reason="invalid_verdict",
                details={
                    "algorithm_id": algorithm_id,
                    "verdict": verdict,
                    "message": (
                        "algorithm_assessment verdict must be from the closed set."
                    ),
                },
            ),
        )
    if not isinstance(entry_confidence, (int, float)):
        return (
            None,
            RejectedAlgorithmAssessment(
                assessment=assessment_payload,
                reason="invalid_confidence",
                details={
                    "algorithm_id": algorithm_id,
                    "confidence": entry_confidence,
                    "message": "algorithm_assessment confidence must be numeric.",
                },
            ),
        )
    confidence_issue = validate_action_confidence(confidence=float(entry_confidence))
    if confidence_issue is not None:
        return (
            None,
            RejectedAlgorithmAssessment(
                assessment=assessment_payload,
                reason="invalid_confidence",
                details={
                    "algorithm_id": algorithm_id,
                    **confidence_issue.details,
                    "message": (
                        "algorithm_assessment confidence must stay within [0.0, 1.0]."
                    ),
                },
            ),
        )
    if verdict == "neutral":
        if strength is not None:
            return (
                None,
                RejectedAlgorithmAssessment(
                    assessment=assessment_payload,
                    reason="invalid_field",
                    details={
                        "algorithm_id": algorithm_id,
                        "strength": strength,
                        "message": (
                            "neutral algorithm assessments must set strength to null."
                        ),
                    },
                ),
            )
        if rationale is not None and not isinstance(rationale, str):
            return (
                None,
                RejectedAlgorithmAssessment(
                    assessment=assessment_payload,
                    reason="invalid_field",
                    details={
                        "algorithm_id": algorithm_id,
                        "rationale": rationale,
                        "message": "neutral rationale must be null or a string.",
                    },
                ),
            )
        parsed_rationale = None if rationale is None else rationale.strip() or None
        parsed_strength = None
    else:
        if strength not in {"weak", "moderate", "strong"}:
            return (
                None,
                RejectedAlgorithmAssessment(
                    assessment=assessment_payload,
                    reason="missing_strength",
                    details={
                        "algorithm_id": algorithm_id,
                        "strength": strength,
                        "message": (
                            "non-neutral algorithm assessments require a shipped "
                            "semantic strength."
                        ),
                    },
                ),
            )
        if not isinstance(rationale, str) or not rationale.strip():
            return (
                None,
                RejectedAlgorithmAssessment(
                    assessment=assessment_payload,
                    reason="missing_rationale",
                    details={
                        "algorithm_id": algorithm_id,
                        "verdict": verdict,
                        "message": (
                            "non-neutral algorithm assessments require a rationale."
                        ),
                    },
                ),
            )
        parsed_rationale = rationale.strip()
        parsed_strength = strength
    seen.add(algorithm_id)
    return (
        AlgorithmAssessment(
            algorithm_id=algorithm_id,
            verdict=verdict,
            strength=parsed_strength,
            confidence=float(entry_confidence),
            rationale=parsed_rationale,
        ),
        None,
    )
