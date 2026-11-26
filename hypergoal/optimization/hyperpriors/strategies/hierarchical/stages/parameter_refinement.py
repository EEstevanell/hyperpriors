"""Stage-3 parameter refinement for hierarchical Hyperpriors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict
import math

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
    SemanticStrength,
)
from hypergoal.optimization.hyperpriors.actions.proposal_validation import (
    validate_action_confidence,
    validate_boolean_prior_value,
    validate_categorical_option_label,
    validate_numeric_clamp_values,
    validate_numeric_prior_values,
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
    build_parameter_evidence_projection,
    generation_span,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _render_parameter_quota_text,
    _primary_objective_name,
    _render_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.algorithm_assessment import (
    algorithm_assessment_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.executor import (
    HierarchicalStageExecutor,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    build_parameter_refinement_surface,
    render_parameter_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.builders import (
    NumericValueType,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessmentDecision,
    BooleanPriorActionProposal,
    CategoricalParameterActionProposal,
    ClampNumericActionProposal,
    FocusedCluster,
    NumericDiversifyActionProposal,
    NumericPriorActionProposal,
    ParameterActionProposal,
    ParameterActionRejectionReason,
    ParameterRefinementDecision,
    PriorMemoryEntry,
    RejectedParameterAction,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    render_prior_parameter_effects,
)
from hypergoal.optimization.search.state import SearchState


def resolve_parameter_refinement(
    *,
    stage_executor: HierarchicalStageExecutor,
    state: SearchState,
    focused_cluster: FocusedCluster,
    algorithm_decision: AlgorithmAssessmentDecision,
    full_surface: ActionSurfaceIndex,
    numeric_value_types: Mapping[str, NumericValueType],
    evidence_window: tuple[object, ...],
    common_prompt_vars: Mapping[str, object],
    prior_memories: tuple[PriorMemoryEntry, ...],
    cluster_assessment_summary: str,
    generation: int,
    gen_dir,
    now: str,
    max_rendered_parameters: int,
    max_rendered_traces: int,
) -> ParameterRefinementDecision:
    """Run Stage 3 for one focused cluster with eligible Stage-2 algorithms."""

    eligible_algorithm_ids = algorithm_decision.eligible_algorithm_ids
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=eligible_algorithm_ids,
    )
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=evidence_window,
        surface=parameter_surface,
        eligible_algorithm_ids=eligible_algorithm_ids,
        exclude_inactive_nested=True,
        attribute_failures=True,
        all_evidence=tuple(
            evidence
            for completed_generation in state.generations
            for evidence in completed_generation.evidence
        ),
    )
    verdict_by_algorithm = {
        assessment.algorithm_id: assessment.verdict
        for assessment in algorithm_decision.algorithm_assessments
    }
    prior_parameter_effects_by_algorithm = {
        algorithm_id: render_prior_parameter_effects(
            gen_dir, generation, max_effects=None, owner=algorithm_id
        )
        for algorithm_id in eligible_algorithm_ids
    }
    variables = {
        **common_prompt_vars,
        "generation_number": generation,
        "parameter_quota_text": _render_parameter_quota_text(
            parameter_quota=focused_cluster.parameter_quota
        ),
        "prior_memories_text": _render_prior_memories(
            prior_memories,
            current_generation=generation,
            objective_name=_primary_objective_name(state.objectives),
        ),
        "cluster_rationale_text": cluster_assessment_summary,
        "algorithm_assessment_summary_text": (
            algorithm_decision.algorithm_assessment_summary
        ),
        "parameter_cards_text": render_parameter_cards_text(
            surface=parameter_surface,
            base_model=state.base_model,
            parameter_evidence=parameter_evidence,
            prior_parameter_effects_by_algorithm=prior_parameter_effects_by_algorithm,
            verdict_by_algorithm=verdict_by_algorithm,
            max_rendered_parameters=max_rendered_parameters,
            max_rendered_traces=max_rendered_traces,
            numeric_value_types=numeric_value_types,
            evidence_window_span=generation_span(evidence_window),
        ),
    }
    stage_dir = stage_dir_for(
        gen_dir,
        stage_name="parameter_refinement",
        cluster_id=focused_cluster.cluster_id,
    )
    write_input_artifact(
        stage_dir=stage_dir,
        payload={
            "cluster_assessment_summary": cluster_assessment_summary,
            "algorithm_assessment": algorithm_assessment_payload(algorithm_decision),
            "parameter_evidence": parameter_evidence,
        },
    )
    payload = stage_executor.execute(
        stage_name="parameter_refinement",
        variables=variables,
        generation=generation,
        stage_dir=stage_dir,
        now=now,
        run_id=state.run_id,
        post_schema_validator=_parameter_refinement_semantic_validator(
            cluster_id=focused_cluster.cluster_id,
            surface=parameter_surface,
        ),
    )
    decision = parse_parameter_refinement_payload(
        payload=payload,
        cluster_id=focused_cluster.cluster_id,
        surface=parameter_surface,
    )
    if stage_dir is not None:
        write_stage_artifact(
            stage_dir / "decision.json",
            parameter_refinement_payload(decision),
        )
    return decision


def parameter_refinement_payload(
    decision: ParameterRefinementDecision,
) -> dict[str, object]:
    return {
        "reasoning": decision.reasoning,
        "cluster_id": decision.cluster_id,
        "actions": [asdict(action) for action in decision.actions],
        "accepted_action_count": len(decision.actions),
        "rejected_action_count": len(decision.rejected_actions),
        "coerced_action_count": len(decision.coerced_actions),
        "all_actions_rejected": (
            len(decision.actions) == 0 and len(decision.rejected_actions) > 0
        ),
        "rejected_actions": [asdict(action) for action in decision.rejected_actions],
        "coerced_actions": [
            {
                "original_action": coercion.original_action,
                "coerced_action": asdict(coercion.coerced_action),
                "reason": coercion.reason,
                "details": coercion.details,
            }
            for coercion in decision.coerced_actions
        ],
        "parameter_refinement_summary": decision.parameter_refinement_summary,
        "confidence": decision.confidence,
    }


def parse_parameter_refinement_payload(
    *,
    payload: Mapping[str, object],
    cluster_id: str,
    surface: ActionSurfaceIndex,
) -> ParameterRefinementDecision:
    (
        reasoning,
        categorical_actions,
        numeric_prior_actions,
        numeric_diversify_actions,
        numeric_clamps,
        boolean_prior_actions,
        summary,
        confidence,
    ) = _parse_parameter_refinement_header(payload)
    target_lookup = {target.target: target for target in surface.targets}
    proposals: list[ParameterActionProposal] = []
    rejected_actions: list[RejectedParameterAction] = []
    seen_categorical: set[tuple[str, str]] = set()
    for index, action in enumerate(categorical_actions):
        proposal, rejected = _try_parse_parameter_action(
            family="categorical_actions",
            action=action,
            index=index,
            parser=lambda candidate, idx: _parse_categorical_parameter_action(
                action=candidate,
                index=idx,
                target_lookup=target_lookup,
            ),
        )
        if rejected is not None:
            rejected_actions.append(rejected)
            continue
        assert proposal is not None
        dedupe_key = (proposal.target, proposal.option_label.strip().lower())
        if dedupe_key in seen_categorical:
            rejected_actions.append(
                RejectedParameterAction(
                    action=_action_payload_for_rejection(action),
                    reason="invalid_field",
                    details={
                        "family": "categorical_actions",
                        "index": index,
                        "target": proposal.target,
                        "option_label": proposal.option_label,
                        "message": (
                            "parameter_refinement emitted the same categorical "
                            "target + option more than once."
                        ),
                    },
                )
            )
            continue
        seen_categorical.add(dedupe_key)
        proposals.append(proposal)
    for index, action in enumerate(numeric_prior_actions):
        proposal, rejected = _try_parse_parameter_action(
            family="numeric_prior_actions",
            action=action,
            index=index,
            parser=lambda candidate, idx: _parse_numeric_prior_action(
                action=candidate,
                index=idx,
                target_lookup=target_lookup,
            ),
        )
        if rejected is not None:
            rejected_actions.append(rejected)
            continue
        assert proposal is not None
        proposals.append(proposal)
    for index, action in enumerate(numeric_diversify_actions):
        proposal, rejected = _try_parse_parameter_action(
            family="numeric_diversify_actions",
            action=action,
            index=index,
            parser=lambda candidate, idx: _parse_numeric_diversify_action(
                action=candidate,
                index=idx,
                target_lookup=target_lookup,
            ),
        )
        if rejected is not None:
            rejected_actions.append(rejected)
            continue
        assert proposal is not None
        proposals.append(proposal)
    for index, action in enumerate(numeric_clamps):
        proposal, rejected = _try_parse_parameter_action(
            family="numeric_clamps",
            action=action,
            index=index,
            parser=lambda candidate, idx: _parse_numeric_clamp_action(
                action=candidate,
                index=idx,
                target_lookup=target_lookup,
            ),
        )
        if rejected is not None:
            rejected_actions.append(rejected)
            continue
        assert proposal is not None
        proposals.append(proposal)
    for index, action in enumerate(boolean_prior_actions):
        proposal, rejected = _try_parse_parameter_action(
            family="boolean_prior_actions",
            action=action,
            index=index,
            parser=lambda candidate, idx: _parse_boolean_prior_action(
                action=candidate,
                index=idx,
                target_lookup=target_lookup,
            ),
        )
        if rejected is not None:
            rejected_actions.append(rejected)
            continue
        assert proposal is not None
        proposals.append(proposal)
    return ParameterRefinementDecision(
        reasoning=reasoning.strip(),
        cluster_id=cluster_id,
        actions=tuple(proposals),
        rejected_actions=tuple(rejected_actions),
        coerced_actions=(),
        parameter_refinement_summary=summary.strip(),
        confidence=float(confidence),
    )


def _parse_parameter_refinement_header(
    payload: Mapping[str, object],
) -> tuple[
    str,
    list[object],
    list[object],
    list[object],
    list[object],
    list[object],
    str,
    float,
]:
    reasoning = payload.get("reasoning")
    categorical_actions = payload.get("categorical_actions")
    numeric_prior_actions = payload.get("numeric_prior_actions")
    numeric_diversify_actions = payload.get("numeric_diversify_actions")
    numeric_clamps = payload.get("numeric_clamps")
    boolean_prior_actions = payload.get("boolean_prior_actions")
    summary = payload.get("parameter_refinement_summary")
    confidence = payload.get("confidence")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise HierarchicalStageValidationError(
            "parameter_refinement reasoning must be a non-empty string.",
        )
    if (
        not isinstance(categorical_actions, list)
        or not isinstance(numeric_prior_actions, list)
        or not isinstance(numeric_diversify_actions, list)
        or not isinstance(numeric_clamps, list)
        or not isinstance(boolean_prior_actions, list)
    ):
        raise HierarchicalStageValidationError(
            "parameter_refinement payload must include categorical_actions, numeric_prior_actions, numeric_diversify_actions, numeric_clamps, and boolean_prior_actions arrays.",
            details={"payload": dict(payload)},
        )
    if not isinstance(summary, str) or not summary.strip():
        raise HierarchicalStageValidationError(
            "parameter_refinement_summary must be a non-empty string.",
        )
    if not _is_real_number(confidence):
        raise HierarchicalStageValidationError(
            "parameter_refinement confidence must be numeric.",
        )
    return (
        reasoning,
        categorical_actions,
        numeric_prior_actions,
        numeric_diversify_actions,
        numeric_clamps,
        boolean_prior_actions,
        summary,
        float(confidence),
    )


def _parameter_refinement_semantic_validator(
    *,
    cluster_id: str,
    surface: ActionSurfaceIndex,
) -> Callable[[dict[str, object]], None]:
    def validate(payload: dict[str, object]) -> None:
        try:
            _ = parse_parameter_refinement_payload(
                payload=payload,
                cluster_id=cluster_id,
                surface=surface,
            )
        except HierarchicalStageValidationError as exc:
            raise HyperpriorsSchemaValidationError(
                f"stage=parameter_refinement semantic validation failed: {exc}",
                details={
                    "stage": "parameter_refinement",
                    "semantic_validation_error": str(exc),
                    **exc.details,
                },
            ) from exc

    return validate


def _parameter_refinement_partial_error_message(
    rejected_actions: tuple[RejectedParameterAction, ...],
) -> str:
    examples = []
    for rejected in rejected_actions[:3]:
        family = rejected.details.get("family")
        index = rejected.details.get("index")
        target = rejected.details.get("target")
        examples.append(f"{family}[{index}] target={target!r} reason={rejected.reason}")
    sample = "; ".join(examples) if examples else "unknown invalid entry"
    return (
        "stage=parameter_refinement semantic validation failed: "
        f"{sample}. Remove or correct invalid entries and keep valid entries unchanged."
    )


def _try_parse_parameter_action(
    *,
    family: str,
    action: object,
    index: int,
    parser: Callable[[object, int], ParameterActionProposal],
) -> tuple[ParameterActionProposal | None, RejectedParameterAction | None]:
    try:
        return parser(action, index), None
    except HierarchicalStageValidationError as exc:
        reason = exc.details.get("reason")
        rejection_reason: ParameterActionRejectionReason = (
            reason
            if isinstance(reason, str)
            and reason
            in {
                "malformed_action",
                "unknown_target",
                "forbidden_target",
                "missing_rationale",
                "missing_confidence",
                "invalid_confidence",
                "missing_strength",
                "missing_option_label",
                "unknown_option_label",
                "invalid_field",
                "kind_mismatch",
                "mean_oob",
                "dev_oob",
                "invalid_clamp",
                "diversify_range_oob",
                "p_true_oob",
                "unsupported_action_type",
            }
            else "invalid_field"
        )
        details = dict(exc.details)
        details.setdefault("family", family)
        details.setdefault("index", index)
        details.setdefault("message", str(exc))
        return (
            None,
            RejectedParameterAction(
                action=_action_payload_for_rejection(action),
                reason=rejection_reason,
                details=details,
            ),
        )


def _action_payload_for_rejection(action: object) -> dict[str, object]:
    if isinstance(action, Mapping):
        return dict(action)
    return {"raw_value": action}


def _parse_categorical_parameter_action(
    *,
    action: object,
    index: int,
    target_lookup: Mapping[str, object],
) -> CategoricalParameterActionProposal:
    action_payload, target_name, target, rationale_text, confidence = (
        _parse_action_header(
            action=action,
            family="categorical_actions",
            index=index,
            target_lookup=target_lookup,
        )
    )
    if not isinstance(target, CategoricalTarget):
        raise HierarchicalStageValidationError(
            "categorical_actions entry referenced a non-categorical target.",
            details={"target": target_name, "index": index, "reason": "kind_mismatch"},
        )
    option_label = action_payload.get("option_label")
    if not isinstance(option_label, str) or not option_label.strip():
        raise HierarchicalStageValidationError(
            "categorical_actions entry requires a non-empty option_label.",
            details={
                "target": target_name,
                "index": index,
                "reason": "missing_option_label",
            },
        )
    normalized_option_label = option_label.strip()
    option_issue = validate_categorical_option_label(
        target=target,
        option_label=normalized_option_label,
    )
    if option_issue is not None:
        raise HierarchicalStageValidationError(
            "categorical_actions entry referenced an unknown option_label.",
            details={
                "index": index,
                **option_issue.details,
                "reason": option_issue.reason,
            },
        )
    intent = action_payload.get("intent")
    if intent not in {"prefer", "avoid"}:
        raise HierarchicalStageValidationError(
            "categorical_actions intent must be `prefer` or `avoid`.",
            details={
                "target": target_name,
                "index": index,
                "intent": intent,
                "reason": "invalid_field",
            },
        )
    return CategoricalParameterActionProposal(
        action_type="PreferCategorical" if intent == "prefer" else "AvoidCategorical",
        target=target_name,
        option_label=normalized_option_label,
        strength=_require_strength(action_payload.get("strength")),
        confidence=confidence,
        rationale=rationale_text,
    )


def _parse_numeric_prior_action(
    *,
    action: object,
    index: int,
    target_lookup: Mapping[str, object],
) -> NumericPriorActionProposal:
    action_payload, target_name, target, rationale_text, confidence = (
        _parse_action_header(
            action=action,
            family="numeric_prior_actions",
            index=index,
            target_lookup=target_lookup,
        )
    )
    if not isinstance(target, NumericTarget):
        raise HierarchicalStageValidationError(
            "numeric_prior_actions entry referenced a non-numeric target.",
            details={"target": target_name, "index": index, "reason": "kind_mismatch"},
        )
    mean = _require_float(action_payload.get("mean"), field="mean")
    dev = _require_float(action_payload.get("dev"), field="dev")
    prior_issue = validate_numeric_prior_values(target=target, mean=mean, dev=dev)
    if prior_issue is not None:
        raise HierarchicalStageValidationError(
            "numeric_prior_actions entry exceeded the target bounds.",
            details={
                "index": index,
                **prior_issue.details,
                "reason": prior_issue.reason,
            },
        )
    return NumericPriorActionProposal(
        action_type="SetNumericPrior",
        target=target_name,
        mean=mean,
        dev=dev,
        strength=_require_strength(action_payload.get("strength")),
        confidence=confidence,
        rationale=rationale_text,
    )


def _parse_numeric_clamp_action(
    *,
    action: object,
    index: int,
    target_lookup: Mapping[str, object],
) -> ClampNumericActionProposal:
    action_payload, target_name, target, rationale_text, confidence = (
        _parse_action_header(
            action=action,
            family="numeric_clamps",
            index=index,
            target_lookup=target_lookup,
        )
    )
    if not isinstance(target, NumericTarget):
        raise HierarchicalStageValidationError(
            "numeric_clamps entry referenced a non-numeric target.",
            details={"target": target_name, "index": index, "reason": "kind_mismatch"},
        )
    lo = _require_float(action_payload.get("lo"), field="lo")
    hi = _require_float(action_payload.get("hi"), field="hi")
    clamp_issue = validate_numeric_clamp_values(target=target, lo=lo, hi=hi)
    if clamp_issue is not None:
        raise HierarchicalStageValidationError(
            "numeric_clamps entry exceeded the target clamp bounds.",
            details={
                "index": index,
                **clamp_issue.details,
                "reason": clamp_issue.reason,
            },
        )
    return ClampNumericActionProposal(
        action_type="ClampNumeric",
        target=target_name,
        lo=lo,
        hi=hi,
        confidence=confidence,
        rationale=rationale_text,
    )


def _parse_numeric_diversify_action(
    *,
    action: object,
    index: int,
    target_lookup: Mapping[str, object],
) -> NumericDiversifyActionProposal:
    action_payload, target_name, target, rationale_text, confidence = (
        _parse_action_header(
            action=action,
            family="numeric_diversify_actions",
            index=index,
            target_lookup=target_lookup,
        )
    )
    if not isinstance(target, NumericTarget):
        raise HierarchicalStageValidationError(
            "numeric_diversify_actions entry referenced a non-numeric target.",
            details={"target": target_name, "index": index, "reason": "kind_mismatch"},
        )
    lo = _require_float(action_payload.get("lo"), field="lo")
    hi = _require_float(action_payload.get("hi"), field="hi")
    clamp_issue = validate_numeric_clamp_values(target=target, lo=lo, hi=hi)
    if clamp_issue is not None:
        raise HierarchicalStageValidationError(
            "numeric_diversify_actions entry exceeded the target bounds.",
            details={
                "index": index,
                **clamp_issue.details,
                "reason": "diversify_range_oob",
            },
        )
    return NumericDiversifyActionProposal(
        action_type="DiversifyNumericPrior",
        target=target_name,
        lo=lo,
        hi=hi,
        strength=_require_strength(action_payload.get("strength")),
        confidence=confidence,
        rationale=rationale_text,
    )


def _parse_boolean_prior_action(
    *,
    action: object,
    index: int,
    target_lookup: Mapping[str, object],
) -> BooleanPriorActionProposal:
    action_payload, target_name, target, rationale_text, confidence = (
        _parse_action_header(
            action=action,
            family="boolean_prior_actions",
            index=index,
            target_lookup=target_lookup,
        )
    )
    if not isinstance(target, BooleanTarget):
        raise HierarchicalStageValidationError(
            "boolean_prior_actions entry referenced a non-boolean target.",
            details={"target": target_name, "index": index, "reason": "kind_mismatch"},
        )
    p_true = _require_float(action_payload.get("p_true"), field="p_true")
    boolean_issue = validate_boolean_prior_value(target=target, p_true=p_true)
    if boolean_issue is not None:
        raise HierarchicalStageValidationError(
            "boolean_prior_actions entry exceeded the target probability bounds.",
            details={
                "index": index,
                **boolean_issue.details,
                "reason": boolean_issue.reason,
            },
        )
    return BooleanPriorActionProposal(
        action_type="SetBooleanPrior",
        target=target_name,
        p_true=p_true,
        strength=_require_strength(action_payload.get("strength")),
        confidence=confidence,
        rationale=rationale_text,
    )


def _parse_action_header(
    *,
    action: object,
    family: str,
    index: int,
    target_lookup: Mapping[str, object],
) -> tuple[dict[str, object], str, object, str, float]:
    if not isinstance(action, Mapping):
        raise HierarchicalStageValidationError(
            f"{family} entries must be JSON objects.",
            details={
                "family": family,
                "index": index,
                "value": action,
                "reason": "malformed_action",
            },
        )
    action_payload = dict(action)
    target_name = action_payload.get("target")
    if target_name == "__ALGORITHM_GLOBAL__":
        raise HierarchicalStageValidationError(
            f"{family} entries must not target __ALGORITHM_GLOBAL__.",
            details={"family": family, "index": index, "reason": "forbidden_target"},
        )
    if not isinstance(target_name, str) or target_name not in target_lookup:
        raise HierarchicalStageValidationError(
            f"{family} entry referenced an unknown target.",
            details={
                "family": family,
                "index": index,
                "target": target_name,
                "reason": "unknown_target",
            },
        )
    rationale = action_payload.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise HierarchicalStageValidationError(
            f"{family} entry requires a non-empty rationale.",
            details={
                "family": family,
                "index": index,
                "target": target_name,
                "reason": "missing_rationale",
            },
        )
    entry_confidence = action_payload.get("confidence")
    if not _is_real_number(entry_confidence):
        raise HierarchicalStageValidationError(
            f"{family} confidence must be numeric.",
            details={
                "family": family,
                "index": index,
                "target": target_name,
                "confidence": entry_confidence,
                "reason": "missing_confidence",
            },
        )
    confidence = float(entry_confidence)
    confidence_issue = validate_action_confidence(confidence=confidence)
    if confidence_issue is not None:
        raise HierarchicalStageValidationError(
            f"{family} confidence must be within [0.0, 1.0].",
            details={
                "family": family,
                "index": index,
                "target": target_name,
                **confidence_issue.details,
                "reason": confidence_issue.reason,
            },
        )
    return (
        action_payload,
        target_name,
        target_lookup[target_name],
        rationale.strip(),
        confidence,
    )


def _require_float(value: object, *, field: str) -> float:
    if not _is_real_number(value):
        raise HierarchicalStageValidationError(
            "Hierarchical numeric field must be numeric.",
            details={"field": field, "value": value, "reason": "invalid_field"},
        )
    return float(value)


def _require_strength(value: object) -> SemanticStrength:
    if isinstance(value, str) and value in {"weak", "moderate", "strong"}:
        return value
    raise HierarchicalStageValidationError(
        "Hierarchical strength field must use the shipped semantic strengths.",
        details={"field": "strength", "value": value, "reason": "missing_strength"},
    )


def _is_real_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )
