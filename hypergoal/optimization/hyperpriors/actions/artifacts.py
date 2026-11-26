"""Audit artifact builders for the Hyperpriors Actions DSL core."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hypergoal.optimization.hyperpriors.actions.apply import (
    AppliedEffectivePolicy,
    EffectivePolicyEffect,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionEnvelope,
    ActionSurfaceIndex,
    Constraint,
    Reject,
    Resample,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    ActionValidationResult,
    RejectedAction,
    RejectedConstraint,
)
from hypergoal.optimization.hyperpriors.artifacts.io import write_artifact_json
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)


def write_validated_artifact_json(
    path: Path,
    *,
    payload: dict[str, object],
    schema_filename: str,
) -> None:
    schema = load_schema(schema_filename)
    validate_payload_against_schema(payload=payload, schema=schema)
    write_artifact_json(path, payload)


def build_validation_report_payload(
    *,
    envelope: ActionEnvelope,
    policy: ActionValidationPolicy,
    result: ActionValidationResult,
    created_at_utc: str,
) -> dict[str, object]:
    accepted_actions = [_action_payload(a) for a in result.accepted_actions]
    rejected_actions = [_rejected_action_payload(r) for r in result.rejected_actions]
    accepted_constraints = [_constraint_payload(c) for c in result.accepted_constraints]
    rejected_constraints = [
        _rejected_constraint_payload(r) for r in result.rejected_constraints
    ]
    return {
        "schema_version": "hyperpriors.validation_report",
        "run_id": envelope.run_id,
        "generation": envelope.generation,
        "created_at_utc": created_at_utc,
        "policy": {
            "partial_acceptance": bool(policy.partial_acceptance),
            "repair_attempts": int(policy.repair_attempts),
        },
        "input_counts": {
            "actions": int(len(result.accepted_actions) + len(result.rejected_actions)),
            "constraints": int(
                len(result.accepted_constraints) + len(result.rejected_constraints)
            ),
        },
        "accepted_counts": {
            "actions": int(len(result.accepted_actions)),
            "constraints": int(len(result.accepted_constraints)),
        },
        "accepted_actions": accepted_actions,
        "rejected_actions": rejected_actions,
        "accepted_constraints": accepted_constraints,
        "rejected_constraints": rejected_constraints,
        "degraded_clusters": [],
    }


def action_envelope_to_payload(envelope: ActionEnvelope) -> dict[str, object]:
    return {
        "schema_version": envelope.schema_version,
        "run_id": envelope.run_id,
        "generation": envelope.generation,
        "actions": [_action_payload(action) for action in envelope.actions],
        "constraints": [
            _constraint_payload(constraint) for constraint in envelope.constraints
        ],
        "notes": envelope.notes,
    }


def build_effective_policy_summary_payload(
    *,
    surface: ActionSurfaceIndex,
    applied: AppliedEffectivePolicy,
    created_at_utc: str,
) -> dict[str, object]:
    strength_counts: dict[str, int] = {}
    effect_shifts: list[float] = []
    for effect in applied.effects:
        if effect.requested_strength is not None:
            strength_counts[effect.requested_strength] = (
                strength_counts.get(effect.requested_strength, 0) + 1
            )
        shift = effect.odds_ratio_shift
        if shift is None:
            shift = effect.equivalent_effect_shift
        if shift is not None:
            effect_shifts.append(abs(float(shift)))
    return {
        "schema_version": "hyperpriors.effective_policy_summary",
        "run_id": surface.run_id,
        "generation": surface.generation,
        "created_at_utc": created_at_utc,
        "strategy": surface.strategy,
        "touched_targets": int(applied.touched_targets),
        "empty_normalized_plan": bool(applied.empty_normalized_plan),
        "effective_sampling_enabled": True,
        "strength_counts": strength_counts,
        "mean_effect_shift": (
            sum(effect_shifts) / len(effect_shifts) if effect_shifts else 0.0
        ),
        "max_effect_shift": max(effect_shifts) if effect_shifts else 0.0,
        "withhold": {
            "family": applied.withheld_family,
            "count": len(applied.withheld_actions),
            "actions": [_action_payload(action) for action in applied.withheld_actions],
        },
    }


def build_effective_policy_effects_payload(
    *,
    surface: ActionSurfaceIndex,
    applied: AppliedEffectivePolicy,
    created_at_utc: str,
) -> dict[str, object]:
    """Build the shipped realized-effect diagnostics payload."""

    return {
        "schema_version": "hyperpriors.effective_policy_effects",
        "run_id": surface.run_id,
        "generation": surface.generation,
        "created_at_utc": created_at_utc,
        "strategy": surface.strategy,
        "touched_targets": int(applied.touched_targets),
        "effects": [_effect_payload(effect) for effect in applied.effects],
    }


def _effect_payload(effect: EffectivePolicyEffect) -> dict[str, object]:
    return {
        "chunk_id": effect.chunk_id,
        "target": effect.target,
        "effect_kind": effect.effect_kind,
        "requested_strength": effect.requested_strength,
        "confidence": effect.confidence,
        "rationale": effect.rationale,
        "option_idx": effect.option_idx,
        "option_label": effect.option_label,
        "base_probability": effect.base_probability,
        "effective_probability": effect.effective_probability,
        "base_summary": effect.base_summary,
        "effective_summary": effect.effective_summary,
        "odds_ratio_shift": effect.odds_ratio_shift,
        "equivalent_effect_shift": effect.equivalent_effect_shift,
        "minimum_effect_target": effect.minimum_effect_target,
        "minimum_effect_achieved": effect.minimum_effect_achieved,
        "option_rank_before": effect.option_rank_before,
        "option_rank_after": effect.option_rank_after,
    }


@dataclass(frozen=True, slots=True)
class ConstraintSamplingCounters:
    population_size: int
    total_resamples: int
    exhausted_retries: int


@dataclass(frozen=True, slots=True)
class ConstraintPerConstraint:
    constraint_idx: int
    constraint: Constraint
    hits: int


@dataclass(frozen=True, slots=True)
class ConstraintEvent:
    candidate_index: int
    source: str
    constraint_idx: int
    hit_count: int
    retries_exhausted: bool


def build_constraints_summary_payload(
    *,
    run_id: str,
    generation: int,
    created_at_utc: str,
    enabled: bool,
    apply_to: str,
    sampling: ConstraintSamplingCounters,
    per_constraint: tuple[ConstraintPerConstraint, ...],
    events: tuple[ConstraintEvent, ...],
) -> dict[str, object]:
    return {
        "schema_version": "hyperpriors.constraints_summary",
        "run_id": run_id,
        "generation": generation,
        "created_at_utc": created_at_utc,
        "enabled": bool(enabled),
        "apply_to": str(apply_to),
        "sampling": {
            "population_size": int(sampling.population_size),
            "total_resamples": int(sampling.total_resamples),
            "exhausted_retries": int(sampling.exhausted_retries),
        },
        "per_constraint": [
            {
                "constraint_idx": int(item.constraint_idx),
                "type": item.constraint.type,
                "predicate_ast": _predicate_payload(item.constraint),
                "max_retries": (
                    int(item.constraint.max_retries)
                    if isinstance(item.constraint, Resample)
                    else 0
                ),
                "hits": int(item.hits),
            }
            for item in sorted(per_constraint, key=lambda x: int(x.constraint_idx))
        ],
        "events": [
            {
                "candidate_index": int(ev.candidate_index),
                "source": str(ev.source),
                "constraint_idx": int(ev.constraint_idx),
                "hit_count": int(ev.hit_count),
                "retries_exhausted": bool(ev.retries_exhausted),
            }
            for ev in sorted(
                events,
                key=lambda e: (
                    int(e.candidate_index),
                    str(e.source),
                    int(e.constraint_idx),
                ),
            )
        ],
    }


def _action_payload(action: object) -> dict[str, object]:
    # The validation_report schema is intentionally permissive; we keep payloads explicit anyway.
    from hypergoal.optimization.hyperpriors.actions.validate import _action_to_payload

    return _action_to_payload(action)  # type: ignore[arg-type]


def _rejected_action_payload(rejected: RejectedAction) -> dict[str, object]:
    return {
        "action": dict(rejected.action),
        "reason": str(rejected.reason),
        "details": dict(rejected.details),
    }


def _constraint_payload(constraint: Constraint) -> dict[str, object]:
    from hypergoal.optimization.hyperpriors.actions.validate import (
        _constraint_to_payload,
    )

    return _constraint_to_payload(constraint)


def _rejected_constraint_payload(rejected: RejectedConstraint) -> dict[str, object]:
    return {
        "constraint": dict(rejected.constraint),
        "reason": str(rejected.reason),
        "details": dict(rejected.details),
    }


def _predicate_payload(constraint: Constraint) -> dict[str, object]:
    from hypergoal.optimization.hyperpriors.actions.validate import (
        _predicate_to_payload,
    )

    if isinstance(constraint, (Resample, Reject)):
        return _predicate_to_payload(constraint.predicate_ast)
    raise AssertionError(f"Unhandled constraint type: {type(constraint)}")
