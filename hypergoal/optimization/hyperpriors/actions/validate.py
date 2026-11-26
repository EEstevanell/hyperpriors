"""Strict, deterministic validation for Hyperpriors actions and constraints."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, cast

from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
    HyperpriorsPredicateError,
)
from hypergoal.optimization.hyperpriors.actions.categorical_catalog import (
    allowed_option_indices,
    uses_sparse_option_indices,
)
from hypergoal.optimization.hyperpriors.actions.predicates import (
    PredicateLimits,
    parse_predicate_ast,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionEnvelope,
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    AvoidCategorical,
    BooleanBounds,
    BooleanTarget,
    ChunkSpec,
    ClampNumeric,
    CategoricalBounds,
    CategoricalTarget,
    Constraint,
    DiversifyNumericPrior,
    NumericBounds,
    NumericTarget,
    OptionCatalogEntry,
    PreferCategorical,
    Reject,
    Resample,
    SetBooleanPrior,
    SetNumericPrior,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.sampling.model import ProbabilityModel

ActionRejectionReason = Literal[
    "unknown_target",
    "unknown_option_label",
    "ambiguous_option_label",
    "kind_mismatch",
    "option_oob",
    "invalid_strength",
    "invalid_confidence",
    "mean_oob",
    "dev_oob",
    "invalid_clamp",
    "budget_exceeded",
    "policy_disallowed",
]

_ALLOWED_STRENGTHS: tuple[Literal["weak", "moderate", "strong"], ...] = (
    "weak",
    "moderate",
    "strong",
)

ConstraintRejectionReason = Literal[
    "invalid_predicate_ast",
    "predicate_budget_exceeded",
    "policy_disallowed",
]


@dataclass(frozen=True, slots=True)
class ActionValidationPolicy:
    partial_acceptance: bool = True
    repair_attempts: int = 0
    allow_constraints: bool = True
    allow_reject: bool = False
    predicate_limits: PredicateLimits = PredicateLimits()


@dataclass(frozen=True, slots=True)
class RejectedAction:
    action: dict[str, object]
    reason: ActionRejectionReason
    details: dict[str, object]


@dataclass(frozen=True, slots=True)
class RejectedConstraint:
    constraint: dict[str, object]
    reason: ConstraintRejectionReason
    details: dict[str, object]


@dataclass(frozen=True, slots=True)
class ActionValidationResult:
    accepted_actions: tuple[Action, ...]
    rejected_actions: tuple[RejectedAction, ...]
    accepted_constraints: tuple[Constraint, ...]
    rejected_constraints: tuple[RejectedConstraint, ...]


def load_action_envelope_payload(payload: dict[str, object]) -> ActionEnvelope:
    """Validate and parse an ActionEnvelope payload into the unified IR."""

    schema_version = payload.get("schema_version")
    if schema_version == "hyperpriors.action_envelope.tier1":
        schema = load_schema("action_envelope.tier1.schema.json")
        validate_payload_against_schema(payload=payload, schema=schema)
    elif schema_version == "hyperpriors.action_envelope":
        schema = load_schema("action_envelope.schema.json")
        validate_payload_against_schema(payload=payload, schema=schema)
    else:
        raise HyperpriorsActionPayloadError(
            "Unsupported ActionEnvelope schema_version.",
            details={
                "schema_version": schema_version,
                "supported": [
                    "hyperpriors.action_envelope.tier1",
                    "hyperpriors.action_envelope",
                ],
            },
        )

    run_id = _req_str(payload, "run_id")
    generation = _req_int(payload, "generation")
    notes = payload.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise HyperpriorsActionPayloadError("notes must be a string or null.")
    if isinstance(notes, str) and len(notes) > 2000:
        raise HyperpriorsActionPayloadError(
            "notes exceeds maximum length.",
            details={"max_length": 2000, "len": len(notes)},
        )

    actions_raw = payload.get("actions")
    constraints_raw = payload.get("constraints")
    if not isinstance(actions_raw, list) or not isinstance(constraints_raw, list):
        raise HyperpriorsActionPayloadError("actions/constraints must be lists.")

    actions: list[Action] = []
    for item in actions_raw:
        if not isinstance(item, dict):
            raise HyperpriorsActionPayloadError("Action must be an object.")
        actions.append(_parse_action(item))

    constraints: list[Constraint] = []
    for item in constraints_raw:
        if not isinstance(item, dict):
            raise HyperpriorsActionPayloadError("Constraint must be an object.")
        constraints.append(_parse_constraint(item))

    return ActionEnvelope(
        schema_version=str(schema_version),
        run_id=run_id,
        generation=generation,
        actions=tuple(actions),
        constraints=tuple(constraints),
        notes=notes,
    )


def load_action_surface_index_payload(payload: dict[str, object]) -> ActionSurfaceIndex:
    """Validate and parse an ActionSurfaceIndex payload into the unified IR."""

    schema_version = payload.get("schema_version")
    if schema_version == "hyperpriors.action_surface_index":
        schema = load_schema("action_surface_index.schema.json")
        validate_payload_against_schema(payload=payload, schema=schema)
    else:
        raise HyperpriorsActionPayloadError(
            "Unsupported ActionSurfaceIndex schema_version.",
            details={
                "schema_version": schema_version,
                "supported": ["hyperpriors.action_surface_index"],
            },
        )

    run_id = _req_str(payload, "run_id")
    generation = _req_int(payload, "generation")
    created_at_utc = _req_str(payload, "created_at_utc")
    strategy = _req_str(payload, "strategy")

    chunks_raw = payload.get("chunks")
    targets_raw = payload.get("targets")
    budgets_raw = payload.get("budgets")
    if not isinstance(chunks_raw, list) or not isinstance(targets_raw, list):
        raise HyperpriorsActionPayloadError("chunks/targets must be lists.")
    if not isinstance(budgets_raw, dict):
        raise HyperpriorsActionPayloadError("budgets must be an object.")

    chunks: list[ChunkSpec] = []
    for c in chunks_raw:
        if not isinstance(c, dict):
            raise HyperpriorsActionPayloadError("Chunk must be an object.")
        chunks.append(
            ChunkSpec(
                chunk_id=_req_str(c, "chunk_id"),
                label=str(c.get("label", "")),
                token_budget_hint=_req_int(c, "token_budget_hint"),
                complexity_weight=_req_float(c, "complexity_weight"),
            )
        )

    budgets = ActionSurfaceBudgets(
        max_actions=_req_int(budgets_raw, "max_actions"),
        strength_levels=_req_strength_levels(budgets_raw, "strength_levels"),
        max_constraints=_req_int(budgets_raw, "max_constraints"),
        max_resample_retries=_req_int(budgets_raw, "max_resample_retries"),
    )

    targets: list[CategoricalTarget | NumericTarget | BooleanTarget] = []
    for t in targets_raw:
        if not isinstance(t, dict):
            raise HyperpriorsActionPayloadError("Target must be an object.")
        kind = t.get("kind")
        if kind == "categorical":
            targets.append(_parse_categorical_target(t))
        elif kind == "numeric":
            targets.append(_parse_numeric_target(t))
        elif kind == "boolean":
            targets.append(_parse_boolean_target(t))
        else:
            raise HyperpriorsActionPayloadError(
                "Unknown target kind.", details={"kind": kind}
            )

    return ActionSurfaceIndex(
        schema_version=str(schema_version),
        run_id=run_id,
        generation=generation,
        created_at_utc=created_at_utc,
        strategy=strategy,
        chunks=tuple(chunks),
        targets=tuple(targets),
        budgets=budgets,
    )


def validate_action_envelope_against_surface(
    *,
    envelope: ActionEnvelope,
    surface: ActionSurfaceIndex,
    policy: ActionValidationPolicy,
    base_model: ProbabilityModel | None = None,
) -> ActionValidationResult:
    """Bind/validate proposed actions+constraints to the active surface with partial acceptance."""

    if envelope.run_id != surface.run_id:
        raise HyperpriorsActionPayloadError(
            "ActionEnvelope run_id does not match ActionSurfaceIndex run_id.",
            details={
                "envelope_run_id": envelope.run_id,
                "surface_run_id": surface.run_id,
            },
        )
    if envelope.generation != surface.generation:
        raise HyperpriorsActionPayloadError(
            "ActionEnvelope generation does not match ActionSurfaceIndex generation.",
            details={
                "envelope_generation": envelope.generation,
                "surface_generation": surface.generation,
            },
        )

    budgets = surface.budgets
    target_by_key = surface.target_lookup()
    target_by_target: dict[str, list[object]] = {}
    for t in surface.targets:
        target_by_target.setdefault(t.target, []).append(t)

    # Canonicalize ordering so budget enforcement is deterministic regardless of LLM output order.
    proposed_actions = sorted(envelope.actions, key=_action_sort_key)

    accepted_actions: list[Action] = []
    rejected_actions: list[RejectedAction] = []
    clamp_intersections: dict[tuple[str, str], tuple[float, float]] = {}

    for action in proposed_actions:
        if len(accepted_actions) >= budgets.max_actions:
            rejected_actions.append(
                RejectedAction(
                    action=_action_to_payload(action),
                    reason="budget_exceeded",
                    details={
                        "budget": "max_actions",
                        "max_actions": budgets.max_actions,
                    },
                )
            )
            continue

        key = (action.chunk_id, action.target)
        target = target_by_key.get(key)
        if target is None:
            rejected_actions.append(
                RejectedAction(
                    action=_action_to_payload(action),
                    reason="unknown_target",
                    details={
                        "chunk_id": action.chunk_id,
                        "target": action.target,
                    },
                )
            )
            continue

        ok, reason, details = _validate_action_for_target(
            action=action,
            target=target,
            budgets=budgets,
            base_model=base_model,
            clamp_intersections=clamp_intersections,
        )
        if not ok:
            rejected_actions.append(
                RejectedAction(
                    action=_action_to_payload(action),
                    reason=reason,
                    details=details,
                )
            )
            continue

        accepted_actions.append(action)

    # Constraints: strict parsing + budgets + (optional) binding against the surface.
    proposed_constraints = sorted(envelope.constraints, key=_constraint_sort_key)
    accepted_constraints: list[Constraint] = []
    rejected_constraints: list[RejectedConstraint] = []

    if not policy.allow_constraints and len(proposed_constraints) > 0:
        for c in proposed_constraints:
            rejected_constraints.append(
                RejectedConstraint(
                    constraint=_constraint_to_payload(c),
                    reason="policy_disallowed",
                    details={"allow_constraints": False},
                )
            )
    else:
        for c in proposed_constraints:
            if len(accepted_constraints) >= budgets.max_constraints:
                rejected_constraints.append(
                    RejectedConstraint(
                        constraint=_constraint_to_payload(c),
                        reason="predicate_budget_exceeded",
                        details={
                            "budget": "max_constraints",
                            "max_constraints": budgets.max_constraints,
                        },
                    )
                )
                continue

            if isinstance(c, Reject) and not policy.allow_reject:
                rejected_constraints.append(
                    RejectedConstraint(
                        constraint=_constraint_to_payload(c),
                        reason="policy_disallowed",
                        details={"allow_reject": False},
                    )
                )
                continue

            ok, reason, details = _validate_constraint(
                c=c,
                target_by_target=target_by_target,
                budgets=budgets,
                limits=policy.predicate_limits,
            )
            if not ok:
                rejected_constraints.append(
                    RejectedConstraint(
                        constraint=_constraint_to_payload(c),
                        reason=reason,
                        details=details,
                    )
                )
                continue

            accepted_constraints.append(c)

    if not policy.partial_acceptance and (
        len(rejected_actions) > 0 or len(rejected_constraints) > 0
    ):
        first_action = rejected_actions[0] if rejected_actions else None
        first_constraint = rejected_constraints[0] if rejected_constraints else None
        raise HyperpriorsActionPayloadError(
            "ActionEnvelope validation rejected one or more actions/constraints "
            "and partial_acceptance is disabled.",
            details={
                "rejected_actions": len(rejected_actions),
                "rejected_constraints": len(rejected_constraints),
                "first_rejected_action": (
                    None
                    if first_action is None
                    else {
                        "reason": first_action.reason,
                        "details": first_action.details,
                    }
                ),
                "first_rejected_constraint": (
                    None
                    if first_constraint is None
                    else {
                        "reason": first_constraint.reason,
                        "details": first_constraint.details,
                    }
                ),
            },
        )

    return ActionValidationResult(
        accepted_actions=tuple(accepted_actions),
        rejected_actions=tuple(rejected_actions),
        accepted_constraints=tuple(accepted_constraints),
        rejected_constraints=tuple(rejected_constraints),
    )


def _validate_constraint(
    *,
    c: Constraint,
    target_by_target: dict[str, list[object]],
    budgets: ActionSurfaceBudgets,
    limits: PredicateLimits,
) -> tuple[bool, ConstraintRejectionReason, dict[str, object]]:
    if isinstance(c, Resample):
        if c.max_retries < 0 or c.max_retries > budgets.max_resample_retries:
            return (
                False,
                "predicate_budget_exceeded",
                {
                    "max_retries": c.max_retries,
                    "max_resample_retries": budgets.max_resample_retries,
                },
            )
    try:
        # Re-parse as a validation step to ensure the AST conforms to budgets even if a
        # strategy constructed it programmatically.
        payload = _predicate_to_payload(c.predicate_ast)
        parsed = parse_predicate_ast(payload, limits=limits)
    except HyperpriorsPredicateError as exc:
        details: dict[str, object] = {"message": str(exc)}
        details.update(getattr(exc, "details", {}))
        msg = str(exc)
        if "exceeds" in msg or "budget" in msg:
            return False, "predicate_budget_exceeded", details
        return False, "invalid_predicate_ast", details

    # Surface binding for trace predicates (pipeline_has_algorithm does not bind).
    for ref in _predicate_refs(parsed):
        candidates = target_by_target.get(ref.target, [])
        if not candidates:
            return (
                False,
                "invalid_predicate_ast",
                {
                    "reason": "unknown_target",
                    "target": ref.target,
                },
            )
        if len(candidates) > 1:
            # Keep constraints unambiguous: constraints do not carry chunk_id, so the surface
            # must not contain duplicates for a given target.
            return (
                False,
                "invalid_predicate_ast",
                {
                    "reason": "ambiguous_target",
                    "target": ref.target,
                    "matches": len(candidates),
                },
            )
        target = candidates[0]
        if ref.kind == "categorical" and getattr(target, "kind", None) != "categorical":
            return (
                False,
                "invalid_predicate_ast",
                {"reason": "kind_mismatch", "expected": "categorical"},
            )
        if ref.kind == "numeric" and getattr(target, "kind", None) != "numeric":
            return (
                False,
                "invalid_predicate_ast",
                {"reason": "kind_mismatch", "expected": "numeric"},
            )
        if ref.kind == "categorical" and ref.option_idx is not None:
            if not isinstance(target, CategoricalTarget):
                return (
                    False,
                    "invalid_predicate_ast",
                    {"reason": "kind_mismatch", "expected": "categorical"},
                )
            n_options = target.n_options
            if n_options <= 0:
                return False, "invalid_predicate_ast", {"reason": "missing_n_options"}
            allowed = allowed_option_indices(target)
            oob = [i for i in ref.option_idx if i not in allowed]
            if oob:
                return (
                    False,
                    "invalid_predicate_ast",
                    {
                        "reason": "option_oob",
                        "n_options": n_options,
                        "allowed_option_indices": sorted(allowed),
                        "oob": oob,
                    },
                )

    return True, "invalid_predicate_ast", {}


@dataclass(frozen=True, slots=True)
class _PredicateRef:
    target: str
    kind: Literal["categorical", "numeric"]
    option_idx: tuple[int, ...] | None = None


def _predicate_refs(ast: object) -> tuple[_PredicateRef, ...]:
    from hypergoal.optimization.hyperpriors.actions.predicates import (
        And,
        ChoiceIn,
        Or,
        ValueGt,
        ValueInRange,
        ValueLt,
        PipelineHasAlgorithm,
    )

    out: list[_PredicateRef] = []

    def walk(node: object) -> None:
        if isinstance(node, (And, Or)):
            for a in node.args:
                walk(a)
            return
        if isinstance(node, ChoiceIn):
            out.append(
                _PredicateRef(
                    target=node.target,
                    kind="categorical",
                    option_idx=node.option_idx,
                )
            )
            return
        if isinstance(node, (ValueLt, ValueGt, ValueInRange)):
            out.append(
                _PredicateRef(
                    target=node.target,
                    kind="numeric",
                )
            )
            return
        if isinstance(node, PipelineHasAlgorithm):
            return
        raise AssertionError(f"Unhandled predicate node: {type(node)}")

    walk(ast)
    return tuple(out)


def _validate_action_for_target(
    *,
    action: Action,
    target: object,
    budgets: ActionSurfaceBudgets,
    base_model: ProbabilityModel | None,
    clamp_intersections: dict[tuple[str, str], tuple[float, float]],
) -> tuple[bool, ActionRejectionReason, dict[str, object]]:
    kind = getattr(target, "kind", None)

    if isinstance(action, (PreferCategorical, AvoidCategorical)):
        if kind != "categorical":
            return False, "kind_mismatch", {"expected": "categorical", "got": kind}
        if not isinstance(target, CategoricalTarget):
            return False, "policy_disallowed", {"reason": "invalid_categorical_target"}
        n_options = target.n_options
        if n_options <= 0:
            return False, "policy_disallowed", {"reason": "invalid_n_options"}
        allowed = allowed_option_indices(target)
        if action.option_idx not in allowed:
            return (
                False,
                "option_oob",
                {
                    "n_options": n_options,
                    "allowed_option_indices": sorted(allowed),
                    "option_idx": action.option_idx,
                },
            )

        if action.strength not in budgets.strength_levels:
            return (
                False,
                "invalid_strength",
                {
                    "strength": action.strength,
                    "allowed_strengths": list(budgets.strength_levels),
                },
            )
        if not _finite_confidence(action.confidence):
            return (
                False,
                "invalid_confidence",
                {"confidence": action.confidence},
            )

        return True, "unknown_target", {}

    if isinstance(action, SetNumericPrior):
        if kind != "numeric":
            return False, "kind_mismatch", {"expected": "numeric", "got": kind}
        bounds = getattr(target, "bounds", None)
        if not isinstance(bounds, NumericBounds):
            return False, "policy_disallowed", {"reason": "missing_numeric_bounds"}

        if not _finite(action.mean) or not (
            bounds.mean_min <= action.mean <= bounds.mean_max
        ):
            return (
                False,
                "mean_oob",
                {
                    "mean": action.mean,
                    "mean_min": bounds.mean_min,
                    "mean_max": bounds.mean_max,
                },
            )
        if not _finite_nonneg(action.dev) or not (
            bounds.dev_min <= action.dev <= bounds.dev_max
        ):
            return (
                False,
                "dev_oob",
                {
                    "dev": action.dev,
                    "dev_min": bounds.dev_min,
                    "dev_max": bounds.dev_max,
                },
            )
        if action.strength not in budgets.strength_levels:
            return (
                False,
                "invalid_strength",
                {
                    "strength": action.strength,
                    "allowed_strengths": list(budgets.strength_levels),
                },
            )
        if not _finite_confidence(action.confidence):
            return False, "invalid_confidence", {"confidence": action.confidence}
        return True, "unknown_target", {}

    if isinstance(action, DiversifyNumericPrior):
        if kind != "numeric":
            return False, "kind_mismatch", {"expected": "numeric", "got": kind}
        bounds = getattr(target, "bounds", None)
        if not isinstance(bounds, NumericBounds):
            return False, "policy_disallowed", {"reason": "missing_numeric_bounds"}
        if (
            not _finite(action.min)
            or not _finite(action.max)
            or action.min > action.max
        ):
            return False, "invalid_clamp", {"min": action.min, "max": action.max}
        if action.min < bounds.clamp_min or action.max > bounds.clamp_max:
            return (
                False,
                "invalid_clamp",
                {
                    "min": action.min,
                    "max": action.max,
                    "clamp_min": bounds.clamp_min,
                    "clamp_max": bounds.clamp_max,
                },
            )
        if action.strength not in budgets.strength_levels:
            return (
                False,
                "invalid_strength",
                {
                    "strength": action.strength,
                    "allowed_strengths": list(budgets.strength_levels),
                },
            )
        if not _finite_confidence(action.confidence):
            return False, "invalid_confidence", {"confidence": action.confidence}
        return True, "unknown_target", {}

    if isinstance(action, SetBooleanPrior):
        if kind != "boolean":
            return False, "kind_mismatch", {"expected": "boolean", "got": kind}
        bounds = getattr(target, "bounds", None)
        if not isinstance(bounds, BooleanBounds):
            return False, "policy_disallowed", {"reason": "missing_boolean_bounds"}
        if not _finite(action.p_true) or not (
            bounds.p_true_min <= action.p_true <= bounds.p_true_max
        ):
            return (
                False,
                "policy_disallowed",
                {
                    "field": "p_true",
                    "p_true": action.p_true,
                    "p_true_min": bounds.p_true_min,
                    "p_true_max": bounds.p_true_max,
                },
            )
        if action.strength not in budgets.strength_levels:
            return (
                False,
                "invalid_strength",
                {
                    "strength": action.strength,
                    "allowed_strengths": list(budgets.strength_levels),
                },
            )
        if not _finite_confidence(action.confidence):
            return False, "invalid_confidence", {"confidence": action.confidence}
        return True, "unknown_target", {}

    if isinstance(action, ClampNumeric):
        if kind != "numeric":
            return False, "kind_mismatch", {"expected": "numeric", "got": kind}
        bounds = getattr(target, "bounds", None)
        if not isinstance(bounds, NumericBounds):
            return False, "policy_disallowed", {"reason": "missing_numeric_bounds"}
        if (
            not _finite(action.min)
            or not _finite(action.max)
            or action.min > action.max
        ):
            return False, "invalid_clamp", {"min": action.min, "max": action.max}
        if action.min < bounds.clamp_min or action.max > bounds.clamp_max:
            return (
                False,
                "invalid_clamp",
                {
                    "min": action.min,
                    "max": action.max,
                    "clamp_min": bounds.clamp_min,
                    "clamp_max": bounds.clamp_max,
                },
            )
        if not _finite_confidence(action.confidence):
            return False, "invalid_confidence", {"confidence": action.confidence}
        # Composition by intersection: reject clamps that would make the intersection empty.
        key = (action.chunk_id, action.target)
        current = clamp_intersections.get(key, (bounds.clamp_min, bounds.clamp_max))
        new_min = max(float(current[0]), float(action.min))
        new_max = min(float(current[1]), float(action.max))
        if new_min > new_max:
            return (
                False,
                "invalid_clamp",
                {"intersection_empty": True, "min": new_min, "max": new_max},
            )
        clamp_intersections[key] = (new_min, new_max)
        return True, "unknown_target", {}

    return False, "policy_disallowed", {"reason": "unknown_action_type"}


def _parse_action(item: dict[str, object]) -> Action:
    t = item.get("type")
    target = (
        _req_str(item, "target")
        if "target" in item
        else (
            _req_str(item, "context_key")
            if "context_key" in item
            else _req_str(item, "handle_id")
        )
    )
    if t == "PreferCategorical":
        return PreferCategorical(
            type="PreferCategorical",
            chunk_id=_req_str(item, "chunk_id"),
            target=target,
            option_idx=_req_int(item, "option_idx"),
            strength=_req_strength(item, "strength"),
            confidence=_req_confidence(item, "confidence"),
            rationale=_req_rationale(item, "rationale"),
        )
    if t == "AvoidCategorical":
        return AvoidCategorical(
            type="AvoidCategorical",
            chunk_id=_req_str(item, "chunk_id"),
            target=target,
            option_idx=_req_int(item, "option_idx"),
            strength=_req_strength(item, "strength"),
            confidence=_req_confidence(item, "confidence"),
            rationale=_req_rationale(item, "rationale"),
        )
    if t == "SetNumericPrior":
        return SetNumericPrior(
            type="SetNumericPrior",
            chunk_id=_req_str(item, "chunk_id"),
            target=target,
            mean=_req_float(item, "mean"),
            dev=_req_float(item, "dev"),
            strength=_req_strength(item, "strength"),
            confidence=_req_confidence(item, "confidence"),
            rationale=_req_rationale(item, "rationale"),
        )
    if t == "ClampNumeric":
        return ClampNumeric(
            type="ClampNumeric",
            chunk_id=_req_str(item, "chunk_id"),
            target=target,
            min=_req_float(item, "min"),
            max=_req_float(item, "max"),
            confidence=_req_confidence(item, "confidence"),
            rationale=_req_rationale(item, "rationale"),
        )
    if t == "DiversifyNumericPrior":
        return DiversifyNumericPrior(
            type="DiversifyNumericPrior",
            chunk_id=_req_str(item, "chunk_id"),
            target=target,
            min=_req_float(item, "min"),
            max=_req_float(item, "max"),
            strength=_req_strength(item, "strength"),
            confidence=_req_confidence(item, "confidence"),
            rationale=_req_rationale(item, "rationale"),
        )
    if t == "SetBooleanPrior":
        return SetBooleanPrior(
            type="SetBooleanPrior",
            chunk_id=_req_str(item, "chunk_id"),
            target=target,
            p_true=_req_float(item, "p_true"),
            strength=_req_strength(item, "strength"),
            confidence=_req_confidence(item, "confidence"),
            rationale=_req_rationale(item, "rationale"),
        )
    raise HyperpriorsActionPayloadError("Unknown action type.", details={"type": t})


def _parse_constraint(item: dict[str, object]) -> Constraint:
    t = item.get("type")
    if t == "Resample":
        predicate_raw = item.get("predicate_ast")
        parsed = parse_predicate_ast(predicate_raw)
        return Resample(
            type="Resample",
            predicate_ast=parsed,
            max_retries=_req_int(item, "max_retries"),
        )
    if t == "Reject":
        predicate_raw = item.get("predicate_ast")
        parsed = parse_predicate_ast(predicate_raw)
        return Reject(type="Reject", predicate_ast=parsed)
    raise HyperpriorsActionPayloadError("Unknown constraint type.", details={"type": t})


def _parse_categorical_target(item: dict[str, object]) -> CategoricalTarget:
    target = (
        _req_str(item, "target")
        if "target" in item
        else (
            _req_str(item, "context_key")
            if "context_key" in item
            else _req_str(item, "handle_id")
        )
    )
    option_catalog_raw = item.get("option_catalog")
    ordering_raw = item.get("ordering")
    bounds_raw = item.get("bounds")
    if not isinstance(option_catalog_raw, list):
        raise HyperpriorsActionPayloadError(
            "categorical.option_catalog must be a list."
        )
    if not isinstance(ordering_raw, dict) or not isinstance(bounds_raw, dict):
        raise HyperpriorsActionPayloadError(
            "categorical ordering/bounds must be objects."
        )
    option_catalog: list[OptionCatalogEntry] = []
    for entry in option_catalog_raw:
        if not isinstance(entry, dict):
            raise HyperpriorsActionPayloadError(
                "option_catalog entry must be an object."
            )
        label = entry.get("label")
        option_catalog.append(
            OptionCatalogEntry(
                option_idx=_req_int(entry, "option_idx"),
                label=None if label is None else str(label),
            )
        )
    ordering = TargetOrdering(
        catalog_ordering=_req_str(ordering_raw, "catalog_ordering"),
        notes=str(ordering_raw.get("notes", "")),
    )
    bounds = CategoricalBounds()
    target_family = _req_str(item, "target_family")
    if target_family not in {"parameter", "algorithm_global", "algorithm_edge"}:
        raise HyperpriorsActionPayloadError(
            "categorical.target_family must be one of: "
            "parameter, algorithm_global, algorithm_edge.",
            details={"target_family": target_family},
        )
    target_obj = CategoricalTarget(
        chunk_id=_req_str(item, "chunk_id"),
        target=target,
        target_family=cast(
            Literal["parameter", "algorithm_global", "algorithm_edge"],
            target_family,
        ),
        kind="categorical",
        n_options=_req_int(item, "n_options"),
        option_catalog=tuple(option_catalog),
        ordering=ordering,
        bounds=bounds,
    )
    _validate_categorical_target_contract(target_obj)
    return target_obj


def _validate_categorical_target_contract(target: CategoricalTarget) -> None:
    if target.n_options != len(target.option_catalog):
        raise HyperpriorsActionPayloadError(
            "categorical.n_options must equal len(option_catalog).",
            details={
                "target": target.target,
                "n_options": target.n_options,
                "catalog_len": len(target.option_catalog),
            },
        )

    option_indices = [entry.option_idx for entry in target.option_catalog]
    unique_indices = set(option_indices)
    if len(unique_indices) != len(option_indices):
        duplicates = sorted(
            {idx for idx in option_indices if option_indices.count(idx) > 1}
        )
        raise HyperpriorsActionPayloadError(
            "categorical.option_catalog option_idx values must be unique.",
            details={"target": target.target, "duplicate_option_indices": duplicates},
        )

    if uses_sparse_option_indices(target):
        return

    expected = list(range(target.n_options))
    if option_indices != expected:
        raise HyperpriorsActionPayloadError(
            "categorical.option_catalog option_idx values must be dense 0..n-1 "
            "for parameter and algorithm_edge targets.",
            details={
                "target": target.target,
                "target_family": target.target_family,
                "expected_option_indices": expected,
                "actual_option_indices": option_indices,
            },
        )


def _parse_numeric_target(item: dict[str, object]) -> NumericTarget:
    target = (
        _req_str(item, "target")
        if "target" in item
        else (
            _req_str(item, "context_key")
            if "context_key" in item
            else _req_str(item, "handle_id")
        )
    )
    bounds_raw = item.get("bounds")
    if not isinstance(bounds_raw, dict):
        raise HyperpriorsActionPayloadError("numeric bounds must be an object.")
    bounds = NumericBounds(
        mean_min=_req_float(bounds_raw, "mean_min"),
        mean_max=_req_float(bounds_raw, "mean_max"),
        dev_min=_req_float(bounds_raw, "dev_min"),
        dev_max=_req_float(bounds_raw, "dev_max"),
        clamp_min=_req_float(bounds_raw, "clamp_min"),
        clamp_max=_req_float(bounds_raw, "clamp_max"),
    )
    return NumericTarget(
        chunk_id=_req_str(item, "chunk_id"),
        target=target,
        kind="numeric",
        bounds=bounds,
    )


def _parse_boolean_target(item: dict[str, object]) -> BooleanTarget:
    target = (
        _req_str(item, "target")
        if "target" in item
        else (
            _req_str(item, "context_key")
            if "context_key" in item
            else _req_str(item, "handle_id")
        )
    )
    bounds_raw = item.get("bounds")
    if not isinstance(bounds_raw, dict):
        raise HyperpriorsActionPayloadError("boolean bounds must be an object.")
    bounds = BooleanBounds(
        p_true_min=_req_float(bounds_raw, "p_true_min"),
        p_true_max=_req_float(bounds_raw, "p_true_max"),
    )
    return BooleanTarget(
        chunk_id=_req_str(item, "chunk_id"),
        target=target,
        kind="boolean",
        bounds=bounds,
    )


def _req_str(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise HyperpriorsActionPayloadError(
            "Missing required string field.", details={"field": key}
        )
    if len(value) > 512:
        raise HyperpriorsActionPayloadError(
            "String field exceeds max_string_len.",
            details={"field": key, "max_string_len": 512, "len": len(value)},
        )
    return value


def _req_int(payload: dict[str, object], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int):
        raise HyperpriorsActionPayloadError(
            "Missing required integer field.", details={"field": key}
        )
    return int(value)


def _req_float(payload: dict[str, object], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)):
        raise HyperpriorsActionPayloadError(
            "Missing required number field.", details={"field": key}
        )
    x = float(value)
    if math.isnan(x) or math.isinf(x):
        raise HyperpriorsActionPayloadError(
            "Numeric field must be finite.", details={"field": key}
        )
    return x


def _req_strength(
    payload: dict[str, object], key: str
) -> Literal["weak", "moderate", "strong"]:
    value = payload.get(key)
    if value not in _ALLOWED_STRENGTHS:
        raise HyperpriorsActionPayloadError(
            "Strength field must be one of weak|moderate|strong.",
            details={"field": key, "value": value, "allowed": list(_ALLOWED_STRENGTHS)},
        )
    return cast(Literal["weak", "moderate", "strong"], value)


def _req_strength_levels(
    payload: dict[str, object], key: str
) -> tuple[Literal["weak", "moderate", "strong"], ...]:
    value = payload.get(key)
    if not isinstance(value, list) or len(value) == 0:
        raise HyperpriorsActionPayloadError(
            "strength_levels must be a non-empty list.",
            details={"field": key},
        )
    levels = tuple(_req_strength({"level": item}, "level") for item in value)
    if levels != _ALLOWED_STRENGTHS:
        raise HyperpriorsActionPayloadError(
            "strength_levels must match the shipped semantic-strength contract.",
            details={
                "field": key,
                "value": list(levels),
                "expected": list(_ALLOWED_STRENGTHS),
            },
        )
    return levels


def _req_confidence(payload: dict[str, object], key: str) -> float:
    value = _req_float(payload, key)
    if not _finite_confidence(value):
        raise HyperpriorsActionPayloadError(
            "confidence must be within [0.0, 1.0].",
            details={"field": key, "value": value},
        )
    return value


def _req_rationale(payload: dict[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise HyperpriorsActionPayloadError(
            "rationale must be a string or null.",
            details={"field": key, "value": value},
        )
    if value != "" and len(value) > 1200:
        raise HyperpriorsActionPayloadError(
            "rationale exceeds maximum length.",
            details={"field": key, "max_length": 1200, "len": len(value)},
        )
    return value


def _finite(x: float) -> bool:
    return not (math.isnan(float(x)) or math.isinf(float(x)))


def _finite_nonneg(x: float) -> bool:
    return _finite(x) and float(x) >= 0.0


def _finite_confidence(x: float) -> bool:
    return _finite(x) and 0.0 <= float(x) <= 1.0


def _action_sort_key(action: Action) -> tuple[object, ...]:
    # Stable key: type then binding identity then parameters.
    if isinstance(action, (PreferCategorical, AvoidCategorical)):
        return (
            action.type,
            action.chunk_id,
            action.target,
            int(action.option_idx),
            str(action.strength),
            float(action.confidence),
        )
    if isinstance(action, SetNumericPrior):
        return (
            action.type,
            action.chunk_id,
            action.target,
            float(action.mean),
            float(action.dev),
            str(action.strength),
            float(action.confidence),
        )
    if isinstance(action, ClampNumeric):
        return (
            action.type,
            action.chunk_id,
            action.target,
            float(action.min),
            float(action.max),
            float(action.confidence),
        )
    if isinstance(action, DiversifyNumericPrior):
        return (
            action.type,
            action.chunk_id,
            action.target,
            float(action.min),
            float(action.max),
            str(action.strength),
            float(action.confidence),
        )
    if isinstance(action, SetBooleanPrior):
        return (
            action.type,
            action.chunk_id,
            action.target,
            float(action.p_true),
            str(action.strength),
            float(action.confidence),
        )
    return (type(action).__name__,)


def _constraint_sort_key(constraint: Constraint) -> tuple[object, ...]:
    # Keep deterministic; predicate_ast is normalized by payload + JSON sorting in artifacts.
    if isinstance(constraint, Resample):
        return ("Resample", int(constraint.max_retries))
    return ("Reject",)


def _action_to_payload(action: Action) -> dict[str, object]:
    if isinstance(action, PreferCategorical):
        return {
            "type": "PreferCategorical",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "option_idx": int(action.option_idx),
            "strength": action.strength,
            "confidence": float(action.confidence),
            "rationale": action.rationale,
        }
    if isinstance(action, AvoidCategorical):
        return {
            "type": "AvoidCategorical",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "option_idx": int(action.option_idx),
            "strength": action.strength,
            "confidence": float(action.confidence),
            "rationale": action.rationale,
        }
    if isinstance(action, SetNumericPrior):
        return {
            "type": "SetNumericPrior",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "mean": float(action.mean),
            "dev": float(action.dev),
            "strength": action.strength,
            "confidence": float(action.confidence),
            "rationale": action.rationale,
        }
    if isinstance(action, ClampNumeric):
        return {
            "type": "ClampNumeric",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "min": float(action.min),
            "max": float(action.max),
            "confidence": float(action.confidence),
            "rationale": action.rationale,
        }
    if isinstance(action, DiversifyNumericPrior):
        return {
            "type": "DiversifyNumericPrior",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "min": float(action.min),
            "max": float(action.max),
            "strength": action.strength,
            "confidence": float(action.confidence),
            "rationale": action.rationale,
        }
    if isinstance(action, SetBooleanPrior):
        return {
            "type": "SetBooleanPrior",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "p_true": float(action.p_true),
            "strength": action.strength,
            "confidence": float(action.confidence),
            "rationale": action.rationale,
        }
    raise AssertionError(f"Unhandled action type: {type(action)}")


def _constraint_to_payload(constraint: Constraint) -> dict[str, object]:
    if isinstance(constraint, Resample):
        return {
            "type": "Resample",
            "predicate_ast": _predicate_to_payload(constraint.predicate_ast),
            "max_retries": int(constraint.max_retries),
        }
    if isinstance(constraint, Reject):
        return {
            "type": "Reject",
            "predicate_ast": _predicate_to_payload(constraint.predicate_ast),
        }
    raise AssertionError(f"Unhandled constraint type: {type(constraint)}")


def _predicate_to_payload(node: object) -> dict[str, object]:
    from hypergoal.optimization.hyperpriors.actions.predicates import (
        And,
        ChoiceIn,
        Or,
        PipelineHasAlgorithm,
        ValueGt,
        ValueInRange,
        ValueLt,
    )

    if isinstance(node, And):
        return {"op": "and", "args": [_predicate_to_payload(a) for a in node.args]}
    if isinstance(node, Or):
        return {"op": "or", "args": [_predicate_to_payload(a) for a in node.args]}
    if isinstance(node, PipelineHasAlgorithm):
        return {"op": "pipeline_has_algorithm", "algorithm_fqcn": node.algorithm_fqcn}
    if isinstance(node, ChoiceIn):
        return {
            "op": "choice_in",
            "target": node.target,
            "option_idx": list(node.option_idx),
        }
    if isinstance(node, ValueLt):
        return {
            "op": "value_lt",
            "target": node.target,
            "value": float(node.value),
        }
    if isinstance(node, ValueGt):
        return {
            "op": "value_gt",
            "target": node.target,
            "value": float(node.value),
        }
    if isinstance(node, ValueInRange):
        return {
            "op": "value_in_range",
            "target": node.target,
            "min": float(node.min),
            "max": float(node.max),
        }
    raise AssertionError(f"Unhandled predicate type: {type(node)}")
