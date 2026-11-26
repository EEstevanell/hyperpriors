"""Hyperpriors Actions DSL core (production v1).

This package is intentionally strategy-agnostic:
- schemas + typed IR (ActionEnvelope, ActionSurfaceIndex, actions/constraints),
- strict validation with partial acceptance and pinned reason codes,
- deterministic effective-policy shaping to an Effective model (Base model unchanged),
- bounded predicate AST parsing/evaluation for constraints,
- deterministic, schema-validated audit artifact payload builders.
"""

from hypergoal.optimization.hyperpriors.actions.apply import (
    AppliedEffectivePolicy,
    EffectivePolicyEffect,
    apply_actions_to_effective_model,
)
from hypergoal.optimization.hyperpriors.actions.artifacts import (
    action_envelope_to_payload,
    build_constraints_summary_payload,
    build_effective_policy_effects_payload,
    build_effective_policy_summary_payload,
    build_validation_report_payload,
    write_validated_artifact_json,
)
from hypergoal.optimization.hyperpriors.actions.errors import HyperpriorsActionError
from hypergoal.optimization.hyperpriors.actions.predicates import (
    PredicateAst,
    PredicateLimits,
    decision_trace_from_sampler_decisions,
    evaluate_predicate,
    parse_predicate_ast,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionEnvelope,
    ActionSurfaceIndex,
    Constraint,
    Reject,
    Resample,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    ActionValidationResult,
    load_action_envelope_payload,
    load_action_surface_index_payload,
    validate_action_envelope_against_surface,
)

__all__ = [
    "Action",
    "ActionEnvelope",
    "ActionSurfaceIndex",
    "ActionValidationPolicy",
    "ActionValidationResult",
    "AppliedEffectivePolicy",
    "Constraint",
    "EffectivePolicyEffect",
    "HyperpriorsActionError",
    "PredicateAst",
    "PredicateLimits",
    "Reject",
    "Resample",
    "action_envelope_to_payload",
    "apply_actions_to_effective_model",
    "build_constraints_summary_payload",
    "build_effective_policy_effects_payload",
    "build_effective_policy_summary_payload",
    "build_validation_report_payload",
    "decision_trace_from_sampler_decisions",
    "evaluate_predicate",
    "load_action_envelope_payload",
    "load_action_surface_index_payload",
    "parse_predicate_ast",
    "validate_action_envelope_against_surface",
    "write_validated_artifact_json",
]
