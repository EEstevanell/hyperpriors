"""Shared legality checks for strategy-local action proposals.

These helpers are intentionally narrower than the full Action DSL validator:
they validate one stage-local proposal against a typed target so strategies can
reject invalid model-emitted entries before envelope compilation/runtime
validation.
"""

from __future__ import annotations

from dataclasses import dataclass

from hypergoal.optimization.hyperpriors.actions.types import (
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)


@dataclass(frozen=True, slots=True)
class ProposalValidationIssue:
    reason: str
    details: dict[str, object]


def validate_action_confidence(*, confidence: float) -> ProposalValidationIssue | None:
    if not (0.0 <= confidence <= 1.0):
        return ProposalValidationIssue(
            reason="invalid_confidence",
            details={"confidence": confidence, "min": 0.0, "max": 1.0},
        )
    return None


def validate_categorical_option_label(
    *,
    target: CategoricalTarget,
    option_label: str,
) -> ProposalValidationIssue | None:
    valid_labels = {
        option.label
        for option in target.option_catalog
        if isinstance(option.label, str) and option.label.strip()
    }
    if option_label not in valid_labels:
        return ProposalValidationIssue(
            reason="unknown_option_label",
            details={
                "target": target.target,
                "option_label": option_label,
                "allowed_option_labels": sorted(valid_labels),
            },
        )
    return None


def validate_numeric_prior_values(
    *,
    target: NumericTarget,
    mean: float,
    dev: float,
) -> ProposalValidationIssue | None:
    bounds = target.bounds
    if not (bounds.mean_min <= mean <= bounds.mean_max):
        return ProposalValidationIssue(
            reason="mean_oob",
            details={
                "target": target.target,
                "mean": mean,
                "mean_min": bounds.mean_min,
                "mean_max": bounds.mean_max,
            },
        )
    if not (bounds.dev_min <= dev <= bounds.dev_max):
        return ProposalValidationIssue(
            reason="dev_oob",
            details={
                "target": target.target,
                "dev": dev,
                "dev_min": bounds.dev_min,
                "dev_max": bounds.dev_max,
            },
        )
    return None


def validate_numeric_clamp_values(
    *,
    target: NumericTarget,
    lo: float,
    hi: float,
) -> ProposalValidationIssue | None:
    bounds = target.bounds
    if lo > hi:
        return ProposalValidationIssue(
            reason="invalid_clamp",
            details={"target": target.target, "lo": lo, "hi": hi},
        )
    if lo < bounds.clamp_min or hi > bounds.clamp_max:
        return ProposalValidationIssue(
            reason="invalid_clamp",
            details={
                "target": target.target,
                "lo": lo,
                "hi": hi,
                "clamp_min": bounds.clamp_min,
                "clamp_max": bounds.clamp_max,
            },
        )
    return None


def validate_boolean_prior_value(
    *,
    target: BooleanTarget,
    p_true: float,
) -> ProposalValidationIssue | None:
    bounds = target.bounds
    if not (bounds.p_true_min <= p_true <= bounds.p_true_max):
        return ProposalValidationIssue(
            reason="p_true_oob",
            details={
                "target": target.target,
                "p_true": p_true,
                "p_true_min": bounds.p_true_min,
                "p_true_max": bounds.p_true_max,
            },
        )
    return None
