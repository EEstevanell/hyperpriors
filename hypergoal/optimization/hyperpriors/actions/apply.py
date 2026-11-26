"""Effective-policy application semantics for the Hyperpriors Actions DSL."""

from __future__ import annotations

from dataclasses import dataclass
import math

from hypergoal.core.registry import PIPE_SENTINEL_END, PIPE_SENTINEL_START
from hypergoal.optimization.hyperpriors.actions.categorical_catalog import (
    option_label_by_idx,
)
from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsOverlayApplyError,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionSurfaceIndex,
    AvoidCategorical,
    BooleanTarget,
    ClampNumeric,
    CategoricalTarget,
    DiversifyNumericPrior,
    NumericTarget,
    PreferCategorical,
    SetBooleanPrior,
    SetNumericPrior,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.params import default_numeric_dev

_CATEGORICAL_EPS = 1e-9
_BOOLEAN_EPS = 1e-2
_STRUCTURE_SENTINELS = frozenset({PIPE_SENTINEL_START, PIPE_SENTINEL_END})
_ODDS_MULTIPLIER_BY_STRENGTH = {
    "weak": 1.5,
    "moderate": 3.0,
    "strong": 6.0,
}
_PRIOR_WEIGHT_BY_STRENGTH = {
    "weak": 0.5,
    "moderate": 1.0,
    "strong": 2.0,
}


@dataclass(frozen=True, slots=True)
class EffectivePolicyEffect:
    chunk_id: str
    target: str
    effect_kind: str
    requested_strength: str | None
    confidence: float | None
    rationale: str | None
    option_idx: int | None
    option_label: str | None
    base_probability: float | None
    effective_probability: float | None
    base_summary: dict[str, float] | None
    effective_summary: dict[str, float] | None
    odds_ratio_shift: float | None
    equivalent_effect_shift: float | None
    minimum_effect_target: float | None
    minimum_effect_achieved: bool | None
    option_rank_before: int | None
    option_rank_after: int | None


@dataclass(frozen=True, slots=True)
class AppliedEffectivePolicy:
    effective_model: ProbabilityModel
    touched_targets: int
    empty_normalized_plan: bool
    effects: tuple[EffectivePolicyEffect, ...]
    withheld_family: str | None = None
    withheld_actions: tuple[Action, ...] = ()


def apply_actions_to_effective_model(
    *,
    base_model: ProbabilityModel,
    surface: ActionSurfaceIndex,
    accepted_actions: tuple[Action, ...],
) -> AppliedEffectivePolicy:
    """Apply accepted actions as runtime-owned effective-policy shaping."""

    effective = base_model.clone()
    target_by_key = surface.target_lookup()
    by_target: dict[tuple[str, str], list[Action]] = {}
    for action in accepted_actions:
        key = (action.chunk_id, action.target)
        by_target.setdefault(key, []).append(action)

    effects: list[EffectivePolicyEffect] = []
    for key in sorted(by_target.keys()):
        target = target_by_key.get(key)
        if target is None:
            raise HyperpriorsOverlayApplyError(
                "Accepted action references unknown target.",
                details={"chunk_id": key[0], "target": key[1]},
            )
        actions = by_target[key]
        if isinstance(target, CategoricalTarget):
            effects.extend(
                _apply_categorical_target(
                    effective=effective,
                    base_model=base_model,
                    surface=surface,
                    target=target,
                    actions=actions,
                )
            )
            continue
        if isinstance(target, NumericTarget):
            effects.extend(
                _apply_numeric_target(
                    effective=effective,
                    base_model=base_model,
                    target=target,
                    actions=actions,
                )
            )
            continue
        if isinstance(target, BooleanTarget):
            effects.extend(
                _apply_boolean_target(
                    effective=effective,
                    base_model=base_model,
                    target=target,
                    actions=actions,
                )
            )
            continue
        raise AssertionError(f"Unhandled target type: {type(target)}")

    return AppliedEffectivePolicy(
        effective_model=effective,
        touched_targets=len(by_target),
        empty_normalized_plan=len(by_target) == 0,
        effects=tuple(effects),
    )


def _apply_categorical_target(
    *,
    effective: ProbabilityModel,
    base_model: ProbabilityModel,
    surface: ActionSurfaceIndex,
    target: CategoricalTarget,
    actions: list[Action],
) -> list[EffectivePolicyEffect]:
    ordered_option_indices = [entry.option_idx for entry in target.option_catalog]
    base_weights = _categorical_base_weights(base_model=base_model, target=target)
    current_weights = _categorical_model_weights(model=effective, target=target)
    option_labels = option_label_by_idx(target.option_catalog)
    scores: dict[int, float] = {}
    strongest_strength: dict[int, str] = {}
    max_confidence: dict[int, float] = {}
    rationale_by_option: dict[int, str | None] = {}

    for action in actions:
        if not isinstance(action, (PreferCategorical, AvoidCategorical)):
            continue
        score = _categorical_score(action)
        option_idx = int(action.option_idx)
        scores[option_idx] = scores.get(option_idx, 0.0) + score
        strongest_strength[option_idx] = _stronger_strength(
            strongest_strength.get(option_idx), action.strength
        )
        max_confidence[option_idx] = max(
            max_confidence.get(option_idx, 0.0), float(action.confidence)
        )
        if rationale_by_option.get(option_idx) is None and action.rationale is not None:
            rationale_by_option[option_idx] = action.rationale

    effective_weights = [
        max(_CATEGORICAL_EPS, current_weight * math.exp(scores.get(option_idx, 0.0)))
        for option_idx, current_weight in zip(
            ordered_option_indices, current_weights, strict=True
        )
    ]
    _set_categorical_target_weights(
        model=effective,
        target=target,
        weights=effective_weights,
    )
    if target.target_family == "algorithm_global":
        _project_algorithm_global_scores_to_parameter_targets(
            effective=effective,
            surface=surface,
            score_by_label={
                option_labels.get(option_idx): score
                for option_idx, score in scores.items()
                if option_labels.get(option_idx) is not None
            },
        )

    base_probs = _normalize(base_weights)
    effective_probs = _normalize(effective_weights)
    effects: list[EffectivePolicyEffect] = []
    for option_idx in sorted(scores):
        option_position = ordered_option_indices.index(option_idx)
        strength = strongest_strength[option_idx]
        base_probability = base_probs[option_position]
        effective_probability = effective_probs[option_position]
        odds_ratio_shift = _odds_ratio_shift(
            base_probability=base_probability,
            effective_probability=effective_probability,
        )
        minimum_effect_target = _minimum_effect_target(
            score=scores[option_idx],
            requested_strength=strength,
        )
        minimum_effect_achieved = _minimum_effect_achieved(
            score=scores[option_idx],
            requested_strength=strength,
            odds_ratio_shift=odds_ratio_shift,
        )
        effects.append(
            EffectivePolicyEffect(
                chunk_id=target.chunk_id,
                target=target.target,
                effect_kind="categorical_odds_shift",
                requested_strength=strength,
                confidence=max_confidence.get(option_idx),
                rationale=rationale_by_option.get(option_idx),
                option_idx=option_idx,
                option_label=option_labels.get(option_idx),
                base_probability=base_probability,
                effective_probability=effective_probability,
                base_summary=None,
                effective_summary=None,
                odds_ratio_shift=odds_ratio_shift,
                equivalent_effect_shift=effective_probability - base_probability,
                minimum_effect_target=minimum_effect_target,
                minimum_effect_achieved=minimum_effect_achieved,
                option_rank_before=_rank_for_option(base_probs, option_position),
                option_rank_after=_rank_for_option(effective_probs, option_position),
            )
        )
    return effects


def _apply_numeric_target(
    *,
    effective: ProbabilityModel,
    base_model: ProbabilityModel,
    target: NumericTarget,
    actions: list[Action],
) -> list[EffectivePolicyEffect]:
    effects: list[EffectivePolicyEffect] = []
    prior_actions = [
        action for action in actions if isinstance(action, SetNumericPrior)
    ]
    if prior_actions:
        base_numeric = base_model.get_numeric(target.target)
        mean0 = (
            float(base_numeric.mean)
            if base_numeric is not None
            else (target.bounds.mean_min + target.bounds.mean_max) / 2.0
        )
        dev0 = (
            float(base_numeric.dev)
            if base_numeric is not None
            else default_numeric_dev(target.bounds.mean_min, target.bounds.mean_max)
        )
        mean_new, dev_new, weight_effective = _compose_numeric(
            mean0=mean0,
            dev0=dev0,
            priors=prior_actions,
        )
        effective.set_numeric(target.target, mean=mean_new, dev=dev_new)
        strongest_action = _strongest_prior_action(prior_actions)
        effects.append(
            EffectivePolicyEffect(
                chunk_id=target.chunk_id,
                target=target.target,
                effect_kind="numeric_prior_shift",
                requested_strength=strongest_action.strength,
                confidence=float(strongest_action.confidence),
                rationale=strongest_action.rationale,
                option_idx=None,
                option_label=None,
                base_probability=None,
                effective_probability=None,
                base_summary={"mean": mean0, "dev": dev0},
                effective_summary={"mean": mean_new, "dev": dev_new},
                odds_ratio_shift=None,
                equivalent_effect_shift=abs(mean_new - mean0),
                minimum_effect_target=_PRIOR_WEIGHT_BY_STRENGTH[
                    strongest_action.strength
                ],
                minimum_effect_achieved=weight_effective
                >= _PRIOR_WEIGHT_BY_STRENGTH[strongest_action.strength],
                option_rank_before=None,
                option_rank_after=None,
            )
        )

    diversify_actions = [
        action for action in actions if isinstance(action, DiversifyNumericPrior)
    ]
    if diversify_actions:
        diversify_min, diversify_max = _compose_diversify_intervals(diversify_actions)
        effective.set_numeric_uniform(
            target.target,
            min=diversify_min,
            max=diversify_max,
        )
        strongest_action = _strongest_prior_action(diversify_actions)
        base_uniform = base_model.get_numeric_uniform(target.target)
        base_min = (
            float(base_uniform[0])
            if base_uniform is not None
            else float(target.bounds.clamp_min)
        )
        base_max = (
            float(base_uniform[1])
            if base_uniform is not None
            else float(target.bounds.clamp_max)
        )
        effects.append(
            EffectivePolicyEffect(
                chunk_id=target.chunk_id,
                target=target.target,
                effect_kind="numeric_diversify",
                requested_strength=strongest_action.strength,
                confidence=float(strongest_action.confidence),
                rationale=strongest_action.rationale,
                option_idx=None,
                option_label=None,
                base_probability=None,
                effective_probability=None,
                base_summary={"min": base_min, "max": base_max},
                effective_summary={"min": diversify_min, "max": diversify_max},
                odds_ratio_shift=None,
                equivalent_effect_shift=(diversify_max - diversify_min)
                - (base_max - base_min),
                minimum_effect_target=None,
                minimum_effect_achieved=None,
                option_rank_before=None,
                option_rank_after=None,
            )
        )

    clamp_actions = [action for action in actions if isinstance(action, ClampNumeric)]
    if clamp_actions:
        clamp_min, clamp_max = _compose_clamps(clamp_actions)
        effective.set_numeric_clamp(target.target, min=clamp_min, max=clamp_max)
        strongest_action = max(
            clamp_actions, key=lambda action: float(action.confidence)
        )
        base_clamp = base_model.get_numeric_clamp(target.target)
        base_min = (
            float(base_clamp[0])
            if base_clamp is not None
            else float(target.bounds.clamp_min)
        )
        base_max = (
            float(base_clamp[1])
            if base_clamp is not None
            else float(target.bounds.clamp_max)
        )
        effects.append(
            EffectivePolicyEffect(
                chunk_id=target.chunk_id,
                target=target.target,
                effect_kind="numeric_clamp",
                requested_strength=None,
                confidence=float(strongest_action.confidence),
                rationale=strongest_action.rationale,
                option_idx=None,
                option_label=None,
                base_probability=None,
                effective_probability=None,
                base_summary={"min": base_min, "max": base_max},
                effective_summary={"min": clamp_min, "max": clamp_max},
                odds_ratio_shift=None,
                equivalent_effect_shift=(base_max - base_min) - (clamp_max - clamp_min),
                minimum_effect_target=None,
                minimum_effect_achieved=None,
                option_rank_before=None,
                option_rank_after=None,
            )
        )

    return effects


def _apply_boolean_target(
    *,
    effective: ProbabilityModel,
    base_model: ProbabilityModel,
    target: BooleanTarget,
    actions: list[Action],
) -> list[EffectivePolicyEffect]:
    prior_actions = [
        action for action in actions if isinstance(action, SetBooleanPrior)
    ]
    if not prior_actions:
        return []

    base_probability = base_model.get_boolean(target.target)
    p0 = float(base_probability) if base_probability is not None else 0.5
    p_new, weight_effective = _compose_boolean(p0=p0, priors=prior_actions)
    effective.set_boolean(target.target, p_true=p_new)
    strongest_action = _strongest_prior_action(prior_actions)
    return [
        EffectivePolicyEffect(
            chunk_id=target.chunk_id,
            target=target.target,
            effect_kind="boolean_prior_shift",
            requested_strength=strongest_action.strength,
            confidence=float(strongest_action.confidence),
            rationale=strongest_action.rationale,
            option_idx=None,
            option_label=None,
            base_probability=p0,
            effective_probability=p_new,
            base_summary={"p_true": p0},
            effective_summary={"p_true": p_new},
            odds_ratio_shift=_boolean_odds_ratio_shift(
                base_probability=p0,
                effective_probability=p_new,
            ),
            equivalent_effect_shift=abs(p_new - p0),
            minimum_effect_target=_PRIOR_WEIGHT_BY_STRENGTH[strongest_action.strength],
            minimum_effect_achieved=weight_effective
            >= _PRIOR_WEIGHT_BY_STRENGTH[strongest_action.strength],
            option_rank_before=None,
            option_rank_after=None,
        )
    ]


def _categorical_base_weights(
    *, base_model: ProbabilityModel, target: CategoricalTarget
) -> list[float]:
    return _categorical_model_weights(model=base_model, target=target)


def _categorical_model_weights(
    *, model: ProbabilityModel, target: CategoricalTarget
) -> list[float]:
    if target.target_family == "parameter":
        base = model.get_categorical(target.target, n_options=target.n_options)
        weights = list(base) if base is not None else [1.0] * target.n_options
        return [max(_CATEGORICAL_EPS, float(weight)) for weight in weights]

    labels_by_idx = option_label_by_idx(target.option_catalog)
    weights: list[float] = []
    for entry in target.option_catalog:
        label = labels_by_idx.get(entry.option_idx)
        if not isinstance(label, str) or not label.strip():
            raise HyperpriorsOverlayApplyError(
                "Categorical structure target requires a non-empty option label.",
                details={"target": target.target, "option_idx": entry.option_idx},
            )
        if target.target_family == "algorithm_global":
            weight = model.get_pipe_node_weight(label)
            weights.append(1.0 if weight is None else float(weight))
        elif target.target_family == "algorithm_edge":
            weight = model.get_pipe_transition_delta(target.target, label)
            weights.append(1.0 if weight is None else float(weight))
        else:
            raise HyperpriorsOverlayApplyError(
                "Unsupported categorical target family.",
                details={
                    "target": target.target,
                    "target_family": target.target_family,
                },
            )
    return [max(_CATEGORICAL_EPS, weight) for weight in weights]


def _project_algorithm_global_scores_to_parameter_targets(
    *,
    effective: ProbabilityModel,
    surface: ActionSurfaceIndex,
    score_by_label: dict[str, float],
) -> None:
    if not score_by_label:
        return

    for candidate in surface.targets:
        if not isinstance(candidate, CategoricalTarget):
            continue
        if candidate.target_family != "parameter":
            continue
        labels_by_idx = option_label_by_idx(candidate.option_catalog)
        if not any(
            isinstance(label, str) and label in score_by_label
            for label in labels_by_idx.values()
        ):
            continue
        current_weights = _categorical_model_weights(model=effective, target=candidate)
        projected_weights = [
            max(
                _CATEGORICAL_EPS,
                current_weight
                * math.exp(
                    score_by_label.get(labels_by_idx.get(entry.option_idx, ""), 0.0)
                ),
            )
            for entry, current_weight in zip(
                candidate.option_catalog, current_weights, strict=True
            )
        ]
        _set_categorical_target_weights(
            model=effective,
            target=candidate,
            weights=projected_weights,
        )


def _set_categorical_target_weights(
    *,
    model: ProbabilityModel,
    target: CategoricalTarget,
    weights: list[float],
) -> None:
    if target.target_family == "parameter":
        model.set_categorical(target.target, weights=weights)
        return

    labels_by_idx = option_label_by_idx(target.option_catalog)
    for entry, new_weight in zip(target.option_catalog, weights, strict=True):
        label = labels_by_idx.get(entry.option_idx)
        if not isinstance(label, str) or not label.strip():
            raise HyperpriorsOverlayApplyError(
                "Categorical structure target requires a non-empty option label.",
                details={"target": target.target, "option_idx": entry.option_idx},
            )
        if label in _STRUCTURE_SENTINELS:
            raise HyperpriorsOverlayApplyError(
                "Global algorithm action cannot target structure sentinel labels.",
                details={
                    "target": target.target,
                    "option_idx": entry.option_idx,
                    "label": label,
                },
            )
        if target.target_family == "algorithm_global":
            model._pipe_node_weight[label] = max(model.eps, float(new_weight))
        elif target.target_family == "algorithm_edge":
            model._pipe_transition_delta[(target.target, label)] = max(
                model.eps,
                float(new_weight),
            )
        else:
            raise HyperpriorsOverlayApplyError(
                "Unsupported categorical target family.",
                details={
                    "target": target.target,
                    "target_family": target.target_family,
                },
            )


def _categorical_score(action: PreferCategorical | AvoidCategorical) -> float:
    multiplier = float(_ODDS_MULTIPLIER_BY_STRENGTH[action.strength])
    if isinstance(action, PreferCategorical):
        return math.log(multiplier)
    return -math.log(multiplier)


def _prior_blend(total_weight: float) -> float:
    """Share of a numeric/boolean prior in the Effective value: ``w / (1 + w)``.

    The learned Base value counts as one unit of evidence and the prior as ``w`` units
    (weak 0.5 -> 1/3, moderate 1.0 -> 1/2, strong 2.0 -> 2/3), so a prior biases
    sampling without ever fully replacing what the search has learned.
    """

    return float(total_weight) / (1.0 + float(total_weight))


def _compose_numeric(
    *, mean0: float, dev0: float, priors: list[SetNumericPrior]
) -> tuple[float, float, float]:
    weights = [_PRIOR_WEIGHT_BY_STRENGTH[action.strength] for action in priors]
    total = sum(weights)
    if total <= 0.0:
        return mean0, dev0, 0.0
    mean_eff = (
        sum(
            action.mean * weight for action, weight in zip(priors, weights, strict=True)
        )
        / total
    )
    dev_eff = (
        sum(action.dev * weight for action, weight in zip(priors, weights, strict=True))
        / total
    )
    weight_effective = total
    blend = _prior_blend(total)
    mean_new = (1.0 - blend) * mean0 + blend * mean_eff
    dev_new = max(0.0, (1.0 - blend) * max(0.0, dev0) + blend * max(0.0, dev_eff))
    return mean_new, dev_new, weight_effective


def _compose_boolean(
    *, p0: float, priors: list[SetBooleanPrior]
) -> tuple[float, float]:
    weights = [_PRIOR_WEIGHT_BY_STRENGTH[action.strength] for action in priors]
    total = sum(weights)
    if total <= 0.0:
        return p0, 0.0
    p_eff = (
        sum(
            action.p_true * weight
            for action, weight in zip(priors, weights, strict=True)
        )
        / total
    )
    blend = _prior_blend(total)
    p_new = max(0.0, min(1.0, (1.0 - blend) * p0 + blend * p_eff))
    return p_new, total


def _compose_clamps(clamps: list[ClampNumeric]) -> tuple[float, float]:
    mins = [float(action.min) for action in clamps]
    maxs = [float(action.max) for action in clamps]
    clamp_min = max(mins)
    clamp_max = min(maxs)
    if clamp_min > clamp_max:
        raise HyperpriorsOverlayApplyError(
            "ClampNumeric composition produced an empty intersection.",
            details={"min": clamp_min, "max": clamp_max},
        )
    return clamp_min, clamp_max


def _compose_diversify_intervals(
    actions: list[DiversifyNumericPrior],
) -> tuple[float, float]:
    diversify_min = max(float(action.min) for action in actions)
    diversify_max = min(float(action.max) for action in actions)
    if diversify_min > diversify_max:
        raise HyperpriorsOverlayApplyError(
            "DiversifyNumericPrior composition produced an empty intersection.",
            details={"min": diversify_min, "max": diversify_max},
        )
    return diversify_min, diversify_max


def _normalize(weights: list[float]) -> list[float]:
    total = sum(weights)
    if total <= 0.0:
        raise HyperpriorsOverlayApplyError(
            "Effective-policy shaping produced a degenerate categorical distribution.",
            details={"weights": weights},
        )
    return [float(weight) / float(total) for weight in weights]


def _rank_for_option(probabilities: list[float], option_idx: int) -> int:
    ordered = sorted(
        enumerate(probabilities),
        key=lambda item: (-float(item[1]), int(item[0])),
    )
    for rank, (idx, _probability) in enumerate(ordered, start=1):
        if idx == option_idx:
            return rank
    raise AssertionError(f"Option index {option_idx} missing from probability ranking.")


def _odds_ratio_shift(
    *, base_probability: float, effective_probability: float
) -> float:
    def odds(probability: float) -> float:
        clipped = min(max(float(probability), _CATEGORICAL_EPS), 1.0 - _CATEGORICAL_EPS)
        return clipped / (1.0 - clipped)

    return odds(effective_probability) / odds(base_probability)


def _boolean_odds_ratio_shift(
    *, base_probability: float, effective_probability: float
) -> float:
    def odds(p: float) -> float:
        clipped = min(max(float(p), _BOOLEAN_EPS), 1.0 - _BOOLEAN_EPS)
        return clipped / (1.0 - clipped)

    return odds(effective_probability) / odds(base_probability)


def _minimum_effect_target(*, score: float, requested_strength: str) -> float:
    direction = 1.0 if score >= 0.0 else -1.0
    multiplier = float(_ODDS_MULTIPLIER_BY_STRENGTH[requested_strength])
    return multiplier if direction >= 0.0 else 1.0 / multiplier


def _minimum_effect_achieved(
    *, score: float, requested_strength: str, odds_ratio_shift: float
) -> bool:
    target = _minimum_effect_target(score=score, requested_strength=requested_strength)
    if score >= 0.0:
        return odds_ratio_shift >= target
    return odds_ratio_shift <= target


def _stronger_strength(current: str | None, candidate: str) -> str:
    order = {"weak": 0, "moderate": 1, "strong": 2}
    if current is None or order[candidate] > order[current]:
        return candidate
    return current


def _strongest_prior_action(
    actions: (
        list[SetNumericPrior] | list[SetBooleanPrior] | list[DiversifyNumericPrior]
    ),
) -> SetNumericPrior | SetBooleanPrior | DiversifyNumericPrior:
    order = {"weak": 0, "moderate": 1, "strong": 2}
    return max(
        actions,
        key=lambda action: (order[action.strength], float(action.confidence)),
    )
