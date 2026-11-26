"""Hierarchical prompt text for the interventions of earlier generations.

An algorithm-level odds request is shown with the evaluations the algorithm received
in the generation it was applied to; a parameter-level effect with what was requested
and what the sampling distribution became. The single-chunk effect text, which labels
effects as realized or not, stays in ``context/prior_effects_summary.py``.

The effects recorded under ``gen_{g}/final`` were applied when generation ``g`` was
sampled.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import cast

from hypergoal.optimization.hyperpriors.actions.apply import EffectivePolicyEffect
from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    SemanticStrength,
    SetBooleanPrior,
    SetNumericPrior,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    load_action_envelope_payload,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    GenerationEvaluationCounts,
    format_generation_range,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalHyperpriorError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    fmt_trace_number,
)

EFFECT_HISTORY_LOOKBACK_GENS = 3

_GLOBAL_ALGORITHM_TARGET = "__ALGORITHM_GLOBAL__"
_EFFECTS_FILENAME = "effective_policy_effects.json"
_EFFECTS_SCHEMA_FILENAME = "effective_policy_effects.schema.json"
_ENVELOPE_FILENAME = "action_envelope.json"
_STRENGTHS: frozenset[str] = frozenset(("weak", "moderate", "strong"))
_PRIOR_EFFECT_KINDS = frozenset(("numeric_prior_shift", "boolean_prior_shift"))

_NO_PRIOR_EFFECTS_AVAILABLE = "No prior generation effects available."
_NO_PRIOR_EFFECTS_RECORDED = "No prior generation effects recorded."
_NO_ALGORITHM_HISTORY = "No recent algorithm-level effect history available."
# A nested algorithm is chosen by its host's selector parameter; its odds are never read.
_NESTED_REQUEST_NOTE = "no effect on nested selection"
_NO_PARAMETER_HISTORY = "No recent parameter-level effect history available."


@dataclass(frozen=True, slots=True)
class AlgorithmOddsRequest:
    """One algorithm-level odds request, applied when ``generation`` was sampled."""

    generation: int
    strength: SemanticStrength
    requested_odds: float
    """The requested odds multiplier: k for a preference, 1/k for an avoid."""


def load_algorithm_odds_requests(
    gen_dir: Path | None,
    *,
    generations: Iterable[int],
) -> dict[str, tuple[AlgorithmOddsRequest, ...]]:
    """Read the algorithm-level odds requests applied to ``generations``.

    Returns the requests per algorithm in ascending generation order; algorithms
    without a request are absent. A generation without recorded effects has none.

    Raises:
        HierarchicalHyperpriorError: If a recorded effects file is unreadable or
            malformed, or holds two requests for one algorithm.
    """

    if gen_dir is None:
        return {}
    requests: defaultdict[str, list[AlgorithmOddsRequest]] = defaultdict(list)
    for generation in sorted(set(generations)):
        for effect in _load_recorded_effects(gen_dir, generation) or ():
            if effect.target != _GLOBAL_ALGORITHM_TARGET:
                continue
            algorithm_id = effect.option_label
            if not algorithm_id:
                raise HierarchicalHyperpriorError(
                    "Recorded algorithm-level effect names no algorithm.",
                    details={
                        "generation": generation,
                        "effect": _effect_details(effect),
                    },
                )
            algorithm_requests = requests[algorithm_id]
            if algorithm_requests and algorithm_requests[-1].generation == generation:
                raise HierarchicalHyperpriorError(
                    "Recorded effects hold two algorithm-level requests for one "
                    "algorithm in one generation.",
                    details={"generation": generation, "algorithm_id": algorithm_id},
                )
            algorithm_requests.append(
                AlgorithmOddsRequest(
                    generation=generation,
                    strength=_require_strength(effect),
                    requested_odds=_require_requested_odds(effect),
                )
            )
    return {
        algorithm_id: tuple(items) for algorithm_id, items in sorted(requests.items())
    }


def render_odds_request(request: AlgorithmOddsRequest) -> str:
    """Render ``requested odds ×6 (strong)`` or ``requested odds ÷3 (moderate)``."""

    return _requested_odds_text(
        requested_odds=request.requested_odds, strength=request.strength
    )


def render_generation_request_fragment(
    *,
    generation: int,
    counts: GenerationEvaluationCounts,
    algorithm_id: str,
    request: AlgorithmOddsRequest | None,
    nested: bool = False,
) -> str:
    """Render ``gen 3: 15 of 20 evals | requested odds ×6 (strong)``.

    A generation without a request for the algorithm renders ``| no request``. For a
    ``nested`` algorithm the request is marked as having no effect on its selection.

    Raises:
        ValueError: If ``request`` belongs to another generation.
    """

    if request is not None and request.generation != generation:
        raise ValueError(
            f"Odds request of gen {request.generation} rendered for gen {generation}."
        )
    if request is None:
        request_text = "no request"
    elif nested:
        request_text = f"{render_odds_request(request)}, {_NESTED_REQUEST_NOTE}"
    else:
        request_text = render_odds_request(request)
    received = _render_evaluations_received(counts, algorithm_id=algorithm_id)
    return f"gen {generation}: {received} | {request_text}"


def render_prior_parameter_effects(
    gen_dir: Path | None,
    generation: int,
    *,
    max_effects: int | None,
    owner: str | None = None,
) -> str:
    """Render the previous generation's parameter-level effects.

    The first line is a header naming the generation (``(gen N)``), followed by one
    ``- {target}...`` line per effect. With ``owner`` (a Stage-3 card), only the effects
    on that algorithm's parameters are rendered. Algorithm-level requests are left out:
    the Stage-2 search history and the algorithm-level history show them with the
    evaluations received. With ``max_effects``, the effects beyond it are counted in a
    closing ``- +k more not shown`` line.

    Raises:
        HierarchicalHyperpriorError: If the recorded effects or the accepted action
            envelope they came from are unreadable, malformed or inconsistent.
    """

    if gen_dir is None or generation == 0:
        return _NO_PRIOR_EFFECTS_AVAILABLE
    prior_generation = generation - 1
    effects = _load_recorded_effects(gen_dir, prior_generation)
    if effects is None:
        return _NO_PRIOR_EFFECTS_RECORDED
    parameter_effects = [
        effect
        for effect in effects
        if effect.target != _GLOBAL_ALGORITHM_TARGET
        and (owner is None or effect.target.startswith(f"{owner}_"))
    ]
    scope = "" if owner is None else " for this algorithm"
    if not parameter_effects:
        return (
            f"No parameter-level effects{scope} recorded in the prior generation "
            f"(gen {prior_generation})."
        )
    requested_priors = (
        _load_requested_prior_text(gen_dir, prior_generation)
        if any(
            effect.effect_kind in _PRIOR_EFFECT_KINDS for effect in parameter_effects
        )
        else {}
    )
    shown = (
        parameter_effects if max_effects is None else parameter_effects[:max_effects]
    )
    lines = [
        f"Prior generation (gen {prior_generation}) parameter-level effects{scope} "
        f"({len(parameter_effects)}):"
    ]
    lines.extend(
        f"- {_render_parameter_effect(effect, requested_priors=requested_priors)}"
        for effect in shown
    )
    hidden = len(parameter_effects) - len(shown)
    if hidden > 0:
        lines.append(f"- +{hidden} more not shown")
    return "\n".join(lines)


def render_algorithm_request_history(
    gen_dir: Path | None,
    generation: int,
    *,
    evaluation_counts: Mapping[int, GenerationEvaluationCounts],
    nested_algorithm_ids: frozenset[str],
    max_algorithms: int = 8,
) -> str:
    """Render the recent algorithm-level odds requests with the evaluations received.

    Covers the ``EFFECT_HISTORY_LOOKBACK_GENS`` generations before ``generation``.
    Algorithms are ordered by their latest request, newest first; each line lists its
    requests in generation order. Requests for ``nested_algorithm_ids`` are marked as
    having no effect on their selection.

    Raises:
        HierarchicalHyperpriorError: If the recorded effects are malformed, or a
            requested generation has no evaluation counts.
    """

    lookback = _lookback_generations(generation)
    if gen_dir is None or not lookback:
        return _NO_ALGORITHM_HISTORY
    requests = load_algorithm_odds_requests(gen_dir, generations=lookback)
    if not requests:
        return _NO_ALGORITHM_HISTORY
    ordered = sorted(
        requests.items(), key=lambda item: (-item[1][-1].generation, item[0])
    )
    shown = ordered[:max_algorithms]
    span = format_generation_range((lookback[0], lookback[-1]))
    lines = [
        f"Algorithm odds requests in {span}, most recently requested first "
        f"({_count_noun(len(ordered), 'algorithm')}):"
    ]
    for algorithm_id, algorithm_requests in shown:
        fragments = [
            render_generation_request_fragment(
                generation=request.generation,
                counts=_require_generation_counts(
                    evaluation_counts, generation=request.generation
                ),
                algorithm_id=algorithm_id,
                request=request,
                nested=algorithm_id in nested_algorithm_ids,
            )
            for request in algorithm_requests
        ]
        lines.append(f"- {algorithm_id}: " + "; ".join(fragments))
    hidden = len(ordered) - len(shown)
    if hidden > 0:
        lines.append(f"- +{_count_noun(hidden, 'more algorithm')} not shown")
    return "\n".join(lines)


def render_parameter_effect_history(
    gen_dir: Path | None,
    generation: int,
    *,
    max_effects: int = 12,
) -> str:
    """Render the recent parameter-level effects, newest generation first.

    Covers the ``EFFECT_HISTORY_LOOKBACK_GENS`` generations before ``generation``;
    within a generation, effects keep their recorded order.

    Raises:
        HierarchicalHyperpriorError: If a recorded effects file is malformed.
    """

    lookback = _lookback_generations(generation)
    if gen_dir is None or not lookback:
        return _NO_PARAMETER_HISTORY
    entries = [
        (prior_generation, effect)
        for prior_generation in reversed(lookback)
        for effect in _load_recorded_effects(gen_dir, prior_generation) or ()
        if effect.target != _GLOBAL_ALGORITHM_TARGET
    ]
    if not entries:
        return _NO_PARAMETER_HISTORY
    span = format_generation_range((lookback[0], lookback[-1]))
    lines = [f"Parameter-level effects in {span}, newest first ({len(entries)}):"]
    lines.extend(
        f"- gen {prior_generation} {_render_parameter_effect_brief(effect)}"
        for prior_generation, effect in entries[:max_effects]
    )
    hidden = len(entries) - max_effects
    if hidden > 0:
        lines.append(f"- +{hidden} more not shown")
    return "\n".join(lines)


def _render_parameter_effect(
    effect: EffectivePolicyEffect,
    *,
    requested_priors: Mapping[tuple[str, str], str],
) -> str:
    target = effect.target
    kind = effect.effect_kind
    if kind == "categorical_odds_shift":
        achieved = _odds_multiplier_text(
            _require_number(effect.odds_ratio_shift, effect)
        )
        return (
            f"{target}={_require_option_label(effect)}: "
            f"{_render_effect_odds_request(effect)} → sampling odds {achieved}"
        )
    if kind == "numeric_prior_shift":
        return (
            f"{target}: {_require_strength(effect)} numeric prior, requested "
            f"{_require_requested_prior(effect, requested_priors)}"
            f" → sampling mean {_summary_value(effect, 'base_summary', 'mean')}"
            f"→{_summary_value(effect, 'effective_summary', 'mean')},"
            f" dev {_summary_value(effect, 'base_summary', 'dev')}"
            f"→{_summary_value(effect, 'effective_summary', 'dev')}"
        )
    if kind == "boolean_prior_shift":
        base = fmt_trace_number(_require_number(effect.base_probability, effect))
        effective = fmt_trace_number(
            _require_number(effect.effective_probability, effect)
        )
        return (
            f"{target}: {_require_strength(effect)} boolean prior, requested "
            f"{_require_requested_prior(effect, requested_priors)}"
            f" → sampling p_true {base}→{effective}"
        )
    if kind == "numeric_diversify":
        return (
            f"{target}: numeric diversify → learned distribution replaced by uniform "
            f"{_effective_interval(effect)}"
        )
    if kind == "numeric_clamp":
        return (
            f"{target}: numeric clamp → draws restricted to "
            f"{_effective_interval(effect)}"
        )
    raise _unknown_effect_kind(effect)


def _render_parameter_effect_brief(effect: EffectivePolicyEffect) -> str:
    target = effect.target
    kind = effect.effect_kind
    if kind == "categorical_odds_shift":
        return (
            f"{target}={_require_option_label(effect)}: "
            f"{_render_effect_odds_request(effect)}"
        )
    if kind == "numeric_prior_shift":
        return f"{target}: {_require_strength(effect)} numeric prior"
    if kind == "boolean_prior_shift":
        return f"{target}: {_require_strength(effect)} boolean prior"
    if kind == "numeric_diversify":
        return f"{target}: numeric diversify, uniform {_effective_interval(effect)}"
    if kind == "numeric_clamp":
        return f"{target}: numeric clamp, {_effective_interval(effect)}"
    raise _unknown_effect_kind(effect)


def _render_effect_odds_request(effect: EffectivePolicyEffect) -> str:
    return _requested_odds_text(
        requested_odds=_require_requested_odds(effect),
        strength=_require_strength(effect),
    )


def _render_evaluations_received(
    counts: GenerationEvaluationCounts, *, algorithm_id: str
) -> str:
    """Render ``15 of 20 evals``: the evaluations of a generation that ran it."""

    return f"{counts.received(algorithm_id)} of {counts.total} evals"


def _requested_odds_text(*, requested_odds: float, strength: str) -> str:
    return f"requested odds {_odds_multiplier_text(requested_odds)} ({strength})"


def _odds_multiplier_text(odds: float) -> str:
    """Render an odds multiplier as ``×3`` or, below 1, as its inverse ``÷1.5``."""

    if odds <= 0.0:
        raise HierarchicalHyperpriorError(
            "Recorded odds shift must be positive.", details={"odds": odds}
        )
    return (
        f"×{fmt_trace_number(odds)}"
        if odds >= 1.0
        else f"÷{fmt_trace_number(1.0 / odds)}"
    )


def _effective_interval(effect: EffectivePolicyEffect) -> str:
    return (
        f"[{_summary_value(effect, 'effective_summary', 'min')}, "
        f"{_summary_value(effect, 'effective_summary', 'max')}]"
    )


def _summary_value(effect: EffectivePolicyEffect, field: str, key: str) -> str:
    summary = getattr(effect, field)
    value = summary.get(key) if isinstance(summary, Mapping) else None
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise HierarchicalHyperpriorError(
            f"Recorded effect has no numeric {field}[{key!r}].",
            details={"effect": _effect_details(effect)},
        )
    return fmt_trace_number(value)


def _require_number(value: float | None, effect: EffectivePolicyEffect) -> float:
    if value is None:
        raise HierarchicalHyperpriorError(
            "Recorded effect lacks a value its kind requires.",
            details={"effect": _effect_details(effect)},
        )
    return float(value)


def _require_option_label(effect: EffectivePolicyEffect) -> str:
    if not effect.option_label:
        raise HierarchicalHyperpriorError(
            "Recorded categorical effect names no option.",
            details={"effect": _effect_details(effect)},
        )
    return effect.option_label


def _require_strength(effect: EffectivePolicyEffect) -> SemanticStrength:
    strength = effect.requested_strength
    if strength not in _STRENGTHS:
        raise HierarchicalHyperpriorError(
            "Recorded effect has no requested strength.",
            details={"effect": _effect_details(effect)},
        )
    return cast(SemanticStrength, strength)


def _require_requested_odds(effect: EffectivePolicyEffect) -> float:
    if effect.effect_kind != "categorical_odds_shift":
        raise HierarchicalHyperpriorError(
            "Recorded odds request is not a categorical odds shift.",
            details={"effect": _effect_details(effect)},
        )
    requested = _require_number(effect.minimum_effect_target, effect)
    if requested <= 0.0:
        raise HierarchicalHyperpriorError(
            "Recorded requested odds multiplier must be positive.",
            details={"effect": _effect_details(effect)},
        )
    return requested


def _require_requested_prior(
    effect: EffectivePolicyEffect, requested_priors: Mapping[tuple[str, str], str]
) -> str:
    requested = requested_priors.get((effect.chunk_id, effect.target))
    if requested is None:
        raise HierarchicalHyperpriorError(
            "Recorded prior effect has no accepted action requesting it.",
            details={"effect": _effect_details(effect)},
        )
    return requested


def _require_generation_counts(
    evaluation_counts: Mapping[int, GenerationEvaluationCounts], *, generation: int
) -> GenerationEvaluationCounts:
    counts = evaluation_counts.get(generation)
    if counts is None:
        raise HierarchicalHyperpriorError(
            "A generation with an odds request has no evaluation counts.",
            details={
                "generation": generation,
                "counted_generations": sorted(evaluation_counts),
            },
        )
    return counts


def _unknown_effect_kind(effect: EffectivePolicyEffect) -> HierarchicalHyperpriorError:
    return HierarchicalHyperpriorError(
        "Recorded effect has an unknown kind.",
        details={"effect": _effect_details(effect)},
    )


def _effect_details(effect: EffectivePolicyEffect) -> dict[str, object]:
    return {
        "target": effect.target,
        "effect_kind": effect.effect_kind,
        "option_label": effect.option_label,
    }


def _count_noun(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _lookback_generations(generation: int) -> list[int]:
    return list(range(max(0, generation - EFFECT_HISTORY_LOOKBACK_GENS), generation))


def _final_dir(gen_dir: Path, generation: int) -> Path:
    return gen_dir.parent / f"gen_{generation:04d}" / "final"


def _load_recorded_effects(
    gen_dir: Path, generation: int
) -> tuple[EffectivePolicyEffect, ...] | None:
    """Return the effects applied to ``generation``, or None when none were recorded."""

    path = _final_dir(gen_dir, generation) / _EFFECTS_FILENAME
    if not path.exists():
        return None
    payload = _read_json_object(path)
    try:
        validate_payload_against_schema(
            payload=payload, schema=load_schema(_EFFECTS_SCHEMA_FILENAME)
        )
    except HyperpriorsSchemaValidationError as exc:
        raise HierarchicalHyperpriorError(
            "Recorded effective-policy effects do not match their schema.",
            details={"path": str(path), **exc.details},
        ) from exc
    # The schema fixes every effect's keys to the EffectivePolicyEffect fields.
    effects = cast(list[dict[str, object]], payload["effects"])
    return tuple(EffectivePolicyEffect(**effect) for effect in effects)


def _load_requested_prior_text(
    gen_dir: Path, generation: int
) -> dict[tuple[str, str], str]:
    """Render the accepted numeric and boolean prior requests by (chunk, target)."""

    path = _final_dir(gen_dir, generation) / _ENVELOPE_FILENAME
    if not path.exists():
        raise HierarchicalHyperpriorError(
            "Recorded prior effects have no accepted action envelope.",
            details={"path": str(path)},
        )
    try:
        envelope = load_action_envelope_payload(_read_json_object(path))
    except (HyperpriorsSchemaValidationError, HyperpriorsActionPayloadError) as exc:
        raise HierarchicalHyperpriorError(
            "Recorded action envelope is malformed.",
            details={"path": str(path), "error": str(exc)},
        ) from exc
    requested: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for action in envelope.actions:
        if isinstance(action, SetNumericPrior):
            requested[(action.chunk_id, action.target)].append(
                f"mean {fmt_trace_number(action.mean)}, "
                f"dev {fmt_trace_number(action.dev)}"
            )
        elif isinstance(action, SetBooleanPrior):
            requested[(action.chunk_id, action.target)].append(
                f"p_true {fmt_trace_number(action.p_true)}"
            )
    return {key: "; ".join(values) for key, values in requested.items()}


def _read_json_object(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HierarchicalHyperpriorError(
            "Recorded hyperprior artifact is unreadable.",
            details={"path": str(path), "error": str(exc)},
        ) from exc
    if not isinstance(payload, dict):
        raise HierarchicalHyperpriorError(
            "Recorded hyperprior artifact must be a JSON object.",
            details={"path": str(path)},
        )
    return payload
