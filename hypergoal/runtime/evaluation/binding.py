"""Metric argument binding.

This module binds metric parameters to available values by *semantic type*.
"""

from __future__ import annotations

from typing import Mapping

from hypergoal.metrics.spec import MetricSpec
from hypergoal.types import Target


def bind_metric_arguments(
    *, spec: MetricSpec, values: Mapping[type, object]
) -> dict[str, object]:
    """Bind metric parameters to concrete values.

    Args:
        spec: Metric specification to bind.
        values: Typed value store keyed by semantic type (data roots + pipeline outputs).

    Returns:
        Keyword arguments to call the resolved metric function.

    Raises:
        TypeError: If binding fails due to missing or ambiguous inputs.
    """

    signature = spec.signature
    available_types = list(values.keys())

    target_params = [
        (name, needed)
        for name, needed in signature.items()
        if issubclass(needed, Target)
    ]

    if len(target_params) > 1:
        names = ", ".join(name for name, _ in target_params)
        raise TypeError(
            f"Metric '{spec.name}' has multiple Target[...] params ({names}); "
            "binding supports at most one."
        )

    kwargs: dict[str, object] = {}
    unified_internal: type | None = None

    if target_params:
        target_name, target_needed = target_params[0]
        target_candidates = [
            having for having in available_types if issubclass(having, target_needed)
        ]
        if not target_candidates:
            raise TypeError(
                f"Metric '{spec.name}' cannot bind '{target_name}: {target_needed.__name__}'."
            )

        chosen_target = _pick_most_specific(
            needed=target_needed, candidates=target_candidates
        )
        kwargs[target_name] = values[chosen_target]

        internal_getter = getattr(chosen_target, "_get_internal_type", None)
        if internal_getter is None:
            raise TypeError(
                f"Metric '{spec.name}' selected {chosen_target!r}, but it does not expose "
                "_get_internal_type()."
            )
        unified_internal = internal_getter()

    for name, needed in signature.items():
        if name in kwargs:
            continue
        candidates = [
            having for having in available_types if issubclass(having, needed)
        ]
        if unified_internal is not None:
            candidates = [
                having for having in candidates if issubclass(having, unified_internal)
            ]

        if not candidates:
            internal_msg = (
                f" (unified to {unified_internal.__name__})"
                if unified_internal is not None
                else ""
            )
            raise TypeError(
                f"Metric '{spec.name}' cannot bind '{name}: {needed.__name__}'{internal_msg}."
            )

        chosen = _pick_most_specific(needed=needed, candidates=candidates)
        kwargs[name] = values[chosen]

    return kwargs


def _pick_most_specific(*, needed: type, candidates: list[type]) -> type:
    """Pick the most specific candidate for a needed semantic type."""

    if len(candidates) == 1:
        return candidates[0]

    most_specific = [
        c
        for c in candidates
        if all(issubclass(c, other) for other in candidates if other is not c)
    ]
    if len(most_specific) == 1:
        return most_specific[0]

    cand_str = ", ".join(getattr(c, "__name__", repr(c)) for c in candidates)
    raise TypeError(
        f"Ambiguous binding for {needed!r}. Candidate semantic types: {cand_str}."
    )
