"""Run-level stop-condition parsing and termination-reason resolution."""

from __future__ import annotations

from typing import Literal

SearchTerminationReason = Literal[
    "max_generations_reached",
    "max_evaluations_reached",
    "search_timeout_reached",
    "stopped",
    "error",
]

_TERMINATION_REASONS: set[str] = {
    "max_generations_reached",
    "max_evaluations_reached",
    "search_timeout_reached",
    "stopped",
    "error",
}


def resolve_search_timeout_s(search_timeout_s: float | None) -> float | None:
    """Resolve and validate run-level wall-clock timeout."""

    if search_timeout_s is None:
        return None
    resolved = float(search_timeout_s)
    if resolved <= 0.0:
        raise ValueError("search_timeout_s must be > 0.")
    return resolved


def resolve_max_evaluations(max_evaluations: int | None) -> int | None:
    """Resolve and validate total evaluation budget."""

    if max_evaluations is None:
        return None
    resolved = int(max_evaluations)
    if resolved <= 0:
        raise ValueError("max_evaluations must be >= 1.")
    return resolved


def resolve_termination_reason(
    *,
    explicit_reason: str | None,
    stop_requested: bool,
    max_generations: int,
    current_generation: int | None,
    total_evaluated: int,
    max_evaluations: int | None,
    elapsed_s: float | None,
    search_timeout_s: float | None,
) -> SearchTerminationReason:
    """Resolve canonical termination reason.

    Precedence for concurrent stop conditions:
    - max_evaluations_reached
    - search_timeout_reached
    - max_generations_reached
    """

    if is_termination_reason(explicit_reason):
        return explicit_reason

    if stop_requested:
        return "stopped"

    if max_evaluations is not None and int(total_evaluated) >= int(max_evaluations):
        return "max_evaluations_reached"

    if (
        search_timeout_s is not None
        and elapsed_s is not None
        and float(elapsed_s) >= float(search_timeout_s)
    ):
        return "search_timeout_reached"

    completed_generations = (
        0 if current_generation is None else int(current_generation) + 1
    )
    if completed_generations >= int(max_generations):
        return "max_generations_reached"

    # Default: if the run ended without an explicit reason and no other stop condition fired,
    # classify it as a max-generations termination.
    return "max_generations_reached"


def is_termination_reason(value: object) -> bool:
    """Return True if value is a canonical search termination reason."""

    return isinstance(value, str) and value in _TERMINATION_REASONS
