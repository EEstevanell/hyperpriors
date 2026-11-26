"""Shared helpers for hierarchical surface builders and renderers."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    ActionTarget,
    CategoricalTarget,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)

_GLOBAL_ALGORITHM_TARGET = "__ALGORITHM_GLOBAL__"


def _normalize(weights: tuple[float, ...]) -> tuple[float, ...]:
    total = sum(weights) or 1.0
    return tuple(weight / total for weight in weights)


def _require_global_algorithm_target(surface: ActionSurfaceIndex) -> CategoricalTarget:
    for target in surface.targets:
        if (
            isinstance(target, CategoricalTarget)
            and target.target == _GLOBAL_ALGORITHM_TARGET
        ):
            return target
    raise HierarchicalStageValidationError(
        "Hierarchical action surface is missing __ALGORITHM_GLOBAL__.",
    )


def _target_owner_algorithm(target: ActionTarget) -> str | None:
    if target.target == _GLOBAL_ALGORITHM_TARGET:
        return None
    if "_" not in target.target:
        return None
    return target.target.split("_", 1)[0]
