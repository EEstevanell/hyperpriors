"""Effective-model builders for Hyperpriors."""

from __future__ import annotations

import dataclasses

from hypergoal.optimization.hyperpriors.actions.apply import (
    apply_actions_to_effective_model,
)
from hypergoal.optimization.hyperpriors.actions.types import Action, ActionSurfaceIndex
from hypergoal.optimization.hyperpriors.effective.types import EffectiveBuildResult
from hypergoal.optimization.sampling.model import ProbabilityModel


class EffectivePolicyBuilder:
    """Build the runtime effective policy from accepted semantic actions."""

    def build(
        self,
        *,
        base_model: ProbabilityModel,
        surface: ActionSurfaceIndex,
        accepted_actions: tuple[Action, ...],
        withheld_actions: tuple[Action, ...] = (),
        withheld_family: str | None = None,
    ) -> EffectiveBuildResult:
        applied = apply_actions_to_effective_model(
            base_model=base_model,
            surface=surface,
            accepted_actions=accepted_actions,
        )
        if withheld_actions or withheld_family is not None:
            applied = dataclasses.replace(
                applied,
                withheld_family=withheld_family,
                withheld_actions=withheld_actions,
            )
        return EffectiveBuildResult(
            effective_model=applied.effective_model,
            touched_targets=applied.touched_targets,
            diagnostics=applied,
        )
