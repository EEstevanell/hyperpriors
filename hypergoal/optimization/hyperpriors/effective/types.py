"""Shared effective-model builder contracts for Hyperpriors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hypergoal.optimization.hyperpriors.actions.apply import AppliedEffectivePolicy
from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionEnvelope,
    ActionSurfaceIndex,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    ActionValidationResult,
)
from hypergoal.optimization.sampling.model import ProbabilityModel


@dataclass(frozen=True, slots=True)
class EffectiveBuildResult:
    """Effective model and parity metadata produced by one builder."""

    effective_model: ProbabilityModel
    touched_targets: int
    diagnostics: AppliedEffectivePolicy


class HyperpriorBuildFinalizer(Protocol):
    """Optional callback invoked after runtime validation and effective build."""

    def __call__(
        self,
        *,
        validated_envelope: ActionEnvelope,
        validation: ActionValidationResult,
        build_result: EffectiveBuildResult,
    ) -> None: ...


class HyperpriorValidationFailureHandler(Protocol):
    """Optional callback invoked when runtime validation rejects a proposal."""

    def __call__(
        self,
        *,
        envelope: ActionEnvelope,
        error: HyperpriorsActionPayloadError,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class HyperpriorBuildRequest:
    """Runtime-owned build inputs produced by one strategy proposal."""

    surface: ActionSurfaceIndex
    validation_policy: ActionValidationPolicy
    finalize: HyperpriorBuildFinalizer | None = None
    on_validation_failure: HyperpriorValidationFailureHandler | None = None


@runtime_checkable
class HyperpriorBuildRequestProvider(Protocol):
    """Strategy-side provider for one generation's runtime build inputs."""

    def consume_build_request(self, *, generation: int) -> HyperpriorBuildRequest: ...


class HyperpriorEffectiveBuilder(Protocol):
    """Construct the generation effective model from accepted actions."""

    def build(
        self,
        *,
        base_model: ProbabilityModel,
        surface: ActionSurfaceIndex,
        accepted_actions: tuple[Action, ...],
        withheld_actions: tuple[Action, ...] = (),
        withheld_family: str | None = None,
    ) -> EffectiveBuildResult: ...
