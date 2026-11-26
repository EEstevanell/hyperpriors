"""Runtime helper for validating and building Hyperpriors effective models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionEnvelope,
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationResult,
    validate_action_envelope_against_surface,
)
from hypergoal.optimization.hyperpriors.effective.types import (
    EffectiveBuildResult,
    HyperpriorBuildRequestProvider,
)

if TYPE_CHECKING:
    from hypergoal.optimization.hyperpriors.strategies import HyperpriorGenerator
    from hypergoal.optimization.search.state import SearchState


@dataclass(frozen=True, slots=True)
class AppliedGenerationProposal:
    """Runtime validation/build result for one generation proposal."""

    validated_envelope: ActionEnvelope
    validation: ActionValidationResult
    build_result: EffectiveBuildResult


def partition_accepted_actions_for_withhold(
    *,
    accepted_actions: tuple[Action, ...],
    surface: ActionSurfaceIndex,
    withhold: str | None,
) -> tuple[tuple[Action, ...], tuple[Action, ...]]:
    """Split accepted actions into (applied, withheld) for one ablation family.

    ``withhold`` is ``hyperpriors.ablation.withhold``: ``None`` (no ablation),
    ``"algorithm-verdicts"`` (withhold algorithm-global categorical actions), or
    ``"parameter-actions"`` (withhold parameter-family actions). Validation
    semantics are untouched: callers must keep reporting the full accepted set.
    """

    if withhold is None:
        return accepted_actions, ()

    target_by_key = surface.target_lookup()
    applied: list[Action] = []
    withheld: list[Action] = []
    for action in accepted_actions:
        target = target_by_key.get((action.chunk_id, action.target))
        if target is None:
            raise RuntimeError(
                "Withhold filter received an accepted action referencing an "
                f"unknown target: chunk_id={action.chunk_id!r}, "
                f"target={action.target!r}."
            )
        if isinstance(target, (NumericTarget, BooleanTarget)):
            is_verdict = False
        elif isinstance(target, CategoricalTarget):
            if target.target_family == "algorithm_edge":
                raise RuntimeError(
                    "Withhold filter cannot classify structural routing "
                    "(algorithm_edge) targets: chunk_id="
                    f"{action.chunk_id!r}, target={action.target!r}."
                )
            is_verdict = target.target_family == "algorithm_global"
        else:
            raise AssertionError(f"Unhandled target type: {type(target)}")
        withhold_this = (
            is_verdict if withhold == "algorithm-verdicts" else not is_verdict
        )
        if withhold_this:
            withheld.append(action)
        else:
            applied.append(action)
    return tuple(applied), tuple(withheld)


def apply_generation_proposal(
    *,
    state: SearchState,
    generator: HyperpriorGenerator,
    envelope: ActionEnvelope,
    generation: int,
) -> AppliedGenerationProposal:
    """Validate one generation proposal and build its effective model."""

    builder = state.hyperpriors_effective_builder
    if builder is None:
        raise RuntimeError(
            "Invalid Hyperpriors state: hyperpriors.enabled=true but "
            "SearchState.hyperpriors_effective_builder is None."
        )
    if not isinstance(generator, HyperpriorBuildRequestProvider):
        raise RuntimeError(
            "Hyperpriors generator must provide a per-generation build request before "
            f"runtime can construct GenerationState.effective_model. "
            f"run_id={state.run_id!r}, generation={generation}, "
            f"generator={type(generator).__name__}."
        )

    request = generator.consume_build_request(generation=generation)
    try:
        validation = validate_action_envelope_against_surface(
            envelope=envelope,
            surface=request.surface,
            policy=request.validation_policy,
            base_model=state.base_model,
        )
    except HyperpriorsActionPayloadError as exc:
        if request.on_validation_failure is not None:
            request.on_validation_failure(envelope=envelope, error=exc)
        raise
    validated_envelope = ActionEnvelope(
        schema_version=envelope.schema_version,
        run_id=envelope.run_id,
        generation=envelope.generation,
        actions=validation.accepted_actions,
        constraints=validation.accepted_constraints,
        notes=envelope.notes,
    )
    applied_actions, withheld_actions = partition_accepted_actions_for_withhold(
        accepted_actions=validation.accepted_actions,
        surface=request.surface,
        withhold=state.hyperpriors_config.ablation_withhold,
    )
    build_result = builder.build(
        base_model=state.base_model,
        surface=request.surface,
        accepted_actions=applied_actions,
        withheld_actions=withheld_actions,
        withheld_family=(
            state.hyperpriors_config.ablation_withhold if withheld_actions else None
        ),
    )
    if request.finalize is not None:
        request.finalize(
            validated_envelope=validated_envelope,
            validation=validation,
            build_result=build_result,
        )
    return AppliedGenerationProposal(
        validated_envelope=validated_envelope,
        validation=validation,
        build_result=build_result,
    )
