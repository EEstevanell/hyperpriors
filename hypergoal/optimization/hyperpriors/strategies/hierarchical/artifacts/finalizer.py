"""Final runtime hand-off and artifact finalization for hierarchical Hyperpriors."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
)
from hypergoal.optimization.hyperpriors.actions import (
    ActionEnvelope,
    ActionValidationPolicy,
    build_constraints_summary_payload,
    build_effective_policy_effects_payload,
    build_effective_policy_summary_payload,
    build_validation_report_payload,
    load_action_envelope_payload,
    write_validated_artifact_json,
)
from hypergoal.optimization.hyperpriors.actions.artifacts import (
    ConstraintSamplingCounters,
)
from hypergoal.optimization.hyperpriors.artifacts.io import write_artifact_json
from hypergoal.optimization.hyperpriors.effective import (
    EffectiveBuildResult,
    HyperpriorBuildRequest,
)
from hypergoal.optimization.search.state import SearchState

from hypergoal.optimization.hyperpriors.strategies.hierarchical.artifacts.audit import (
    stage_dir_for,
    write_failure_artifact,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    action_surface_to_payload,
)


def register_final_outputs(
    *,
    pending_build_requests: dict[int, HyperpriorBuildRequest],
    state: SearchState,
    generation: int,
    gen_dir,
    now: str,
    final_surface,
    envelope_payload: dict[str, object],
) -> ActionEnvelope:
    """Register the runtime build request and finalization callback for one generation."""

    envelope = load_action_envelope_payload(envelope_payload)
    policy = ActionValidationPolicy(
        partial_acceptance=False,
        repair_attempts=0,
        allow_constraints=False,
    )
    pending_build_requests[int(generation)] = HyperpriorBuildRequest(
        surface=final_surface,
        validation_policy=policy,
        finalize=lambda *, validated_envelope, validation, build_result: finalize_hierarchical_outputs(
            state=state,
            generation=generation,
            gen_dir=gen_dir,
            now=now,
            final_surface=final_surface,
            envelope=envelope,
            envelope_payload=envelope_payload,
            policy=policy,
            validation=validation,
            build_result=build_result,
        ),
        on_validation_failure=lambda *, envelope, error: record_hierarchical_validation_failure(
            generation=generation,
            gen_dir=gen_dir,
            now=now,
            envelope=envelope,
            envelope_payload=envelope_payload,
            error=error,
        ),
    )
    return envelope


def finalize_hierarchical_outputs(
    *,
    state: SearchState,
    generation: int,
    gen_dir,
    now: str,
    final_surface,
    envelope: ActionEnvelope,
    envelope_payload: dict[str, object],
    policy: ActionValidationPolicy,
    validation,
    build_result: EffectiveBuildResult,
) -> None:
    """Write validated final audit artifacts after runtime builds the effective model."""

    applied = build_result.diagnostics
    final_dir = stage_dir_for(gen_dir, stage_name="final")
    if final_dir is None:
        return
    write_validated_artifact_json(
        final_dir / "action_surface_index.json",
        payload=action_surface_to_payload(final_surface),
        schema_filename="action_surface_index.schema.json",
    )
    write_artifact_json(final_dir / "action_envelope.json", envelope_payload)
    validation_report = build_validation_report_payload(
        envelope=envelope,
        policy=policy,
        result=validation,
        created_at_utc=now,
    )
    write_validated_artifact_json(
        final_dir / "validation_report.json",
        payload=validation_report,
        schema_filename="validation_report.schema.json",
    )
    effective_policy_summary = build_effective_policy_summary_payload(
        surface=final_surface,
        applied=applied,
        created_at_utc=now,
    )
    write_validated_artifact_json(
        final_dir / "effective_policy_summary.json",
        payload=effective_policy_summary,
        schema_filename="effective_policy_summary.schema.json",
    )
    effective_policy_effects = build_effective_policy_effects_payload(
        surface=final_surface,
        applied=applied,
        created_at_utc=now,
    )
    write_validated_artifact_json(
        final_dir / "effective_policy_effects.json",
        payload=effective_policy_effects,
        schema_filename="effective_policy_effects.schema.json",
    )
    constraints_summary = build_constraints_summary_payload(
        run_id=state.run_id,
        generation=generation,
        created_at_utc=now,
        enabled=False,
        apply_to="effective",
        sampling=ConstraintSamplingCounters(
            population_size=0,
            total_resamples=0,
            exhausted_retries=0,
        ),
        per_constraint=(),
        events=(),
    )
    write_validated_artifact_json(
        final_dir / "constraints_summary.json",
        payload=constraints_summary,
        schema_filename="constraints_summary.schema.json",
    )


def record_hierarchical_validation_failure(
    *,
    generation: int,
    gen_dir,
    now: str,
    envelope: ActionEnvelope,
    envelope_payload: dict[str, object],
    error: HyperpriorsActionPayloadError,
) -> None:
    """Persist final-stage strict-validation failures before the exception escapes."""

    final_dir = stage_dir_for(gen_dir, stage_name="final")
    if final_dir is None:
        return
    write_failure_artifact(
        stage_dir=final_dir,
        payload={
            "stage": "final",
            "generation": int(generation),
            "created_at_utc": now,
            "error": str(error),
            "error_type": type(error).__name__,
            "run_id": envelope.run_id,
            "envelope": envelope_payload,
            "details": dict(error.details),
            "first_rejected_action": error.details.get("first_rejected_action"),
            "first_rejected_constraint": error.details.get("first_rejected_constraint"),
        },
    )
