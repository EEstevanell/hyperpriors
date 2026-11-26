"""Tier 1 Single-Chunk Hyperprior generator.

Orchestrates: action-surface index building, proposer invocation, DSL validation,
overlay application, and audit artifact writing. Does not re-implement DSL semantics.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hypergoal.optimization.hyperpriors.actions import (
    ActionEnvelope,
    ActionSurfaceIndex,
    ActionValidationPolicy,
    ActionValidationResult,
    build_constraints_summary_payload,
    build_effective_policy_effects_payload,
    build_effective_policy_summary_payload,
    build_validation_report_payload,
    load_action_envelope_payload,
    load_action_surface_index_payload,
    write_validated_artifact_json,
)
from hypergoal.optimization.hyperpriors.actions.validate import RejectedAction
from hypergoal.optimization.hyperpriors.actions.artifacts import (
    ConstraintSamplingCounters,
)
from hypergoal.optimization.hyperpriors.artifacts.io import (
    ErrorStage,
    build_error_report_artifact,
    build_llm_request_artifact,
    build_llm_parse_error_payload,
    build_llm_response_meta_payload,
    cap_text_for_artifact,
    write_artifact_json,
)
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.hyperpriors.config import HyperpriorsRuntimeConfigError
from hypergoal.optimization.hyperpriors.effective import (
    EffectiveBuildResult,
    HyperpriorBuildRequest,
)
from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.action_surface_utils import (
    TargetOptionLabelLookup,
    build_target_option_label_lookup,
    normalize_option_label,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsContextBudgetExceededError,
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.llm.types import LLMRequest
from hypergoal.optimization.hyperpriors.strategies.single_chunk.surface import (
    Tier1Budgets,
    build_tier1_action_surface_index_payload,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.compiler import (
    compile_tier1_action_candidates_from_resolved_claims,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.artifacts import (
    build_single_chunk_generation_telemetry,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends import (
    HeuristicProposer,
    LLMProposer,
    NoopProposer,
    RulesProposer,
    build_rules_summary_artifact_payload,
    load_rules_table_from_path,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.context import (
    AlgorithmCatalogLookup,
    build_generation_memory_payload,
    build_algorithm_catalog_lookup,
    canonicalize_target_for_claim_action_key,
    is_algorithm_target_name,
    is_ambiguous_algorithm_target_name,
    resolve_algorithm_target_name,
)
from hypergoal.optimization.search.model_probabilities_artifact import (
    build_model_probabilities_raw_payload,
)
from hypergoal.optimization.search.state import GenerationState, SearchState


class SingleChunkHyperpriorGenerator:
    """Tier 1 single-chunk strategy: propose overlays via deterministic or LLM backends."""

    def __init__(
        self,
        *,
        config: HyperpriorsConfig,
        llm_runtime_config: HyperpriorsLLMRuntimeConfig | None = None,
        llm_executor: StructuredOutputExecutor | None = None,
        evaluation_timeout_s: float | None = None,
        evaluation_memory_limit_bytes: int | None = None,
    ) -> None:
        self._config = config
        self._pending_build_requests: dict[int, HyperpriorBuildRequest] = {}
        if config.backend == "noop":
            self._proposer: (
                NoopProposer | HeuristicProposer | LLMProposer | RulesProposer
            ) = NoopProposer()
        elif config.backend == "heuristic":
            self._proposer = HeuristicProposer(
                evidence_window_gens=config.evidence_window_gens,
                max_algorithm_actions=config.max_algorithm_actions,
                max_parameter_actions=config.max_parameter_actions,
            )
        elif config.backend == "rules":
            if config.rules_table_path is None:
                raise ValueError(
                    "Invalid Hyperpriors wiring: backend='rules' requires "
                    "hyperpriors.rules_table_path — the backend ships no table "
                    "data; the experiment supplies its distilled static table."
                )
            self._proposer = RulesProposer(
                static_table=load_rules_table_from_path(Path(config.rules_table_path))
            )
        elif config.backend == "rules_online":
            self._proposer = RulesProposer(static_table=None)
        elif config.backend == "llm":
            if llm_runtime_config is None or llm_executor is None:
                raise ValueError(
                    "Invalid Hyperpriors wiring: backend='llm' requires an injected "
                    "HyperpriorsLLMRuntimeConfig and StructuredOutputExecutor."
                )
            self._proposer = LLMProposer(
                runtime_config=llm_runtime_config,
                executor=llm_executor,
                hyperprior_memory_size=config.hyperprior_memory_size,
                memory_enabled=config.memory_enabled,
                max_output_tokens=llm_runtime_config.max_output_tokens,
                temperature=llm_runtime_config.temperature,
                evaluation_timeout_s=evaluation_timeout_s,
                evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
            )
        else:
            raise ValueError(
                f"Unknown backend: {config.backend!r}. "
                "Supported: ['noop', 'heuristic', 'llm', 'rules', "
                "'rules_online']."
            )

    def propose(
        self,
        state: SearchState,
        gen_state: GenerationState,
        generation: int,
    ) -> ActionEnvelope:
        _ = gen_state
        config = self._config
        gen_dir: Path | None = None
        if config.audit_enabled:
            gen_dir = state.artifacts_root / "hyperpriors" / f"gen_{generation:04d}"
        return self._propose_inner(state, gen_state, generation, gen_dir)

    def consume_build_request(self, *, generation: int) -> HyperpriorBuildRequest:
        request = self._pending_build_requests.pop(int(generation), None)
        if request is None:
            raise RuntimeError(
                "SingleChunkHyperpriorGenerator has no pending build request for "
                f"generation={generation}."
            )
        return request

    def _propose_inner(
        self,
        state: SearchState,
        gen_state: GenerationState,
        generation: int,
        gen_dir: Path | None,
    ) -> ActionEnvelope:
        config = self._config
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        stage: ErrorStage = "context_build"
        try:
            # 1) Build action-surface index.
            index_payload = build_tier1_action_surface_index_payload(
                graph=state.graph,
                run_id=state.run_id,
                generation=generation,
                strategy=config.strategy,
                budgets=Tier1Budgets(
                    max_actions=config.max_actions,
                ),
                max_targets=config.max_targets,
            )
            surface: ActionSurfaceIndex = load_action_surface_index_payload(
                index_payload
            )

            # 2) Invoke proposer backend.
            stage = "gateway_call"
            repair_attempts = 0
            analysis_payload_for_report: dict[str, object] | None = None
            analysis_meta_payload: dict[str, object] | None = None
            proposed_envelope_payload_for_report: dict[str, object] | None = None
            pre_validation_rejections: tuple[RejectedAction, ...] = ()
            mix_policy_required = False
            mix_policy_initially_satisfied = True
            mix_policy_satisfied = True
            mix_policy_repair_attempted = False
            claim_coverage_policy_required = False
            claim_coverage_policy_initially_satisfied = True
            claim_coverage_policy_satisfied = True
            claim_coverage_policy_repair_attempted = False
            proposed_candidate_payload_for_report: dict[str, object] | None = None
            rules_proposal_summary: dict[str, object] | None = None
            proposer = self._proposer
            if isinstance(proposer, LLMProposer):
                evidence = [
                    item
                    for gen in state.recent_generations(config.evidence_window_gens)
                    for item in gen.evidence
                ]
                task_context = proposer.build_analysis_task_context(state=state)
                analysis_request = proposer.build_analysis_request(
                    surface_index=surface,
                    surface_index_payload=index_payload,
                    base_model=state.base_model,
                    evidence=evidence,
                    evidence_window_gens=config.evidence_window_gens,
                    run_id=state.run_id,
                    generation=generation,
                    task_context=task_context,
                    gen_dir=gen_dir,
                )
                if (
                    config.audit_enabled
                    and config.audit_capture_llm_io
                    and gen_dir is not None
                ):
                    gen_dir.mkdir(parents=True, exist_ok=True)
                    llm_request_payload = build_llm_request_artifact(
                        request=analysis_request,
                        created_at_utc=now,
                        excerpt_chars=config.audit_prompt_excerpt_chars,
                    )
                    write_validated_artifact_json(
                        gen_dir / "llm_request.analysis.json",
                        payload=llm_request_payload,
                        schema_filename="llm_request.schema.json",
                    )
                    if config.audit_capture_llm_prompt_text:
                        sys_txt, _sys_trunc = cap_text_for_artifact(
                            analysis_request.system_prompt
                        )
                        usr_txt, _usr_trunc = cap_text_for_artifact(
                            analysis_request.user_prompt
                        )
                        (gen_dir / "llm_system_prompt.analysis.txt").write_text(
                            sys_txt, encoding="utf-8"
                        )
                        (gen_dir / "llm_user_prompt.analysis.txt").write_text(
                            usr_txt, encoding="utf-8"
                        )

                try:
                    analysis = proposer.execute_analysis(request=analysis_request)
                except HyperpriorsContextBudgetExceededError as exc:
                    _persist_full_prompt_for_context_budget_error(
                        config=config,
                        gen_dir=gen_dir,
                        request=analysis_request,
                        stage="analysis",
                        error=exc,
                        generation=generation,
                    )
                    raise
                except HyperpriorsSchemaValidationError as exc:
                    if (
                        config.audit_enabled
                        and config.audit_capture_llm_io
                        and gen_dir is not None
                    ):
                        gen_dir.mkdir(parents=True, exist_ok=True)
                        raw = exc.raw_content
                        if raw is None:
                            excerpt = exc.details.get("content_excerpt")
                            raw = excerpt if isinstance(excerpt, str) else ""
                        (gen_dir / "llm_response_raw.analysis.txt").write_text(
                            raw, encoding="utf-8"
                        )
                        parse_error_payload = build_llm_parse_error_payload(
                            run_id=state.run_id,
                            generation=generation,
                            created_at_utc=now,
                            error=exc,
                            # Raw LLM responses are persisted uncapped in this path.
                            truncated=False,
                            response_path="llm_response_raw.analysis.txt",
                        )
                        write_validated_artifact_json(
                            gen_dir / "llm_parse_error.analysis.json",
                            payload=parse_error_payload,
                            schema_filename="llm_parse_error.schema.json",
                        )
                    raise

                if (
                    config.audit_enabled
                    and config.audit_capture_llm_io
                    and gen_dir is not None
                ):
                    analysis_raw = analysis.response.raw_content
                    if analysis_raw is None:
                        analysis_raw = json.dumps(analysis.payload)
                    (gen_dir / "llm_response_raw.analysis.txt").write_text(
                        analysis_raw, encoding="utf-8"
                    )
                    analysis_meta_payload = build_llm_response_meta_payload(
                        request=analysis.request,
                        response=analysis.response,
                        repair_attempts=analysis.repair_attempts,
                        created_at_utc=now,
                        request_count=analysis.repair_attempts + 1,
                        retry_count=analysis.repair_attempts,
                        parse_success=True,
                        validation_success=True,
                        provider_error_count=None,
                        latency_ms=None,
                    )
                    write_validated_artifact_json(
                        gen_dir / "llm_response_meta.analysis.json",
                        payload=analysis_meta_payload,
                        schema_filename="llm_response_meta.schema.json",
                    )

                proposer.annotate_analysis_payload_with_resolved_claims(
                    surface_index=surface,
                    surface_index_payload=index_payload,
                    analysis_payload=analysis.payload,
                    evidence=evidence,
                    evidence_window_gens=config.evidence_window_gens,
                )

                compiled_candidates = (
                    compile_tier1_action_candidates_from_resolved_claims(
                        run_id=state.run_id,
                        generation=generation,
                        surface_payload=index_payload,
                        resolved_exploit_claims=(
                            analysis.payload.get("resolved_exploit_claims", [])
                            if isinstance(
                                analysis.payload.get("resolved_exploit_claims"), list
                            )
                            else []
                        ),
                        resolved_explore_claims=(
                            analysis.payload.get("resolved_explore_claims", [])
                            if isinstance(
                                analysis.payload.get("resolved_explore_claims"), list
                            )
                            else []
                        ),
                    )
                )

                if config.audit_enabled and gen_dir is not None:
                    gen_dir.mkdir(parents=True, exist_ok=True)
                    write_validated_artifact_json(
                        gen_dir / "compiled_action_candidates.json",
                        payload=compiled_candidates,
                        schema_filename="action_candidates.tier1.schema.json",
                    )

                (
                    envelope_payload,
                    pre_validation_rejections,
                ) = _resolve_label_actions_to_canonical_envelope(
                    run_id=state.run_id,
                    generation=generation,
                    candidate_payload=compiled_candidates,
                    surface_payload=index_payload,
                    claim_ref_support_map=_extract_claim_ref_support_map(
                        analysis_payload=analysis.payload
                    ),
                )
                proposed_candidate_payload_for_report = dict(compiled_candidates)
                mix_policy_assessment = _assess_explore_mix_policy(
                    analysis_payload=analysis.payload,
                    envelope_payload=envelope_payload,
                    surface_payload=index_payload,
                )
                claim_coverage_assessment = _assess_claim_coverage_policy(
                    analysis_payload=analysis.payload,
                    candidate_payload=compiled_candidates,
                    surface_payload=index_payload,
                )
                mix_policy_required = mix_policy_assessment.required
                mix_policy_initially_satisfied = mix_policy_assessment.satisfied
                mix_policy_satisfied = mix_policy_assessment.satisfied
                claim_coverage_policy_required = claim_coverage_assessment.required
                claim_coverage_policy_initially_satisfied = (
                    claim_coverage_assessment.satisfied
                )
                claim_coverage_policy_satisfied = claim_coverage_assessment.satisfied
                repair_attempts = analysis.repair_attempts
                stage = "schema_validate"
                analysis_payload_for_report = dict(analysis.payload)
                proposed_envelope_payload_for_report = dict(envelope_payload)
            elif isinstance(proposer, HeuristicProposer):
                evidence = state.positive(config.evidence_window_gens)
                envelope_payload = proposer.propose(
                    surface_index=surface,
                    evidence=evidence,
                    run_id=state.run_id,
                    generation=generation,
                )
            elif isinstance(proposer, RulesProposer):
                # Full evidence history from every completed prior generation,
                # successes and failures alike; never the positive-only view
                # and never the LLM recent-generation window. The generation
                # being proposed has no completed evidence yet, so it cannot
                # appear in state.generations.
                rules_evidence = [
                    item for gen in state.generations for item in gen.evidence
                ]
                proposal = proposer.propose(
                    surface_index=surface,
                    evidence=rules_evidence,
                    run_id=state.run_id,
                    generation=generation,
                )
                envelope_payload = proposal.envelope_payload
                rules_proposal_summary = proposal.summary_payload
            else:
                envelope_payload = proposer.propose(
                    surface_index=surface,
                    run_id=state.run_id,
                    generation=generation,
                )

            stage = "schema_validate"
            envelope: ActionEnvelope = load_action_envelope_payload(envelope_payload)

            # 3) Validate with partial acceptance via shared DSL core.
            stage = "action_validate"
            policy = ActionValidationPolicy(
                partial_acceptance=True,
                repair_attempts=repair_attempts,
            )
            self._pending_build_requests[int(generation)] = HyperpriorBuildRequest(
                surface=surface,
                validation_policy=policy,
                finalize=lambda *, validated_envelope, validation, build_result: self._finalize_build(
                    state=state,
                    generation=generation,
                    now=now,
                    config=config,
                    gen_dir=gen_dir,
                    surface=surface,
                    index_payload=index_payload,
                    envelope=envelope,
                    envelope_payload=envelope_payload,
                    policy=policy,
                    analysis_payload_for_report=analysis_payload_for_report,
                    analysis_meta_payload=analysis_meta_payload,
                    proposed_envelope_payload_for_report=proposed_envelope_payload_for_report,
                    proposed_candidate_payload_for_report=proposed_candidate_payload_for_report,
                    mix_policy_required=mix_policy_required,
                    mix_policy_initially_satisfied=mix_policy_initially_satisfied,
                    mix_policy_satisfied=mix_policy_satisfied,
                    mix_policy_repair_attempted=mix_policy_repair_attempted,
                    claim_coverage_policy_required=claim_coverage_policy_required,
                    claim_coverage_policy_initially_satisfied=claim_coverage_policy_initially_satisfied,
                    claim_coverage_policy_satisfied=claim_coverage_policy_satisfied,
                    claim_coverage_policy_repair_attempted=claim_coverage_policy_repair_attempted,
                    rules_proposal_summary=rules_proposal_summary,
                    validation=validation,
                    build_result=build_result,
                ),
            )
            return envelope
        except Exception as exc:
            if config.audit_enabled and gen_dir is not None:
                self._emit_error_report(
                    gen_dir=gen_dir,
                    state=state,
                    generation=generation,
                    stage=stage,
                    error=exc,
                )
            raise

    def _emit_error_report(
        self,
        *,
        gen_dir: Path,
        state: SearchState,
        generation: int,
        stage: ErrorStage,
        error: Exception,
    ) -> None:
        try:
            report = build_error_report_artifact(
                run_id=state.run_id,
                generation=generation,
                backend=self._config.backend,
                stage=stage,
                error=error,
            )
            write_artifact_json(gen_dir / "error_report.json", report)
        except Exception:
            pass

    def _finalize_build(
        self,
        *,
        state: SearchState,
        generation: int,
        now: str,
        config: HyperpriorsConfig,
        gen_dir: Path | None,
        surface: ActionSurfaceIndex,
        index_payload: dict[str, object],
        envelope: ActionEnvelope,
        envelope_payload: dict[str, object],
        policy: ActionValidationPolicy,
        analysis_payload_for_report: dict[str, object] | None,
        analysis_meta_payload: dict[str, object] | None,
        proposed_envelope_payload_for_report: dict[str, object] | None,
        proposed_candidate_payload_for_report: dict[str, object] | None,
        mix_policy_required: bool,
        mix_policy_initially_satisfied: bool,
        mix_policy_satisfied: bool,
        mix_policy_repair_attempted: bool,
        claim_coverage_policy_required: bool,
        claim_coverage_policy_initially_satisfied: bool,
        claim_coverage_policy_satisfied: bool,
        claim_coverage_policy_repair_attempted: bool,
        rules_proposal_summary: dict[str, object] | None,
        validation: ActionValidationResult,
        build_result: EffectiveBuildResult,
    ) -> None:
        applied = build_result.diagnostics

        compile_report_payload: dict[str, object] | None = None
        if (
            analysis_payload_for_report is not None
            and proposed_envelope_payload_for_report is not None
            and proposed_candidate_payload_for_report is not None
        ):
            compile_report_payload = _build_action_compile_report_payload(
                run_id=state.run_id,
                generation=generation,
                created_at_utc=now,
                surface_payload=index_payload,
                analysis_payload=analysis_payload_for_report,
                proposed_envelope_payload=proposed_envelope_payload_for_report,
                proposed_candidate_payload=proposed_candidate_payload_for_report,
                validation=validation,
                mix_policy_required=mix_policy_required,
                mix_policy_initially_satisfied=mix_policy_initially_satisfied,
                mix_policy_satisfied=mix_policy_satisfied,
                mix_policy_repair_attempted=mix_policy_repair_attempted,
                claim_coverage_policy_required=claim_coverage_policy_required,
                claim_coverage_policy_initially_satisfied=(
                    claim_coverage_policy_initially_satisfied
                ),
                claim_coverage_policy_satisfied=claim_coverage_policy_satisfied,
                claim_coverage_policy_repair_attempted=(
                    claim_coverage_policy_repair_attempted
                ),
            )
            _assert_single_chunk_no_algorithm_edge_actions(
                report_payload=compile_report_payload
            )
            state.record_generation_telemetry_extension(
                generation=generation,
                name="hyperpriors",
                payload=build_single_chunk_generation_telemetry(
                    backend=config.backend,
                    surface_payload=index_payload,
                    analysis_payload=analysis_payload_for_report,
                    compile_report=compile_report_payload,
                    proposed_envelope_payload=proposed_envelope_payload_for_report,
                    llm_response_meta=analysis_meta_payload,
                ),
            )

        if not config.audit_enabled or gen_dir is None:
            return

        write_artifact_json(gen_dir / "action_surface_index.json", index_payload)
        write_artifact_json(gen_dir / "action_envelope.json", envelope_payload)
        if rules_proposal_summary is not None:
            rules_summary = build_rules_summary_artifact_payload(
                proposal_summary=rules_proposal_summary,
                accepted_action_payloads=[
                    {
                        "type": action.type,
                        "chunk_id": action.chunk_id,
                        "target": action.target,
                        "option_idx": getattr(action, "option_idx", None),
                    }
                    for action in validation.accepted_actions
                ],
                rejected_action_payloads=[
                    rejected.action for rejected in validation.rejected_actions
                ],
                effective_effect_count=len(applied.effects),
            )
            write_artifact_json(gen_dir / "rules_summary.json", rules_summary)
        if (
            analysis_payload_for_report is not None
            and proposed_envelope_payload_for_report is not None
        ):
            exploit_claims = analysis_payload_for_report.get("exploit_claims")
            explore_claims = analysis_payload_for_report.get("explore_claims")
            exploit_claims_list = (
                [item for item in exploit_claims if isinstance(item, dict)]
                if isinstance(exploit_claims, list)
                else []
            )
            explore_claims_list = (
                [item for item in explore_claims if isinstance(item, dict)]
                if isinstance(explore_claims, list)
                else []
            )
            if len(exploit_claims_list) > 0 or len(explore_claims_list) > 0:
                report_lines = [
                    "# Single-Chunk Analysis",
                    "",
                    "## Exploit Claims",
                    (
                        "\n".join(
                            f"- {json.dumps(claim, sort_keys=True)}"
                            for claim in exploit_claims_list
                        )
                    ),
                    "",
                    "## Explore Claims",
                    (
                        "\n".join(
                            f"- {json.dumps(claim, sort_keys=True)}"
                            for claim in explore_claims_list
                        )
                    ),
                    "",
                ]
                (gen_dir / "analysis_report.md").write_text(
                    "\n".join(report_lines), encoding="utf-8"
                )
            write_artifact_json(
                gen_dir / "analysis_claims.json",
                {
                    "schema_version": "hyperpriors.analysis_claims",
                    "run_id": state.run_id,
                    "generation": generation,
                    "created_at_utc": now,
                    "exploit_claims": (
                        exploit_claims_list if len(exploit_claims_list) > 0 else []
                    ),
                    "explore_claims": (
                        explore_claims_list if len(explore_claims_list) > 0 else []
                    ),
                    "resolved_exploit_claims": (
                        analysis_payload_for_report.get("resolved_exploit_claims")
                        if isinstance(
                            analysis_payload_for_report.get("resolved_exploit_claims"),
                            list,
                        )
                        else []
                    ),
                    "resolved_explore_claims": (
                        analysis_payload_for_report.get("resolved_explore_claims")
                        if isinstance(
                            analysis_payload_for_report.get("resolved_explore_claims"),
                            list,
                        )
                        else []
                    ),
                    "unresolved_claims": (
                        analysis_payload_for_report.get("unresolved_claims")
                        if isinstance(
                            analysis_payload_for_report.get("unresolved_claims"),
                            list,
                        )
                        else []
                    ),
                },
            )
            write_artifact_json(
                gen_dir / "action_compile_report.json",
                (
                    compile_report_payload
                    if compile_report_payload is not None
                    else _build_action_compile_report_payload(
                        run_id=state.run_id,
                        generation=generation,
                        created_at_utc=now,
                        surface_payload=index_payload,
                        analysis_payload=analysis_payload_for_report,
                        proposed_envelope_payload=proposed_envelope_payload_for_report,
                        proposed_candidate_payload=(
                            proposed_candidate_payload_for_report
                            if proposed_candidate_payload_for_report is not None
                            else {"actions": []}
                        ),
                        validation=validation,
                        mix_policy_required=mix_policy_required,
                        mix_policy_initially_satisfied=mix_policy_initially_satisfied,
                        mix_policy_satisfied=mix_policy_satisfied,
                        mix_policy_repair_attempted=mix_policy_repair_attempted,
                        claim_coverage_policy_required=claim_coverage_policy_required,
                        claim_coverage_policy_initially_satisfied=(
                            claim_coverage_policy_initially_satisfied
                        ),
                        claim_coverage_policy_satisfied=(
                            claim_coverage_policy_satisfied
                        ),
                        claim_coverage_policy_repair_attempted=(
                            claim_coverage_policy_repair_attempted
                        ),
                    )
                ),
            )
        validation_report = build_validation_report_payload(
            envelope=envelope,
            policy=policy,
            result=validation,
            created_at_utc=now,
        )
        write_validated_artifact_json(
            gen_dir / "validation_report.json",
            payload=validation_report,
            schema_filename="validation_report.schema.json",
        )
        effective_policy_summary = build_effective_policy_summary_payload(
            surface=surface,
            applied=applied,
            created_at_utc=now,
        )
        write_validated_artifact_json(
            gen_dir / "effective_policy_summary.json",
            payload=effective_policy_summary,
            schema_filename="effective_policy_summary.schema.json",
        )
        effective_policy_effects = build_effective_policy_effects_payload(
            surface=surface,
            applied=applied,
            created_at_utc=now,
        )
        write_validated_artifact_json(
            gen_dir / "effective_policy_effects.json",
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
            gen_dir / "constraints_summary.json",
            payload=constraints_summary,
            schema_filename="constraints_summary.schema.json",
        )
        if config.audit_capture_model_probabilities_raw:
            snapshot_dir = state.artifacts_root / "model_probabilities_raw"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            base_payload = build_model_probabilities_raw_payload(
                run_id=state.run_id,
                generation=generation,
                model=state.base_model,
                updates=[],
                timestamp=now,
            )
            write_artifact_json(
                snapshot_dir / f"model_probabilities.raw.g{int(generation)}.json",
                base_payload,
            )
            effective_payload = build_model_probabilities_raw_payload(
                run_id=state.run_id,
                generation=generation,
                model=applied.effective_model,
                updates=[],
                timestamp=now,
            )
            effective_payload["artifact_type"] = "model_probabilities.effective"
            write_artifact_json(
                snapshot_dir / f"model_probabilities.effective.g{int(generation)}.json",
                effective_payload,
            )
        if config.memory_enabled and analysis_payload_for_report is not None:
            latest_observed_generation = state.recent_generations(1)
            observed_generation_payload = (
                latest_observed_generation[0] if latest_observed_generation else None
            )
            generation_best_fitness = (
                float(observed_generation_payload.best.fitness[0])
                if observed_generation_payload is not None
                and observed_generation_payload.best is not None
                and observed_generation_payload.best.fitness is not None
                and len(observed_generation_payload.best.fitness) > 0
                else None
            )
            best_so_far_fitness = _best_so_far_fitness(state)
            memory_payload = build_generation_memory_payload(
                generation=generation,
                analysis_payload=analysis_payload_for_report,
                validation=validation,
                observed_generation=(
                    observed_generation_payload.number
                    if observed_generation_payload is not None
                    else None
                ),
                generation_best_fitness=generation_best_fitness,
                best_so_far_fitness=best_so_far_fitness,
            )
            write_artifact_json(
                gen_dir / "generation_memory" / "decision.json",
                memory_payload,
            )


def _build_action_compile_report_payload(
    *,
    run_id: str,
    generation: int,
    created_at_utc: str,
    surface_payload: dict[str, object],
    analysis_payload: dict[str, object],
    proposed_envelope_payload: dict[str, object],
    proposed_candidate_payload: dict[str, object],
    validation: ActionValidationResult,
    mix_policy_required: bool,
    mix_policy_initially_satisfied: bool,
    mix_policy_satisfied: bool,
    mix_policy_repair_attempted: bool,
    claim_coverage_policy_required: bool,
    claim_coverage_policy_initially_satisfied: bool,
    claim_coverage_policy_satisfied: bool,
    claim_coverage_policy_repair_attempted: bool,
) -> dict[str, object]:
    target_families = _target_family_lookup(surface_payload=surface_payload)
    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_payload,
        context="_build_action_compile_report_payload",
    )
    exploit_claim_keys = _claim_key_set(
        analysis_payload.get("resolved_exploit_claims"),
        algorithm_lookup=algorithm_lookup,
    )
    explore_claim_keys = _claim_key_set(
        analysis_payload.get("resolved_explore_claims"),
        algorithm_lookup=algorithm_lookup,
    )
    claim_keys = exploit_claim_keys | explore_claim_keys

    proposed_actions = proposed_envelope_payload.get("actions")
    proposed_actions_list = (
        proposed_actions if isinstance(proposed_actions, list) else []
    )
    proposed_action_type_counts = _action_type_counts_from_payload_list(
        proposed_actions_list
    )
    accepted_action_type_counts = _action_type_counts_from_ir(validation)
    proposed_action_key_list = _action_key_list_from_payload_list(proposed_actions_list)
    accepted_action_key_list = _action_key_list_from_ir(validation)

    proposed_action_keys = set(proposed_action_key_list)
    accepted_action_keys = set(accepted_action_key_list)

    proposed_used_exploit = proposed_action_keys & exploit_claim_keys
    proposed_used_explore = proposed_action_keys & explore_claim_keys
    proposed_used_claims = proposed_action_keys & claim_keys

    accepted_used_exploit = accepted_action_keys & exploit_claim_keys
    accepted_used_explore = accepted_action_keys & explore_claim_keys
    accepted_used_claims = accepted_action_keys & claim_keys

    proposed_diversification = _measure_action_portfolio_diversification(
        action_keys=proposed_action_key_list,
        explore_claim_keys=explore_claim_keys,
        exploit_claim_keys=exploit_claim_keys,
        target_families=target_families,
    )
    accepted_diversification = _measure_action_portfolio_diversification(
        action_keys=accepted_action_key_list,
        explore_claim_keys=explore_claim_keys,
        exploit_claim_keys=exploit_claim_keys,
        target_families=target_families,
    )
    claim_ref_support_map = _extract_claim_ref_support_map(
        analysis_payload=analysis_payload
    )
    referenced_claim_refs = _extract_action_source_claim_refs(
        candidate_payload=proposed_candidate_payload
    )
    known_referenced_claim_refs = {
        claim_ref
        for claim_ref in referenced_claim_refs
        if claim_ref in claim_ref_support_map
    }
    supported_claim_refs = {
        claim_ref
        for claim_ref, support in claim_ref_support_map.items()
        if support == "supported"
    }
    contradicted_claim_refs = {
        claim_ref
        for claim_ref, support in claim_ref_support_map.items()
        if support == "contradicted"
    }
    exploit_support_diagnostics = _extract_exploit_support_diagnostics(
        analysis_payload=analysis_payload
    )
    supported_claims_used = known_referenced_claim_refs & supported_claim_refs
    supported_exploit_claims_used = (
        known_referenced_claim_refs & exploit_support_diagnostics["supported_refs"]
    )
    inconclusive_exploit_claims_used = (
        known_referenced_claim_refs & exploit_support_diagnostics["inconclusive_refs"]
    )
    contradicted_actions_total = sum(
        1 for claim_ref in referenced_claim_refs if claim_ref in contradicted_claim_refs
    )
    claim_coverage_ratio = (
        float(len(known_referenced_claim_refs)) / float(len(claim_ref_support_map))
        if len(claim_ref_support_map) > 0
        else 0.0
    )
    supported_claim_usage_ratio = (
        float(len(supported_claims_used)) / float(len(supported_claim_refs))
        if len(supported_claim_refs) > 0
        else 0.0
    )
    repeated_target_share_delta = (
        accepted_diversification.top_target_share
        - proposed_diversification.top_target_share
    )

    return {
        "schema_version": "hyperpriors.action_compile_report",
        "run_id": run_id,
        "generation": int(generation),
        "created_at_utc": created_at_utc,
        "analysis_exploit_claim_objects": (
            len(analysis_payload.get("exploit_claims"))
            if isinstance(analysis_payload.get("exploit_claims"), list)
            else 0
        ),
        "analysis_explore_claim_objects": (
            len(analysis_payload.get("explore_claims"))
            if isinstance(analysis_payload.get("explore_claims"), list)
            else 0
        ),
        "analysis_claims_exploit_total": len(exploit_claim_keys),
        "analysis_claims_explore_total": len(explore_claim_keys),
        "analysis_claims_total": len(claim_keys),
        "analysis_claims_unresolved": (
            len(analysis_payload.get("unresolved_claims"))
            if isinstance(analysis_payload.get("unresolved_claims"), list)
            else 0
        ),
        "proposed_actions_total": len(proposed_actions_list),
        "accepted_actions_total": len(validation.accepted_actions),
        "proposed_action_type_counts": proposed_action_type_counts,
        "accepted_action_type_counts": accepted_action_type_counts,
        "proposed_claims_used_by_actions_exploit": len(proposed_used_exploit),
        "proposed_claims_used_by_actions_explore": len(proposed_used_explore),
        "proposed_claims_used_by_actions": len(proposed_used_claims),
        "proposed_claims_unused_by_actions": len(claim_keys - proposed_used_claims),
        "accepted_claims_used_by_actions_exploit": len(accepted_used_exploit),
        "accepted_claims_used_by_actions_explore": len(accepted_used_explore),
        "accepted_claims_used_by_actions": len(accepted_used_claims),
        "accepted_claims_unused_by_actions": len(claim_keys - accepted_used_claims),
        "proposed_unique_targets": proposed_diversification.unique_targets,
        "proposed_unique_algorithm_groups": (
            proposed_diversification.unique_algorithm_groups
        ),
        "proposed_parameter_action_count": proposed_diversification.parameter_actions,
        "proposed_algorithm_global_action_count": (
            proposed_diversification.algorithm_global_actions
        ),
        "proposed_algorithm_edge_action_count": (
            proposed_diversification.algorithm_edge_actions
        ),
        "proposed_action_family_counts": {
            "parameter": proposed_diversification.parameter_actions,
            "algorithm_global": proposed_diversification.algorithm_global_actions,
            "algorithm_edge": proposed_diversification.algorithm_edge_actions,
        },
        "proposed_top_target_share": proposed_diversification.top_target_share,
        "proposed_explore_top_target_share": (
            proposed_diversification.explore_top_target_share
        ),
        "proposed_exploit_top_target_share": (
            proposed_diversification.exploit_top_target_share
        ),
        "accepted_unique_targets": accepted_diversification.unique_targets,
        "accepted_unique_algorithm_groups": (
            accepted_diversification.unique_algorithm_groups
        ),
        "accepted_parameter_action_count": accepted_diversification.parameter_actions,
        "accepted_algorithm_global_action_count": (
            accepted_diversification.algorithm_global_actions
        ),
        "accepted_algorithm_edge_action_count": (
            accepted_diversification.algorithm_edge_actions
        ),
        "accepted_action_family_counts": {
            "parameter": accepted_diversification.parameter_actions,
            "algorithm_global": accepted_diversification.algorithm_global_actions,
            "algorithm_edge": accepted_diversification.algorithm_edge_actions,
        },
        "accepted_top_target_share": accepted_diversification.top_target_share,
        "accepted_explore_top_target_share": (
            accepted_diversification.explore_top_target_share
        ),
        "accepted_exploit_top_target_share": (
            accepted_diversification.exploit_top_target_share
        ),
        "mix_policy_required": bool(mix_policy_required),
        "mix_policy_initially_satisfied": bool(mix_policy_initially_satisfied),
        "mix_policy_satisfied": mix_policy_satisfied,
        "mix_policy_repair_attempted": bool(mix_policy_repair_attempted),
        "claim_coverage_policy_required": bool(claim_coverage_policy_required),
        "claim_coverage_policy_initially_satisfied": bool(
            claim_coverage_policy_initially_satisfied
        ),
        "claim_coverage_policy_satisfied": bool(claim_coverage_policy_satisfied),
        "claim_coverage_policy_repair_attempted": bool(
            claim_coverage_policy_repair_attempted
        ),
        "claims_with_refs_total": len(claim_ref_support_map),
        "supported_claims_total": len(supported_claim_refs),
        "supported_claims_used_by_actions": len(supported_claims_used),
        "supported_exploit_claims_used_by_actions": len(supported_exploit_claims_used),
        "inconclusive_exploit_claims_used_by_actions": len(
            inconclusive_exploit_claims_used
        ),
        "claim_coverage_ratio": claim_coverage_ratio,
        "supported_claim_usage_ratio": supported_claim_usage_ratio,
        "contradicted_actions_total": contradicted_actions_total,
        "contradicted_exploit_claims_filtered_total": exploit_support_diagnostics[
            "contradicted_total"
        ],
        "exploit_claims_supported_by_positive_total": exploit_support_diagnostics[
            "supported_positive_total"
        ],
        "exploit_claims_supported_by_performance_negative_total": (
            exploit_support_diagnostics["supported_performance_negative_total"]
        ),
        "exploit_claims_supported_by_feasibility_negative_total": (
            exploit_support_diagnostics["supported_feasibility_negative_total"]
        ),
        "exploit_claims_supported_by_runtime_negative_total": (
            exploit_support_diagnostics["supported_runtime_negative_total"]
        ),
        "exploit_claims_contradicted_by_performance_negative_total": (
            exploit_support_diagnostics["contradicted_performance_negative_total"]
        ),
        "exploit_claims_contradicted_by_feasibility_negative_total": (
            exploit_support_diagnostics["contradicted_feasibility_negative_total"]
        ),
        "exploit_claims_contradicted_by_runtime_negative_total": (
            exploit_support_diagnostics["contradicted_runtime_negative_total"]
        ),
        "exploit_claims_inconclusive_total": exploit_support_diagnostics[
            "inconclusive_total"
        ],
        "repeated_target_share_delta": repeated_target_share_delta,
    }


def _assert_single_chunk_no_algorithm_edge_actions(
    *, report_payload: Mapping[str, object]
) -> None:
    proposed = report_payload.get("proposed_algorithm_edge_action_count")
    accepted = report_payload.get("accepted_algorithm_edge_action_count")
    proposed_count = int(proposed) if isinstance(proposed, int) else 0
    accepted_count = int(accepted) if isinstance(accepted, int) else 0
    if proposed_count == 0 and accepted_count == 0:
        return
    raise HyperpriorsRuntimeConfigError(
        "Single-Chunk invariant violated: algorithm_edge actions are not allowed.",
        details={
            "proposed_algorithm_edge_action_count": proposed_count,
            "accepted_algorithm_edge_action_count": accepted_count,
        },
    )


def _claim_key_set(
    claims_value: object, *, algorithm_lookup: AlgorithmCatalogLookup
) -> set[tuple[str, int]]:
    if not isinstance(claims_value, list):
        return set()
    keys: set[tuple[str, int]] = set()
    for claim in claims_value:
        if not isinstance(claim, dict):
            continue
        target = claim.get("target")
        option_idx = claim.get("option_idx")
        if isinstance(target, str) and isinstance(option_idx, int):
            canonical_target = canonicalize_target_for_claim_action_key(
                target=target, lookup=algorithm_lookup
            )
            keys.add((canonical_target, option_idx))
    return keys


def _extract_claim_ref_support_map(
    *, analysis_payload: Mapping[str, object]
) -> dict[str, str]:
    claim_ref_support: dict[str, str] = {}
    for bucket in ("resolved_exploit_claims", "resolved_explore_claims"):
        value = analysis_payload.get(bucket)
        if not isinstance(value, list):
            continue
        for claim in value:
            if not isinstance(claim, dict):
                continue
            claim_ref = claim.get("claim_ref")
            support_class = claim.get("support_class")
            if not isinstance(claim_ref, str):
                continue
            if support_class not in {"supported", "contradicted", "inconclusive"}:
                raise HyperpriorsRuntimeConfigError(
                    "Resolved claim support class is invalid.",
                    details={
                        "bucket": bucket,
                        "claim_ref": claim_ref,
                        "support_class": support_class,
                    },
                )
            claim_ref_support[claim_ref] = support_class
    return claim_ref_support


def _extract_exploit_support_diagnostics(
    *, analysis_payload: Mapping[str, object]
) -> dict[str, object]:
    diagnostics: dict[str, object] = {
        "supported_refs": set(),
        "inconclusive_refs": set(),
        "contradicted_total": 0,
        "supported_positive_total": 0,
        "supported_performance_negative_total": 0,
        "supported_feasibility_negative_total": 0,
        "supported_runtime_negative_total": 0,
        "contradicted_performance_negative_total": 0,
        "contradicted_feasibility_negative_total": 0,
        "contradicted_runtime_negative_total": 0,
        "inconclusive_total": 0,
    }
    value = analysis_payload.get("resolved_exploit_claims")
    if not isinstance(value, list):
        return diagnostics
    for claim in value:
        if not isinstance(claim, dict):
            continue
        claim_ref = claim.get("claim_ref")
        support_class = claim.get("support_class")
        support_basis = claim.get("support_basis")
        if not isinstance(claim_ref, str) or not isinstance(support_class, str):
            continue
        if support_class == "supported":
            supported_refs = diagnostics["supported_refs"]
            assert isinstance(supported_refs, set)
            supported_refs.add(claim_ref)
            _increment_support_basis_counter(
                diagnostics=diagnostics,
                support_class=support_class,
                support_basis=support_basis,
            )
        elif support_class == "contradicted":
            diagnostics["contradicted_total"] = (
                int(diagnostics["contradicted_total"]) + 1
            )
            _increment_support_basis_counter(
                diagnostics=diagnostics,
                support_class=support_class,
                support_basis=support_basis,
            )
        elif support_class == "inconclusive":
            inconclusive_refs = diagnostics["inconclusive_refs"]
            assert isinstance(inconclusive_refs, set)
            inconclusive_refs.add(claim_ref)
            diagnostics["inconclusive_total"] = (
                int(diagnostics["inconclusive_total"]) + 1
            )
    return diagnostics


def _increment_support_basis_counter(
    *,
    diagnostics: dict[str, object],
    support_class: str,
    support_basis: object,
) -> None:
    if support_class == "supported":
        if support_basis == "positive_dominant":
            diagnostics["supported_positive_total"] = (
                int(diagnostics["supported_positive_total"]) + 1
            )
        elif support_basis == "performance_negative_dominant":
            diagnostics["supported_performance_negative_total"] = (
                int(diagnostics["supported_performance_negative_total"]) + 1
            )
        elif support_basis == "feasibility_negative_repeated":
            diagnostics["supported_feasibility_negative_total"] = (
                int(diagnostics["supported_feasibility_negative_total"]) + 1
            )
        elif support_basis == "runtime_negative_repeated":
            diagnostics["supported_runtime_negative_total"] = (
                int(diagnostics["supported_runtime_negative_total"]) + 1
            )
        return
    if support_class != "contradicted":
        return
    if support_basis == "performance_negative_dominant":
        diagnostics["contradicted_performance_negative_total"] = (
            int(diagnostics["contradicted_performance_negative_total"]) + 1
        )
    elif support_basis == "feasibility_negative_repeated":
        diagnostics["contradicted_feasibility_negative_total"] = (
            int(diagnostics["contradicted_feasibility_negative_total"]) + 1
        )
    elif support_basis == "runtime_negative_repeated":
        diagnostics["contradicted_runtime_negative_total"] = (
            int(diagnostics["contradicted_runtime_negative_total"]) + 1
        )


def _extract_action_source_claim_refs(
    *, candidate_payload: Mapping[str, object]
) -> tuple[str, ...]:
    actions_value = candidate_payload.get("actions")
    if not isinstance(actions_value, list):
        return ()
    refs: list[str] = []
    for action in actions_value:
        if not isinstance(action, dict):
            continue
        source_claim_ref = action.get("source_claim_ref")
        if isinstance(source_claim_ref, str):
            refs.append(source_claim_ref)
    return tuple(refs)


def _max_actions_from_surface(*, surface_payload: Mapping[str, object]) -> int:
    budgets = surface_payload.get("budgets")
    if not isinstance(budgets, Mapping):
        return 0
    max_actions = budgets.get("max_actions")
    if isinstance(max_actions, int):
        return int(max_actions)
    return 0


@dataclass(frozen=True, slots=True)
class _ExploreMixPolicyAssessment:
    required: bool
    satisfied: bool
    action_keys: tuple[tuple[str, int], ...]
    explore_claim_keys: tuple[tuple[str, int], ...]
    matched_explore_action_keys: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class _ClaimCoveragePolicyAssessment:
    required: bool
    satisfied: bool
    supported_claims_total: int
    supported_claims_used_by_actions: int
    actions_total: int
    max_actions: int
    supported_claim_usage_ratio: float


@dataclass(frozen=True, slots=True)
class _DiversificationMetrics:
    unique_targets: int
    unique_algorithm_groups: int
    parameter_actions: int
    algorithm_global_actions: int
    algorithm_edge_actions: int
    top_target_share: float
    explore_top_target_share: float
    exploit_top_target_share: float


def _assess_explore_mix_policy(
    *,
    analysis_payload: dict[str, object],
    envelope_payload: dict[str, object],
    surface_payload: dict[str, object],
) -> _ExploreMixPolicyAssessment:
    actions_value = envelope_payload.get("actions")
    if not isinstance(actions_value, list):
        return _ExploreMixPolicyAssessment(
            required=False,
            satisfied=True,
            action_keys=(),
            explore_claim_keys=(),
            matched_explore_action_keys=(),
        )
    action_keys: list[tuple[str, int]] = []
    for action in actions_value:
        if not isinstance(action, dict):
            continue
        target = action.get("target")
        option_idx = action.get("option_idx")
        if isinstance(target, str) and isinstance(option_idx, int):
            action_keys.append((target, option_idx))

    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_payload,
        context="_assess_explore_mix_policy",
    )
    explore_claim_keys = _claim_key_set(
        analysis_payload.get("resolved_explore_claims"),
        algorithm_lookup=algorithm_lookup,
    )
    matched_keys = tuple(key for key in action_keys if key in explore_claim_keys)
    required = len(action_keys) > 1 and len(explore_claim_keys) > 0
    satisfied = (not required) or len(matched_keys) > 0
    return _ExploreMixPolicyAssessment(
        required=required,
        satisfied=satisfied,
        action_keys=tuple(action_keys),
        explore_claim_keys=tuple(sorted(explore_claim_keys)),
        matched_explore_action_keys=matched_keys,
    )


def _assess_claim_coverage_policy(
    *,
    analysis_payload: Mapping[str, object],
    candidate_payload: Mapping[str, object],
    surface_payload: Mapping[str, object],
) -> _ClaimCoveragePolicyAssessment:
    claim_ref_support_map = _extract_claim_ref_support_map(
        analysis_payload=analysis_payload
    )
    supported_claim_refs = {
        claim_ref
        for claim_ref, support_class in claim_ref_support_map.items()
        if support_class == "supported"
    }
    actions_value = candidate_payload.get("actions")
    actions = (
        [item for item in actions_value if isinstance(item, dict)]
        if isinstance(actions_value, list)
        else []
    )
    actions_total = len(actions)
    used_supported_refs: set[str] = set()
    for action in actions:
        source_claim_ref = action.get("source_claim_ref")
        if (
            isinstance(source_claim_ref, str)
            and source_claim_ref in supported_claim_refs
        ):
            used_supported_refs.add(source_claim_ref)
    supported_total = len(supported_claim_refs)
    used_supported_total = len(used_supported_refs)
    max_actions = _max_actions_from_surface(surface_payload=surface_payload)
    supported_usage_ratio = (
        float(used_supported_total) / float(supported_total)
        if supported_total > 0
        else 0.0
    )
    has_capacity = max_actions <= 0 or actions_total < max_actions
    required = supported_total >= 4 and has_capacity
    satisfied = (not required) or supported_usage_ratio >= 0.35
    return _ClaimCoveragePolicyAssessment(
        required=required,
        satisfied=satisfied,
        supported_claims_total=supported_total,
        supported_claims_used_by_actions=used_supported_total,
        actions_total=actions_total,
        max_actions=max_actions,
        supported_claim_usage_ratio=supported_usage_ratio,
    )


def _resolve_label_actions_to_canonical_envelope(
    *,
    run_id: str,
    generation: int,
    candidate_payload: dict[str, object],
    surface_payload: dict[str, object],
    claim_ref_support_map: Mapping[str, str],
) -> tuple[dict[str, object], tuple[RejectedAction, ...]]:
    actions_raw = candidate_payload.get("actions")
    constraints_raw = candidate_payload.get("constraints")
    notes_raw = candidate_payload.get("notes")

    actions_list = actions_raw if isinstance(actions_raw, list) else []
    constraints_list = constraints_raw if isinstance(constraints_raw, list) else []
    notes = notes_raw if isinstance(notes_raw, str) or notes_raw is None else None

    label_lookup = _build_target_option_label_lookup(surface_payload=surface_payload)
    target_kind_lookup = _target_kind_lookup_from_surface(
        surface_payload=surface_payload
    )
    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_payload,
        context="_resolve_label_actions_to_canonical_envelope",
    )
    resolved_actions: list[dict[str, object]] = []
    rejected_actions: list[RejectedAction] = []

    for action in actions_list:
        if not isinstance(action, dict):
            rejected_actions.append(
                RejectedAction(
                    action={"invalid_action": action},
                    reason="policy_disallowed",
                    details={"reason": "action_must_be_object"},
                )
            )
            continue
        action_type = action.get("type")
        target = action.get("target")
        option_label = action.get("option_label")
        strength = action.get("strength")
        confidence = action.get("confidence")
        rationale = action.get("rationale")
        source_claim_ref_present = "source_claim_ref" in action
        source_claim_ref = action.get("source_claim_ref")

        if not isinstance(action_type, str):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "missing_action_type"},
                )
            )
            continue
        if action_type not in {
            "PreferCategorical",
            "AvoidCategorical",
            "SetNumericPrior",
            "ClampNumeric",
            "SetBooleanPrior",
        }:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "unsupported_action_type", "type": action_type},
                )
            )
            continue
        if action_type in {
            "PreferCategorical",
            "AvoidCategorical",
            "SetNumericPrior",
            "SetBooleanPrior",
        } and strength not in {"weak", "moderate", "strong"}:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "invalid_strength", "strength": strength},
                )
            )
            continue
        if not isinstance(confidence, (int, float)):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "invalid_confidence", "confidence": confidence},
                )
            )
            continue
        if not isinstance(rationale, str) or len(rationale.strip()) == 0:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "missing_rationale"},
                )
            )
            continue
        if not source_claim_ref_present:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "missing_source_claim_ref"},
                )
            )
            continue
        if source_claim_ref is not None and not isinstance(source_claim_ref, str):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "invalid_source_claim_ref_type"},
                )
            )
            continue
        if (
            isinstance(source_claim_ref, str)
            and source_claim_ref not in claim_ref_support_map
        ):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={
                        "reason": "unknown_source_claim_ref",
                        "source_claim_ref": source_claim_ref,
                    },
                )
            )
            continue
        if source_claim_ref is None and (
            not isinstance(notes, str) or len(notes.strip()) == 0
        ):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="policy_disallowed",
                    details={"reason": "derived_action_requires_notes_justification"},
                )
            )
            continue
        if not isinstance(target, str):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="unknown_target",
                    details={"reason": "target_must_be_string"},
                )
            )
            continue

        if action_type == "SetNumericPrior":
            mean = action.get("mean")
            dev = action.get("dev")
            if target_kind_lookup.get(target) != "numeric":
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="unknown_target",
                        details={"reason": "numeric_target_required", "target": target},
                    )
                )
                continue
            if not isinstance(mean, (int, float)) or not isinstance(dev, (int, float)):
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="policy_disallowed",
                        details={"reason": "invalid_numeric_prior_fields"},
                    )
                )
                continue
            resolved_actions.append(
                {
                    "type": action_type,
                    "chunk_id": "tier1.global",
                    "target": target,
                    "mean": float(mean),
                    "dev": float(dev),
                    "strength": strength,
                    "confidence": float(confidence),
                    "rationale": rationale.strip(),
                }
            )
            continue

        if action_type == "ClampNumeric":
            min_value = action.get("min")
            max_value = action.get("max")
            if target_kind_lookup.get(target) != "numeric":
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="unknown_target",
                        details={"reason": "numeric_target_required", "target": target},
                    )
                )
                continue
            if not isinstance(min_value, (int, float)) or not isinstance(
                max_value, (int, float)
            ):
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="policy_disallowed",
                        details={"reason": "invalid_numeric_clamp_fields"},
                    )
                )
                continue
            if float(min_value) > float(max_value):
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="policy_disallowed",
                        details={"reason": "invalid_numeric_clamp_range"},
                    )
                )
                continue
            resolved_actions.append(
                {
                    "type": action_type,
                    "chunk_id": "tier1.global",
                    "target": target,
                    "min": float(min_value),
                    "max": float(max_value),
                    "confidence": float(confidence),
                    "rationale": rationale.strip(),
                }
            )
            continue

        if action_type == "SetBooleanPrior":
            p_true = action.get("p_true")
            if target_kind_lookup.get(target) != "boolean":
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="unknown_target",
                        details={"reason": "boolean_target_required", "target": target},
                    )
                )
                continue
            if not isinstance(p_true, (int, float)):
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="policy_disallowed",
                        details={"reason": "invalid_boolean_prior_fields"},
                    )
                )
                continue
            resolved_actions.append(
                {
                    "type": action_type,
                    "chunk_id": "tier1.global",
                    "target": target,
                    "p_true": float(p_true),
                    "strength": strength,
                    "confidence": float(confidence),
                    "rationale": rationale.strip(),
                }
            )
            continue

        if is_ambiguous_algorithm_target_name(
            target_name=target, lookup=algorithm_lookup
        ):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="ambiguous_option_label",
                    details={
                        "reason": "ambiguous_algorithm_target",
                        "target": target,
                    },
                )
            )
            continue
        if is_algorithm_target_name(target_name=target, lookup=algorithm_lookup):
            if option_label is not None:
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="policy_disallowed",
                        details={
                            "reason": "option_label_must_be_null_for_algorithm_target",
                            "target": target,
                        },
                    )
                )
                continue
            resolved_algorithm = resolve_algorithm_target_name(
                target_name=target, lookup=algorithm_lookup
            )
            if resolved_algorithm is None:
                rejected_actions.append(
                    RejectedAction(
                        action=dict(action),
                        reason="unknown_target",
                        details={"target": target},
                    )
                )
                continue
            option_idx, _canonical_label = resolved_algorithm
            resolved_actions.append(
                {
                    "type": action_type,
                    "chunk_id": "tier1.global",
                    "target": "__ALGORITHM_GLOBAL__",
                    "option_idx": int(option_idx),
                    "strength": strength,
                    "confidence": float(confidence),
                    "rationale": rationale.strip(),
                }
            )
            continue

        if not isinstance(option_label, str):
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="unknown_option_label",
                    details={"reason": "option_label_must_be_string", "target": target},
                )
            )
            continue

        target_lookup = label_lookup.get(target)
        if target_lookup is None:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="unknown_target",
                    details={"target": target},
                )
            )
            continue
        normalized_label = normalize_option_label(option_label)
        if normalized_label in target_lookup.ambiguous_labels:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="ambiguous_option_label",
                    details={
                        "target": target,
                        "option_label": option_label,
                        "ambiguous_option_labels": sorted(
                            target_lookup.ambiguous_labels
                        ),
                    },
                )
            )
            continue
        option_idx = target_lookup.option_idx_by_label.get(normalized_label)
        if option_idx is None:
            rejected_actions.append(
                RejectedAction(
                    action=dict(action),
                    reason="unknown_option_label",
                    details={
                        "target": target,
                        "option_label": option_label,
                        "allowed_option_labels": sorted(
                            target_lookup.option_idx_by_label.keys()
                        ),
                    },
                )
            )
            continue

        resolved_actions.append(
            {
                "type": action_type,
                "chunk_id": "tier1.global",
                "target": target,
                "option_idx": int(option_idx),
                "strength": strength,
                "confidence": float(confidence),
                "rationale": rationale.strip(),
            }
        )

    canonical_payload = {
        "schema_version": "hyperpriors.action_envelope.tier1",
        "run_id": run_id,
        "generation": int(generation),
        "actions": resolved_actions,
        "constraints": constraints_list,
        "notes": notes,
    }
    return canonical_payload, tuple(rejected_actions)


def _build_target_option_label_lookup(
    *, surface_payload: dict[str, object]
) -> dict[str, TargetOptionLabelLookup]:
    return build_target_option_label_lookup(
        surface_payload=surface_payload,
        context="_build_target_option_label_lookup",
    )


def _target_kind_lookup_from_surface(
    *, surface_payload: Mapping[str, object]
) -> dict[str, str]:
    targets_value = surface_payload.get("targets")
    if not isinstance(targets_value, list):
        return {}
    kinds: dict[str, str] = {}
    for item in targets_value:
        if not isinstance(item, dict):
            continue
        target = item.get("target")
        kind = item.get("kind")
        if isinstance(target, str) and isinstance(kind, str):
            kinds[target] = kind
    return kinds


def _action_keys_from_payload_list(
    actions_list: list[object],
) -> set[tuple[str, int]]:
    return set(_action_key_list_from_payload_list(actions_list))


def _action_key_list_from_payload_list(
    actions_list: list[object],
) -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    for action in actions_list:
        if not isinstance(action, dict):
            continue
        action_type = action.get("type")
        target = action.get("target")
        option_idx = action.get("option_idx")
        if not isinstance(target, str):
            continue
        if isinstance(option_idx, int):
            keys.append((target, option_idx))
            continue
        synthetic_option_idx = _synthetic_option_idx_for_action_type(action_type)
        if synthetic_option_idx is not None:
            keys.append((target, synthetic_option_idx))
    return keys


def _action_key_list_from_ir(
    validation: ActionValidationResult,
) -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    for action in validation.accepted_actions:
        target = getattr(action, "target", None)
        option_idx = getattr(action, "option_idx", None)
        if not isinstance(target, str):
            continue
        if isinstance(option_idx, int):
            keys.append((target, option_idx))
            continue
        synthetic_option_idx = _synthetic_option_idx_for_action_type(action.type)
        if synthetic_option_idx is not None:
            keys.append((target, synthetic_option_idx))
    return keys


def _synthetic_option_idx_for_action_type(action_type: object) -> int | None:
    if action_type == "SetNumericPrior":
        return -1001
    if action_type == "ClampNumeric":
        return -1002
    if action_type == "SetBooleanPrior":
        return -1003
    return None


def _action_type_counts_from_payload_list(
    actions_list: list[object],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for action in actions_list:
        if not isinstance(action, dict):
            continue
        action_type = action.get("type")
        if isinstance(action_type, str):
            counts[action_type] = counts.get(action_type, 0) + 1
    return counts


def _action_type_counts_from_ir(
    validation: ActionValidationResult,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for action in validation.accepted_actions:
        counts[action.type] = counts.get(action.type, 0) + 1
    return counts


def _measure_action_portfolio_diversification(
    *,
    action_keys: list[tuple[str, int]],
    explore_claim_keys: set[tuple[str, int]],
    exploit_claim_keys: set[tuple[str, int]],
    target_families: Mapping[str, str],
) -> _DiversificationMetrics:
    targets = [target for target, _option_idx in action_keys]
    unique_targets = len(set(targets))
    unique_algorithm_groups = len(
        {
            _algorithm_group(target=target, target_families=target_families)
            for target in targets
        }
    )
    parameter_actions = sum(
        1 for target in targets if target_families.get(target) == "parameter"
    )
    algorithm_global_actions = sum(
        1 for target in targets if target_families.get(target) == "algorithm_global"
    )
    algorithm_edge_actions = sum(
        1 for target in targets if target_families.get(target) == "algorithm_edge"
    )
    top_target_share = _top_target_share(targets)

    explore_targets = [
        target
        for target, option_idx in action_keys
        if (target, option_idx) in explore_claim_keys
    ]
    exploit_targets = [
        target
        for target, option_idx in action_keys
        if (target, option_idx) in exploit_claim_keys
    ]
    return _DiversificationMetrics(
        unique_targets=unique_targets,
        unique_algorithm_groups=unique_algorithm_groups,
        parameter_actions=parameter_actions,
        algorithm_global_actions=algorithm_global_actions,
        algorithm_edge_actions=algorithm_edge_actions,
        top_target_share=top_target_share,
        explore_top_target_share=_top_target_share(explore_targets),
        exploit_top_target_share=_top_target_share(exploit_targets),
    )


def _top_target_share(targets: list[str]) -> float:
    total = len(targets)
    if total == 0:
        return 0.0
    counts: dict[str, int] = {}
    for target in targets:
        counts[target] = counts.get(target, 0) + 1
    return max(counts.values()) / float(total)


def _best_so_far_fitness(state: SearchState) -> float | None:
    values: list[float] = []
    for generation in state.generations:
        best = generation.best
        if best is None or best.fitness is None or len(best.fitness) == 0:
            continue
        values.append(float(best.fitness[0]))
    return max(values) if values else None


def _algorithm_group(*, target: str, target_families: Mapping[str, str]) -> str:
    family = target_families.get(target)
    if family == "algorithm_edge":
        return "ALGORITHM_EDGE"
    if family == "algorithm_global":
        return "ALGORITHM_GLOBAL"
    head, has_underscore, _ = target.partition("_")
    if has_underscore:
        return head
    return target


def _target_family_lookup(*, surface_payload: dict[str, object]) -> dict[str, str]:
    targets_value = surface_payload.get("targets")
    if not isinstance(targets_value, list):
        return {}

    families: dict[str, str] = {}
    for target_spec in targets_value:
        if not isinstance(target_spec, dict):
            continue
        target = target_spec.get("target")
        kind = target_spec.get("kind")
        if not isinstance(target, str) or not isinstance(kind, str):
            continue
        family = target_spec.get("target_family")
        if isinstance(family, str):
            families[target] = family
        elif kind in {"numeric", "boolean"}:
            families[target] = "parameter"
    return families


def _action_keys_from_ir(
    validation: ActionValidationResult,
) -> set[tuple[str, int]]:
    return set(_action_key_list_from_ir(validation))


def _persist_full_prompt_for_context_budget_error(
    *,
    config: HyperpriorsConfig,
    gen_dir: Path | None,
    request: LLMRequest,
    stage: str,
    error: HyperpriorsContextBudgetExceededError,
    generation: int,
) -> None:
    # Always attach full prompt text to error details for immediate CLI diagnostics.
    error.details["system_prompt_full"] = request.system_prompt
    error.details["user_prompt_full"] = request.user_prompt
    error.details["stage"] = stage
    error.details["generation"] = int(generation)

    if not (
        config.audit_enabled and config.audit_capture_llm_io and gen_dir is not None
    ):
        return

    gen_dir.mkdir(parents=True, exist_ok=True)
    system_filename = f"llm_system_prompt.{stage}.full.txt"
    user_filename = f"llm_user_prompt.{stage}.full.txt"
    system_path = gen_dir / system_filename
    user_path = gen_dir / user_filename

    # Preserve uncapped prompt text exactly as sent so context-budget failures are debuggable.
    system_path.write_text(request.system_prompt, encoding="utf-8")
    # Keep the canonical stage file aligned with the full capture on this failure path.
    (gen_dir / f"llm_system_prompt.{stage}.txt").write_text(
        request.system_prompt, encoding="utf-8"
    )
    user_path.write_text(request.user_prompt, encoding="utf-8")
    (gen_dir / f"llm_user_prompt.{stage}.txt").write_text(
        request.user_prompt, encoding="utf-8"
    )

    error.details["system_prompt_full_path"] = system_filename
    error.details["user_prompt_full_path"] = user_filename
