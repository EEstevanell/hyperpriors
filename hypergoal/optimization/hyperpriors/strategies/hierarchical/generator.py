"""Hierarchical Hyperpriors generator.

Runs the cluster, algorithm and parameter stages, then the continuity-memory stage.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hypergoal.core.registry.search_registry_manifest import (
    build_search_registry_manifest_from_graph,
)
from hypergoal.optimization.hyperpriors.actions import (
    ActionEnvelope,
    ActionValidationPolicy,
    action_envelope_to_payload,
    build_validation_report_payload,
    load_action_envelope_payload,
    validate_action_envelope_against_surface,
    write_validated_artifact_json,
)
from hypergoal.optimization.hyperpriors.config import (
    HierarchicalUnsupportedBackendError,
    HyperpriorsConfig,
)
from hypergoal.optimization.hyperpriors.context.compute_environment import (
    detect_compute_environment,
    render_compute_environment_text,
)
from hypergoal.optimization.hyperpriors.context.search_budget import (
    SearchBudgetSnapshot,
    render_search_budget_text,
)
from hypergoal.optimization.hyperpriors.effective import HyperpriorBuildRequest
from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.strategies.hierarchical.artifacts import (
    register_final_outputs,
    stage_dir_for,
    write_failure_artifact,
    write_stage_artifact,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.compiler import (
    _compile_algorithm_actions_for_cluster,
    compile_hierarchical_action_envelope_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context import (
    build_cluster_inventory_surface,
    load_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    build_algorithm_summaries,
    build_cluster_digest,
    generation_span,
    render_algorithm_coverage_text,
    render_algorithm_trajectory_digest_text,
    render_cluster_trajectory_digest_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.memory import (
    write_generation_memory_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalMemoryOutputRejectedError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.plan import (
    HierarchicalGenerationPlan,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _best_fitness,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.algorithm_assessment import (
    resolve_algorithm_assessment,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.cluster_assessment import (
    resolve_cluster_assessment,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.executor import (
    HierarchicalStageExecutor,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.generation_memory import (
    resolve_generation_memory,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.parameter_refinement import (
    resolve_parameter_refinement,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    build_final_action_surface,
    build_full_hierarchical_surface,
    build_numeric_value_types,
    build_parameter_refinement_surface,
    build_semantic_type_glossary_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessmentDecision,
    ExploratoryCluster,
    FocusedCluster,
    ParameterRefinementDecision,
    PriorMemoryEntry,
)
from hypergoal.optimization.hyperpriors.task_features import (
    TaskFeatureExtractionService,
    TaskFeatureInput,
)
from hypergoal.optimization.search.state import GenerationState, SearchState

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HierarchicalCompiledEnvelopePreflight:
    envelope_payload: dict[str, object]
    validation_policy: ActionValidationPolicy
    filtering_applied: bool


class HierarchicalHyperpriorGenerator:
    """LLM-only hierarchical Hyperpriors controller."""

    def __init__(
        self,
        *,
        config: HyperpriorsConfig,
        llm_runtime_config: HyperpriorsLLMRuntimeConfig | None = None,
        llm_executor: StructuredOutputExecutor | None = None,
        evaluation_timeout_s: float | None = None,
        evaluation_memory_limit_bytes: int | None = None,
        max_generations: int | None = None,
        search_timeout_s: float | None = None,
    ) -> None:
        self._config = config
        self._task_feature_service = TaskFeatureExtractionService.default()
        self._llm_runtime_config = llm_runtime_config
        self._llm_executor = llm_executor
        self._compute_env = detect_compute_environment(
            evaluation_timeout_s=evaluation_timeout_s,
            per_pipeline_memory_limit_bytes=evaluation_memory_limit_bytes,
        )
        self._max_generations = max_generations
        self._search_timeout_s = search_timeout_s
        # Captured lazily on first propose() so elapsed measures the
        # hyperprior-relevant window, not process startup or dataset prep.
        self._search_start_time: float | None = None
        self._pending_build_requests: dict[int, HyperpriorBuildRequest] = {}
        self._stage_executor = (
            HierarchicalStageExecutor(
                config=config,
                runtime_config=llm_runtime_config,
                executor=llm_executor,
            )
            if llm_runtime_config is not None and llm_executor is not None
            else None
        )

        if config.backend != "llm":
            raise HierarchicalUnsupportedBackendError(
                "Hierarchical Hyperpriors supports backend='llm' only.",
                details={"strategy": config.strategy, "backend": config.backend},
            )
        if llm_runtime_config is None or llm_executor is None:
            raise ValueError(
                "Hierarchical Hyperpriors requires an injected LLM runtime config "
                "and StructuredOutputExecutor."
            )

    def propose(
        self,
        state: SearchState,
        gen_state: GenerationState,
        generation: int,
    ) -> ActionEnvelope:
        _ = gen_state
        if self._search_start_time is None:
            self._search_start_time = time.monotonic()
        gen_dir: Path | None = None
        if self._config.audit_enabled:
            gen_dir = state.artifacts_root / "hyperpriors" / f"gen_{generation:04d}"
        return self._propose_inner(
            state=state,
            generation=generation,
            gen_dir=gen_dir,
        )

    def consume_build_request(self, *, generation: int) -> HyperpriorBuildRequest:
        request = self._pending_build_requests.pop(int(generation), None)
        if request is None:
            raise RuntimeError(
                "HierarchicalHyperpriorGenerator has no pending build request for "
                f"generation={generation}."
            )
        return request

    def _propose_inner(
        self,
        *,
        state: SearchState,
        generation: int,
        gen_dir: Path | None,
    ) -> ActionEnvelope:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        common_prompt_vars = self._build_common_prompt_vars(state=state)
        evidence_window = tuple(
            evidence
            for recent_generation in state.recent_generations(
                self._config.evidence_window_gens
            )
            for evidence in recent_generation.evidence
        )
        all_evidence = tuple(
            evidence
            for completed_generation in state.generations
            for evidence in completed_generation.evidence
        )
        observed_generation = (
            state.generations[-1].number if len(state.generations) > 0 else None
        )
        observed_generation_best_fitness = (
            _best_fitness(state.generations[-1].evidence)
            if len(state.generations) > 0
            else None
        )
        cluster_inventory = build_cluster_inventory_surface(
            graph=state.graph,
            run_id=state.run_id,
            generation=generation,
            max_focused_clusters=self._config.max_focused_clusters,
        )
        search_registry_manifest = build_search_registry_manifest_from_graph(
            state.graph
        )
        full_surface = build_full_hierarchical_surface(
            graph=state.graph,
            run_id=state.run_id,
            generation=generation,
            search_registry_manifest=search_registry_manifest,
        )
        numeric_value_types = build_numeric_value_types(graph=state.graph)
        glossary = build_semantic_type_glossary_payload(graph=state.graph)
        prior_memories: tuple[PriorMemoryEntry, ...] = (
            load_prior_memories(
                artifacts_root=state.artifacts_root,
                generation=generation,
                limit=self._config.hyperprior_memory_size,
            )
            if self._config.memory_enabled
            else ()
        )

        try:
            cluster_decision = resolve_cluster_assessment(
                stage_executor=self._require_stage_executor(),
                state=state,
                cluster_inventory=cluster_inventory,
                semantic_type_glossary=glossary,
                evidence_window=evidence_window,
                common_prompt_vars=common_prompt_vars,
                prior_memories=prior_memories,
                generation=generation,
                gen_dir=gen_dir,
                now=now,
                max_algorithm_actions=self._config.max_algorithm_actions,
                max_parameter_actions=self._config.max_parameter_actions,
                max_focused_clusters=self._config.max_focused_clusters,
            )
        except Exception as exc:
            self._record_stage_failure(
                stage_name="cluster_assessment",
                cluster_id=None,
                exc=exc,
                gen_dir=gen_dir,
                extra_payload=None,
            )
            raise

        cluster_by_id = {
            cluster.cluster_id: cluster for cluster in cluster_inventory.clusters
        }
        algorithm_decisions: list[AlgorithmAssessmentDecision] = []
        algorithm_routed_clusters: list[FocusedCluster | ExploratoryCluster] = []
        successful_stage2_clusters: list[FocusedCluster] = []
        for routed_cluster in sorted(
            (
                *cluster_decision.focused_clusters,
                *cluster_decision.exploratory_clusters,
            ),
            key=lambda item: item.cluster_id,
        ):
            cluster_descriptor = cluster_by_id[routed_cluster.cluster_id]
            try:
                algorithm_decision = resolve_algorithm_assessment(
                    stage_executor=self._require_stage_executor(),
                    state=state,
                    cluster=cluster_descriptor,
                    focused_cluster=routed_cluster,
                    full_surface=full_surface,
                    evidence_window=evidence_window,
                    common_prompt_vars=common_prompt_vars,
                    prior_memories=prior_memories,
                    cluster_assessment_summary=cluster_decision.cluster_assessment_summary,
                    generation=generation,
                    gen_dir=gen_dir,
                    now=now,
                )
            except Exception as exc:
                self._record_stage_failure(
                    stage_name="algorithm_assessment",
                    cluster_id=routed_cluster.cluster_id,
                    exc=exc,
                    gen_dir=gen_dir,
                    extra_payload=None,
                )
                raise
            algorithm_decisions.append(algorithm_decision)
            algorithm_routed_clusters.append(routed_cluster)
            if isinstance(routed_cluster, FocusedCluster):
                successful_stage2_clusters.append(routed_cluster)
            compiler_stage_dir = stage_dir_for(
                gen_dir,
                stage_name="compiler",
                cluster_id=routed_cluster.cluster_id,
            )
            compiler_actions = _compile_algorithm_actions_for_cluster(
                decision=algorithm_decision,
                final_surface=build_final_action_surface(
                    full_surface=full_surface,
                    algorithm_ids=tuple(
                        assessment.algorithm_id
                        for assessment in algorithm_decision.algorithm_assessments
                    ),
                    parameter_surface=build_parameter_refinement_surface(
                        full_surface=full_surface,
                        eligible_algorithm_ids=(),
                    ),
                    max_actions=(
                        self._config.max_algorithm_actions
                        + self._config.max_parameter_actions
                    ),
                ),
                quota=routed_cluster.algorithm_quota,
            )
            if compiler_stage_dir is not None:
                write_stage_artifact(
                    compiler_stage_dir / "algorithm_actions.json",
                    {"actions": compiler_actions},
                )

        parameter_decisions: list[ParameterRefinementDecision] = []
        for focused_cluster in sorted(
            successful_stage2_clusters,
            key=lambda item: item.cluster_id,
        ):
            decision = next(
                item
                for item in algorithm_decisions
                if item.cluster_id == focused_cluster.cluster_id
            )
            if len(decision.eligible_algorithm_ids) == 0:
                continue
            try:
                parameter_decision = resolve_parameter_refinement(
                    stage_executor=self._require_stage_executor(),
                    state=state,
                    focused_cluster=focused_cluster,
                    algorithm_decision=decision,
                    full_surface=full_surface,
                    numeric_value_types=numeric_value_types,
                    evidence_window=evidence_window,
                    common_prompt_vars=common_prompt_vars,
                    prior_memories=prior_memories,
                    cluster_assessment_summary=cluster_decision.cluster_assessment_summary,
                    generation=generation,
                    gen_dir=gen_dir,
                    now=now,
                    max_rendered_parameters=self._config.max_rendered_parameters,
                    max_rendered_traces=self._config.max_rendered_traces,
                )
            except Exception as exc:
                self._record_stage_failure(
                    stage_name="parameter_refinement",
                    cluster_id=focused_cluster.cluster_id,
                    exc=exc,
                    gen_dir=gen_dir,
                    extra_payload=None,
                )
                raise
            parameter_decisions.append(parameter_decision)

        reasoning_plan = HierarchicalGenerationPlan(
            cluster_decision=cluster_decision,
            algorithm_routed_clusters=tuple(algorithm_routed_clusters),
            focused_clusters=tuple(successful_stage2_clusters),
            algorithm_decisions=tuple(algorithm_decisions),
            parameter_decisions=tuple(parameter_decisions),
        )
        final_surface = build_final_action_surface(
            full_surface=full_surface,
            algorithm_ids=tuple(
                assessment.algorithm_id
                for decision in reasoning_plan.algorithm_decisions
                for assessment in decision.algorithm_assessments
            ),
            parameter_surface=build_parameter_refinement_surface(
                full_surface=full_surface,
                eligible_algorithm_ids=tuple(
                    algorithm_id
                    for decision in reasoning_plan.algorithm_decisions
                    for algorithm_id in decision.eligible_algorithm_ids
                ),
            ),
            max_actions=(
                self._config.max_algorithm_actions + self._config.max_parameter_actions
            ),
        )
        compiled_envelope = compile_hierarchical_action_envelope_payload(
            run_id=state.run_id,
            generation=generation,
            final_surface=final_surface,
            algorithm_routed_clusters=reasoning_plan.algorithm_routed_clusters,
            focused_clusters=reasoning_plan.focused_clusters,
            algorithm_decisions=reasoning_plan.algorithm_decisions,
            parameter_decisions=reasoning_plan.parameter_decisions,
        )
        compiled_preflight = _preflight_compiled_hierarchical_envelope(
            envelope_payload=compiled_envelope.envelope_payload,
            final_surface=final_surface,
        )
        _write_compiled_preflight_artifacts(
            gen_dir=gen_dir,
            now=now,
            proposed_envelope_payload=compiled_envelope.envelope_payload,
            accepted_envelope_payload=compiled_preflight.envelope_payload,
            final_surface=final_surface,
            validation_policy=compiled_preflight.validation_policy,
        )
        focused_cluster_ids = tuple(
            cluster.cluster_id for cluster in reasoning_plan.focused_clusters
        )
        focused_cluster_digest = build_cluster_digest(
            evidence_window=evidence_window,
            clusters=tuple(
                cluster_by_id[cluster_id] for cluster_id in focused_cluster_ids
            ),
            all_evidence=all_evidence,
        )
        algorithm_summaries_by_cluster = {
            cluster_id: build_algorithm_summaries(
                evidence_window=evidence_window,
                cluster=cluster_by_id[cluster_id],
                all_evidence=all_evidence,
                exclude_inactive_nested=True,
            )
            for cluster_id in focused_cluster_ids
        }
        memory_digest_texts = {
            "cluster_trajectory_digest_text": render_cluster_trajectory_digest_text(
                cluster_digest=focused_cluster_digest,
                focused_cluster_ids=focused_cluster_ids,
            ),
            "algorithm_trajectory_digest_text": render_algorithm_trajectory_digest_text(
                summaries_by_cluster=algorithm_summaries_by_cluster,
                focused_cluster_ids=focused_cluster_ids,
                window_generations=generation_span(evidence_window),
            ),
            "algorithm_coverage_text": render_algorithm_coverage_text(
                summaries_by_cluster=algorithm_summaries_by_cluster,
                focused_cluster_ids=focused_cluster_ids,
            ),
        }
        memory_failure_context: dict[str, object] = {
            "cluster_assessment_summary": cluster_decision.cluster_assessment_summary,
            "algorithm_assessment_summary": reasoning_plan.algorithm_assessment_summary,
            "parameter_refinement_summary": reasoning_plan.parameter_refinement_summary,
            **memory_digest_texts,
        }
        try:
            memory_record = resolve_generation_memory(
                stage_executor=self._require_stage_executor(),
                state=state,
                common_prompt_vars=common_prompt_vars,
                prior_memories=prior_memories,
                generation=generation,
                gen_dir=gen_dir,
                now=now,
                cluster_assessment_summary=cluster_decision.cluster_assessment_summary,
                algorithm_assessment_summary=reasoning_plan.algorithm_assessment_summary,
                parameter_refinement_summary=reasoning_plan.parameter_refinement_summary,
                **memory_digest_texts,
                nested_algorithm_ids=frozenset(
                    algorithm_id
                    for cluster in cluster_by_id.values()
                    if cluster.nested_selectors
                    for algorithm_id in cluster.algorithm_ids
                ),
                observed_generation=observed_generation,
                generation_best_fitness=observed_generation_best_fitness,
                best_so_far_fitness=_best_fitness(all_evidence),
            )
            memory_stage_dir = stage_dir_for(gen_dir, stage_name="generation_memory")
            if memory_stage_dir is not None:
                write_stage_artifact(
                    memory_stage_dir / "decision.json",
                    write_generation_memory_payload(memory_record),
                )
        except HierarchicalMemoryOutputRejectedError as exc:
            # The actions are already compiled and the memory text is advisory: record
            # the rejection and continue. No decision.json is written, so later
            # generations skip this one and name the gap in their memory header.
            self._record_stage_failure(
                stage_name="generation_memory",
                cluster_id=None,
                exc=exc,
                gen_dir=gen_dir,
                extra_payload={**memory_failure_context, "fatal": False},
            )
            logger.warning(
                "Hierarchical hyperpriors: the generation_memory output for generation "
                "%d was rejected; no continuity record is stored for it and the "
                "generation continues. %s",
                generation,
                exc,
            )
        except Exception as exc:
            self._record_stage_failure(
                stage_name="generation_memory",
                cluster_id=None,
                exc=exc,
                gen_dir=gen_dir,
                extra_payload=memory_failure_context,
            )
            raise

        return register_final_outputs(
            pending_build_requests=self._pending_build_requests,
            state=state,
            generation=generation,
            gen_dir=gen_dir,
            now=now,
            final_surface=final_surface,
            envelope_payload=compiled_preflight.envelope_payload,
        )

    def _build_common_prompt_vars(self, *, state: SearchState) -> dict[str, object]:
        task_context = self._task_feature_service.extract(
            input=TaskFeatureInput(
                state=state,
                dataset_description=(
                    self._llm_runtime_config.dataset_description
                    if self._llm_runtime_config is not None
                    else None
                ),
            )
        )
        elapsed_s = (
            time.monotonic() - self._search_start_time
            if self._search_start_time is not None
            else None
        )
        search_budget_snapshot = SearchBudgetSnapshot(
            max_generations=self._max_generations,
            completed_generations=state.current_generation_number,
            search_timeout_s=self._search_timeout_s,
            elapsed_s=elapsed_s,
        )
        return {
            "problem_family": task_context.get("problem_family", "unknown"),
            "input_type_names": task_context.get("input_type_names", "unknown"),
            "output_type_name": task_context.get("output_type_name", "unknown"),
            "objective_names": task_context.get("objective_names", "unknown"),
            "objective_directions": task_context.get("objective_directions", "unknown"),
            "dataset_num_rows": task_context.get("dataset_num_rows", "unknown"),
            "dataset_description": task_context.get("dataset_description", "unknown"),
            "compute_environment_text": render_compute_environment_text(
                self._compute_env
            ),
            "search_budget_text": render_search_budget_text(search_budget_snapshot),
        }

    def _require_stage_executor(self) -> HierarchicalStageExecutor:
        if self._stage_executor is None:
            raise RuntimeError(
                "Hierarchical Hyperpriors requires a configured stage executor."
            )
        return self._stage_executor

    def _record_stage_failure(
        self,
        *,
        stage_name: str,
        cluster_id: str | None,
        exc: Exception,
        gen_dir: Path | None,
        extra_payload: dict[str, object] | None,
    ) -> None:
        payload: dict[str, object] = {
            "stage": stage_name,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
        if cluster_id is not None:
            payload["cluster_id"] = cluster_id
        if extra_payload is not None:
            payload.update(extra_payload)
        typed_details = getattr(exc, "details", None)
        if isinstance(typed_details, dict) and len(typed_details) > 0:
            payload["details"] = typed_details
        failure_stage_dir = stage_dir_for(
            gen_dir,
            stage_name=stage_name,
            cluster_id=cluster_id,
        )
        write_failure_artifact(
            stage_dir=failure_stage_dir,
            payload=payload,
        )
        self._annotate_stage_failure_exception(
            stage_name=stage_name,
            cluster_id=cluster_id,
            exc=exc,
            failure_stage_dir=failure_stage_dir,
        )

    def _annotate_stage_failure_exception(
        self,
        *,
        stage_name: str,
        cluster_id: str | None,
        exc: Exception,
        failure_stage_dir: Path | None,
    ) -> None:
        details = getattr(exc, "details", None)
        if isinstance(details, dict):
            details.setdefault("stage", stage_name)
            if cluster_id is not None:
                details.setdefault("cluster_id", cluster_id)
            if failure_stage_dir is not None:
                details.setdefault("failure_artifact_dir", str(failure_stage_dir))
        context_fragments = [f"stage={stage_name}"]
        if cluster_id is not None:
            context_fragments.append(f"cluster_id={cluster_id}")
        if isinstance(details, dict):
            provider_profile = details.get("provider_profile")
            if isinstance(provider_profile, str) and provider_profile.strip():
                context_fragments.append(f"provider_profile={provider_profile}")
            unsupported_keyword = details.get("unsupported_keyword")
            if isinstance(unsupported_keyword, str) and unsupported_keyword.strip():
                context_fragments.append(f"unsupported_keyword={unsupported_keyword}")
            content_excerpt = details.get("content_excerpt")
            if isinstance(content_excerpt, str) and content_excerpt.strip():
                excerpt = content_excerpt.strip()
                if len(excerpt) > 200:
                    excerpt = excerpt[:200] + "..."
                context_fragments.append(f"excerpt={excerpt!r}")
            validation_errors = details.get("validation_errors")
            if isinstance(validation_errors, list) and len(validation_errors) > 0:
                first_error = validation_errors[0]
                if isinstance(first_error, dict):
                    message = first_error.get("message")
                    if isinstance(message, str) and message.strip():
                        context_fragments.append(f"validation_error={message.strip()}")
        original_message = str(exc).strip() or type(exc).__name__
        prefix = "Hierarchical stage failure"
        context = ", ".join(context_fragments)
        exc.args = (f"{prefix} ({context}): {original_message}",)


def _preflight_compiled_hierarchical_envelope(
    *,
    envelope_payload: dict[str, object],
    final_surface,
) -> HierarchicalCompiledEnvelopePreflight:
    envelope = load_action_envelope_payload(envelope_payload)
    validation_policy = ActionValidationPolicy(
        partial_acceptance=True,
        repair_attempts=0,
        allow_constraints=False,
    )
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=final_surface,
        policy=validation_policy,
        base_model=None,
    )
    filtered_envelope = ActionEnvelope(
        schema_version=envelope.schema_version,
        run_id=envelope.run_id,
        generation=envelope.generation,
        actions=validation.accepted_actions,
        constraints=validation.accepted_constraints,
        notes=envelope.notes,
    )
    filtering_applied = (
        len(validation.rejected_actions) > 0 or len(validation.rejected_constraints) > 0
    )
    return HierarchicalCompiledEnvelopePreflight(
        envelope_payload=action_envelope_to_payload(filtered_envelope),
        validation_policy=validation_policy,
        filtering_applied=filtering_applied,
    )


def _write_compiled_preflight_artifacts(
    *,
    gen_dir: Path | None,
    now: str,
    proposed_envelope_payload: dict[str, object],
    accepted_envelope_payload: dict[str, object],
    final_surface,
    validation_policy: ActionValidationPolicy,
) -> None:
    preflight_dir = stage_dir_for(gen_dir, stage_name="compiled_preflight")
    if preflight_dir is None:
        return
    proposed_envelope = load_action_envelope_payload(proposed_envelope_payload)
    validation = validate_action_envelope_against_surface(
        envelope=proposed_envelope,
        surface=final_surface,
        policy=validation_policy,
        base_model=None,
    )
    write_stage_artifact(
        preflight_dir / "proposed_action_envelope.json", proposed_envelope_payload
    )
    write_stage_artifact(
        preflight_dir / "accepted_action_envelope.json", accepted_envelope_payload
    )
    write_stage_artifact(
        preflight_dir / "summary.json",
        {
            "filtering_applied": bool(
                len(validation.rejected_actions) > 0
                or len(validation.rejected_constraints) > 0
            ),
            "accepted_actions": len(validation.accepted_actions),
            "rejected_actions": len(validation.rejected_actions),
            "accepted_constraints": len(validation.accepted_constraints),
            "rejected_constraints": len(validation.rejected_constraints),
        },
    )
    validation_report = build_validation_report_payload(
        envelope=proposed_envelope,
        policy=validation_policy,
        result=validation,
        created_at_utc=now,
    )
    write_validated_artifact_json(
        preflight_dir / "validation_report.json",
        payload=validation_report,
        schema_filename="validation_report.schema.json",
    )
