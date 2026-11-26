"""LLM-backed proposer for the Single-Chunk (Tier 1) strategy."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import re
from typing import TYPE_CHECKING, Literal

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.llm.action_surface_utils import (
    normalize_option_label,
    require_categorical_target_family,
)
from hypergoal.optimization.hyperpriors.context.compute_environment import (
    detect_compute_environment,
    render_compute_environment_text,
)
from hypergoal.optimization.hyperpriors.context.prior_effects_summary import (
    render_prior_realized_effects,
)
from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.encodings import (
    EncodedPromptArtifact,
    PromptArtifactPacket,
    encode_prompt_artifact_with_priority,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsConfigError,
    HyperpriorsTemplateEchoError,
)
from hypergoal.optimization.hyperpriors.llm.executor import (
    StructuredOutputExecutor,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import load_schema
from hypergoal.optimization.hyperpriors.llm.types import LLMRequest, LLMResponse
from hypergoal.optimization.hyperpriors.prompts import (
    build_prompted_llm_request,
    load_prompt_bundle,
)
from hypergoal.optimization.hyperpriors.prompts.types import PromptManifest
from hypergoal.optimization.hyperpriors.strategies.single_chunk.context.evidence_pattern_summary import (
    SupportBasis,
    build_evidence_pattern_summary,
    build_pattern_support_counters,
    classify_claim_support as classify_typed_claim_support,
    classify_failed_evidence,
    effective_negative_hits_and_basis,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    algorithms_in_pipeline_evidence,
    build_parameter_evidence_projection,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.context.semantic_bridge import (
    AlgorithmCatalogLookup,
    build_algorithm_catalog_lookup,
    canonicalize_target_for_claim_action_key,
    is_ambiguous_algorithm_target_name,
    resolve_algorithm_target_name,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.context import (
    build_coarse_search_state,
    load_prior_memories,
    render_algorithm_local_cards_text,
    render_coarse_search_state_text,
    render_prior_memories,
)
from hypergoal.optimization.hyperpriors.task_features import (
    TaskFeatureExtractionService,
    TaskFeatureInput,
    normalize_task_feature_value,
)
from hypergoal.optimization.sampling.model import ProbabilityModel

if TYPE_CHECKING:
    from pathlib import Path

    from hypergoal.optimization.search.state import SearchState

_ANALYSIS_SCHEMA_VERSION = "hyperpriors.single_chunk_analysis"
_SINGLE_CHUNK_PROMPT_STRATEGY = "single_chunk"
_SINGLE_CHUNK_ANALYSIS_PROMPT_VERSION = "analysis"
_DEFAULT_MAX_OUTPUT_TOKENS: int | None = None
_DEFAULT_ANALYSIS_CLAIMS_PER_BLOCK = 32
_ANALYSIS_CLAIMS_PER_BLOCK_MAX = 32
_ANALYSIS_TOP_K_POSITIVE = 12
_ANALYSIS_TOP_K_NEGATIVE = 12
_ANALYSIS_MAX_DECISIONS_PER_EVIDENCE = 8
_CATEGORICAL_TRACE_METHODS = {
    "categorical",
    "weighted_choice",
    "weighted_categorical",
}

_TEMPLATE_ECHO_SENTINEL_RE = re.compile(r"<[^>]+>")
_CLAIM_SUPPORTED = "supported"
_CLAIM_CONTRADICTED = "contradicted"
_CLAIM_INCONCLUSIVE = "inconclusive"
_CLAIM_SUPPORT_CLASSES = (
    _CLAIM_SUPPORTED,
    _CLAIM_CONTRADICTED,
    _CLAIM_INCONCLUSIVE,
)
_SEMANTIC_STRENGTHS = frozenset({"weak", "moderate", "strong"})


@dataclass(frozen=True, slots=True)
class EvidenceLineItem:
    polarity: Literal["positive", "negative"]
    generation: int
    source: str
    status: str
    negative_category: Literal["performance", "feasibility", "runtime"] | None
    primary_fitness: float | None
    pipeline_repr: str
    decisions: tuple[str, ...]
    binds: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _CategoricalTargetBinding:
    target: str
    target_family: Literal["parameter", "algorithm_global", "algorithm_edge"]
    n_options: int
    option_idx_by_label: Mapping[str, int]
    label_by_option_idx: Mapping[int, str]


@dataclass(frozen=True, slots=True)
class SingleChunkAnalysisResult:
    request: LLMRequest
    response: LLMResponse
    payload: dict[str, object]
    repair_attempts: int


@dataclass(frozen=True, slots=True)
class ResolvedAnalysisClaim:
    """One analysis claim resolved to a surface-valid target/option pair."""

    claim_bucket: Literal["exploit", "explore"]
    target: str
    option_idx: int
    advice_type: Literal["PreferCategorical", "AvoidCategorical"]
    strength: Literal["weak", "moderate", "strong"]
    confidence: float | None
    rationale: str
    novelty_reason: str | None
    raw_claim: dict[str, object]
    claim_ref: str | None = None
    support_class: Literal["supported", "contradicted", "inconclusive"] = (
        _CLAIM_INCONCLUSIVE
    )
    support_basis: SupportBasis = "none"
    positive_hits: int = 0
    negative_hits: int = 0
    total_hits: int = 0
    performance_negative_hits: int = 0
    feasibility_negative_hits: int = 0
    runtime_negative_hits: int = 0


@dataclass(frozen=True, slots=True)
class AnalysisResolutionResult:
    """Parsed and resolved analysis claims for deterministic action compilation."""

    exploit_claims: tuple[ResolvedAnalysisClaim, ...]
    explore_claims: tuple[ResolvedAnalysisClaim, ...]
    unresolved_claims: tuple[dict[str, object], ...]


class LLMProposer:
    """LLM-backed proposer for Single-Chunk strategy via prompt bundles + executor."""

    def __init__(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
        executor: StructuredOutputExecutor,
        hyperprior_memory_size: int = 5,
        memory_enabled: bool = True,
        max_output_tokens: int | None = _DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = 0.0,
        evaluation_timeout_s: float | None = None,
        evaluation_memory_limit_bytes: int | None = None,
    ) -> None:
        if max_output_tokens is not None and max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be >= 1.")
        if hyperprior_memory_size < 1:
            raise ValueError("hyperprior_memory_size must be >= 1.")
        self._runtime_config = runtime_config
        self._executor = executor
        self._hyperprior_memory_size = int(hyperprior_memory_size)
        self._memory_enabled = bool(memory_enabled)
        self._max_output_tokens = (
            int(max_output_tokens) if max_output_tokens is not None else None
        )
        self._temperature = float(temperature)
        self._compute_env = detect_compute_environment(
            evaluation_timeout_s=evaluation_timeout_s,
            per_pipeline_memory_limit_bytes=evaluation_memory_limit_bytes,
        )
        self._analysis_manifest = load_prompt_bundle(
            strategy=_SINGLE_CHUNK_PROMPT_STRATEGY,
            version=_SINGLE_CHUNK_ANALYSIS_PROMPT_VERSION,
        ).manifest
        self._task_feature_service = TaskFeatureExtractionService.default()

    def build_analysis_request(
        self,
        *,
        surface_index: ActionSurfaceIndex,
        surface_index_payload: dict[str, object],
        base_model: ProbabilityModel,
        evidence: Sequence[PipelineEvidence],
        evidence_window_gens: int,
        run_id: str,
        generation: int,
        task_context: Mapping[str, str],
        gen_dir: "Path | None" = None,
    ) -> LLMRequest:
        evidence_packet = _build_evidence_packet(
            evidence=evidence,
            evidence_window_gens=evidence_window_gens,
            surface_index=surface_index,
        )
        prompt_vars = self._analysis_prompt_vars(
            surface_index=surface_index,
            surface_index_payload=surface_index_payload,
            base_model=base_model,
            evidence_packet=evidence_packet,
            evidence=evidence,
            task_context=task_context,
            gen_dir=gen_dir,
            generation=generation,
        )
        return build_prompted_llm_request(
            strategy=_SINGLE_CHUNK_PROMPT_STRATEGY,
            version=_SINGLE_CHUNK_ANALYSIS_PROMPT_VERSION,
            variables=prompt_vars,
            run_id=run_id,
            generation=int(generation),
            model=self._runtime_config.model,
            max_output_tokens=self._max_output_tokens,
            temperature=self._temperature,
            seed=None,
            timeout_s=self._runtime_config.timeout_s,
            reasoning_effort=self._runtime_config.reasoning_effort,
            metadata={
                "hypergoal_component": "hyperpriors",
                "hyperpriors_strategy": surface_index.strategy,
                "hyperpriors_backend": "llm",
                "single_chunk_stage": "analysis",
                "llm_provider_profile": self._runtime_config.provider_profile,
                **self._response_contract_metadata(stage="analysis"),
                **_evidence_packet_metadata(evidence_packet),
            },
        )

    def build_analysis_task_context(self, *, state: "SearchState") -> dict[str, str]:
        """Build deterministic analysis prompt task-context values from search state."""

        return self._task_feature_service.extract(
            input=TaskFeatureInput(
                state=state,
                dataset_description=self._runtime_config.dataset_description,
            )
        )

    def execute_analysis(self, *, request: LLMRequest) -> SingleChunkAnalysisResult:
        response_schema = load_schema(
            self._analysis_manifest.response_contract.schema_filename
        )
        execution = self._executor.generate(
            request=request, response_schema=response_schema
        )
        _reject_template_echo_analysis_payload(
            payload=execution.response.content_json,
            expected_template=self._analysis_manifest.response_contract.expected_json_output,
            raw_content=execution.response.raw_content,
        )
        return SingleChunkAnalysisResult(
            request=request,
            response=execution.response,
            payload=execution.response.content_json,
            repair_attempts=execution.repair_attempts,
        )

    def annotate_analysis_payload_with_resolved_claims(
        self,
        *,
        surface_index: ActionSurfaceIndex,
        surface_index_payload: dict[str, object],
        analysis_payload: dict[str, object],
        evidence: Sequence[PipelineEvidence],
        evidence_window_gens: int,
    ) -> None:
        """Resolve/annotate analysis claims deterministically against the active surface.

        This mutates `analysis_payload` in-place by adding:
        - `resolved_exploit_claims` / `resolved_explore_claims` (with `option_idx`),
        - `unresolved_claims`,
        - `resolution_summary`.
        """

        evidence_packet = _build_evidence_packet(
            evidence=evidence,
            evidence_window_gens=evidence_window_gens,
            surface_index=surface_index,
        )
        resolution = _resolve_analysis_claims(
            analysis_payload=analysis_payload,
            surface_index_payload=surface_index_payload,
        )
        resolution = _annotate_resolution_with_support_and_refs(
            resolution=resolution,
            surface_index=surface_index,
            evidence_packet=evidence_packet,
            evidence_window=evidence,
            surface_index_payload=surface_index_payload,
        )
        analysis_actions_payload = _build_actions_analysis_payload(
            analysis_payload=analysis_payload,
            resolution=resolution,
            include_option_idx=True,
        )
        analysis_payload.update(analysis_actions_payload)

    def _analysis_prompt_vars(
        self,
        *,
        surface_index: ActionSurfaceIndex,
        surface_index_payload: dict[str, object],
        base_model: ProbabilityModel,
        evidence_packet: Mapping[str, object],
        evidence: Sequence[PipelineEvidence],
        task_context: Mapping[str, str],
        gen_dir: "Path | None" = None,
        generation: int = 0,
    ) -> dict[str, object]:
        prior_realized_effects_text = render_prior_realized_effects(gen_dir, generation)
        budgets = self._encode_prompt_artifact(
            stage="analysis",
            packet=PromptArtifactPacket(
                kind="budgets",
                payload=_build_prompt_budgets_payload(surface_index_payload),
            ),
        )
        evidence_artifact = self._encode_prompt_artifact(
            stage="analysis",
            packet=PromptArtifactPacket(
                kind="evidence",
                payload=_build_evidence_encoding_payload(evidence_packet),
            ),
        )
        evidence_pattern_summary = build_evidence_pattern_summary(
            evidence_packet=evidence_packet
        )
        coarse_state = build_coarse_search_state(
            evidence_window=evidence,
            generation=generation,
            surface=surface_index,
        )
        if gen_dir is None or not self._memory_enabled:
            prior_memories_text = "No prior continuity records."
        else:
            prior_memories_text = render_prior_memories(
                load_prior_memories(
                    artifacts_root=gen_dir.parent.parent,
                    generation=generation,
                    limit=self._hyperprior_memory_size,
                ),
                current_generation=generation,
            )
        return {
            "response_schema_name": self._analysis_manifest.response_contract.schema_id,
            "analysis_claims_per_block": str(
                _resolve_analysis_claims_per_block(
                    surface_index_payload=surface_index_payload
                )
            ),
            "generation_number": str(generation),
            "problem_family": normalize_task_feature_value(
                task_context.get("problem_family")
            ),
            "input_type_names": normalize_task_feature_value(
                task_context.get("input_type_names")
            ),
            "output_type_name": normalize_task_feature_value(
                task_context.get("output_type_name")
            ),
            "objective_names": normalize_task_feature_value(
                task_context.get("objective_names")
            ),
            "objective_directions": normalize_task_feature_value(
                task_context.get("objective_directions")
            ),
            "dataset_num_rows": normalize_task_feature_value(
                task_context.get("dataset_num_rows")
            ),
            "dataset_description": normalize_task_feature_value(
                task_context.get("dataset_description")
            ),
            "coarse_search_state_text": render_coarse_search_state_text(coarse_state),
            "prior_memories_text": prior_memories_text,
            "evidence_pattern_summary": normalize_task_feature_value(
                evidence_pattern_summary
            ),
            "compute_environment_text": render_compute_environment_text(
                self._compute_env
            ),
            "algorithm_local_cards_text": render_algorithm_local_cards_text(
                surface=surface_index,
                base_model=base_model,
                evidence_window=evidence,
                prior_realized_effects_text=prior_realized_effects_text,
            ),
            "budgets_format": budgets.format_id,
            "budgets_encoded": budgets.text,
            "evidence_format": evidence_artifact.format_id,
            "evidence_encoded": evidence_artifact.text,
        }

    def _encode_prompt_artifact(
        self,
        *,
        stage: Literal["analysis"],
        packet: PromptArtifactPacket,
    ) -> EncodedPromptArtifact:
        manifest = self._prompt_manifest_for_stage(stage)
        manifest_encoders = manifest.compatible_encoders(artifact_kind=packet.kind)
        if len(manifest_encoders) == 0:
            raise HyperpriorsConfigError(
                "Prompt manifest is missing encoder compatibility for artifact.",
                details={
                    "prompt_stage": stage,
                    "prompt_version": manifest.version,
                    "artifact_kind": packet.kind,
                },
            )
        configured = tuple(self._runtime_config.prompt_encodings)
        selected = tuple(name for name in configured if name in manifest_encoders)
        if len(selected) == 0:
            raise HyperpriorsConfigError(
                "No overlap between configured prompt encoders and prompt "
                "artifact compatibility.",
                details={
                    "prompt_stage": stage,
                    "prompt_version": manifest.version,
                    "artifact_kind": packet.kind,
                    "configured_encoders": list(configured),
                    "prompt_compatible_encoders": list(manifest_encoders),
                },
            )
        return encode_prompt_artifact_with_priority(
            packet=packet, preferred_encoders=selected
        )

    def _prompt_manifest_for_stage(self, stage: Literal["analysis"]) -> PromptManifest:
        _ = stage
        return self._analysis_manifest

    def _response_contract_metadata(
        self, *, stage: Literal["analysis"]
    ) -> dict[str, str]:
        manifest = self._prompt_manifest_for_stage(stage)
        if self._runtime_config.require_structured_outputs:
            if self._runtime_config.require_json_schema:
                response_mode = "json_schema_strict"
            else:
                response_mode = "json_object"
        else:
            response_mode = "none"
        return {
            "response_format_mode": response_mode,
            "response_schema_id": manifest.response_contract.schema_id,
            "response_schema_filename": manifest.response_contract.schema_filename,
            "response_json_only": str(manifest.response_contract.json_only).lower(),
        }


def _build_evidence_packet(
    *,
    evidence: Sequence[PipelineEvidence],
    evidence_window_gens: int,
    surface_index: ActionSurfaceIndex,
) -> dict[str, object]:
    target_bindings = _categorical_target_bindings(surface_index)
    performance_negative_threshold = _performance_negative_threshold(evidence)

    all_items: list[tuple[PipelineEvidence, EvidenceLineItem]] = []
    for ev in evidence:
        polarity, negative_category = _classify_evidence_direction(
            evidence=ev,
            performance_negative_threshold=performance_negative_threshold,
        )
        all_items.append(
            (
                ev,
                _to_evidence_line_item(
                    evidence=ev,
                    polarity=polarity,
                    negative_category=negative_category,
                    target_bindings=target_bindings,
                ),
            )
        )

    positive_sorted = sorted(
        (entry for entry in all_items if entry[1].polarity == "positive"),
        key=lambda entry: _positive_rank_key(entry[0]),
    )
    negative_sorted = sorted(
        (entry for entry in all_items if entry[1].polarity == "negative"),
        key=lambda entry: _negative_rank_key(
            evidence=entry[0],
            negative_category=entry[1].negative_category,
        ),
    )

    items = [item for _, item in positive_sorted[:_ANALYSIS_TOP_K_POSITIVE]] + [
        item for _, item in negative_sorted[:_ANALYSIS_TOP_K_NEGATIVE]
    ]

    dropped_non_bindable = 0
    dropped_out_of_range = 0
    for ev in evidence:
        trace = ev.sampler_trace
        if not trace:
            continue
        idx = 0
        while True:
            prefix = f"{idx:04d}"
            method = trace.get(f"{prefix}.method")
            if method is None:
                break
            if method in _CATEGORICAL_TRACE_METHODS:
                handle = trace.get(f"{prefix}.handle")
                value = trace.get(f"{prefix}.value")
                if isinstance(handle, str):
                    resolved = _resolve_trace_decision(
                        trace_handle=handle,
                        trace_value=value,
                        trace_label=trace.get(f"{prefix}.label"),
                        target_bindings=target_bindings,
                    )
                    if resolved is None:
                        dropped_non_bindable += 1
                    elif (
                        resolved.option_idx < 0
                        or resolved.option_idx >= resolved.binding.n_options
                    ):
                        dropped_out_of_range += 1
            idx += 1

    return {
        "schema_version": "hyperpriors.evidence_packet.v1",
        "window_gens": int(evidence_window_gens),
        "n_input_evidence": int(len(evidence)),
        "n_items": int(len(items)),
        "performance_negative_threshold": performance_negative_threshold,
        "dropped_out_of_surface_targets": int(dropped_non_bindable),
        "dropped_out_of_range_options": int(dropped_out_of_range),
        "items": tuple(items),
        "decision_support": _build_decision_support_rows(
            items=tuple(item for _, item in all_items),
            target_bindings=target_bindings,
        ),
    }


def _classify_evidence_direction(
    *,
    evidence: PipelineEvidence,
    performance_negative_threshold: float | None,
) -> tuple[
    Literal["positive", "negative"],
    Literal["performance", "feasibility", "runtime"] | None,
]:
    if evidence.is_success:
        if _is_performance_negative_success(
            evidence=evidence,
            performance_negative_threshold=performance_negative_threshold,
        ):
            return "negative", "performance"
        return "positive", None
    return (
        "negative",
        classify_failed_evidence(
            status=evidence.status,
            error_type=evidence.error_type,
            error_message=evidence.error_message,
        ),
    )


def _performance_negative_threshold(
    evidence: Sequence[PipelineEvidence],
) -> float | None:
    scores = sorted(
        score
        for score in (_fitness0(item) for item in evidence if item.is_success)
        if score is not None
    )
    if len(scores) < 4:
        return None
    mid = len(scores) // 2
    if len(scores) % 2 == 1:
        median = float(scores[mid])
    else:
        median = (float(scores[mid - 1]) + float(scores[mid])) / 2.0
    best = float(scores[-1])
    if not math.isfinite(median) or best <= median:
        return None
    return median


def _is_performance_negative_success(
    *,
    evidence: PipelineEvidence,
    performance_negative_threshold: float | None,
) -> bool:
    if performance_negative_threshold is None:
        return False
    fitness0 = _fitness0(evidence)
    if fitness0 is None:
        return False
    return fitness0 < float(performance_negative_threshold)


def _resolve_analysis_claims_per_block(
    *, surface_index_payload: Mapping[str, object]
) -> int:
    budgets = surface_index_payload.get("budgets")
    if not isinstance(budgets, Mapping):
        return _DEFAULT_ANALYSIS_CLAIMS_PER_BLOCK
    max_actions = budgets.get("max_actions")
    if not isinstance(max_actions, int):
        return _DEFAULT_ANALYSIS_CLAIMS_PER_BLOCK
    if max_actions <= 0:
        return _DEFAULT_ANALYSIS_CLAIMS_PER_BLOCK
    return max(2, min(_ANALYSIS_CLAIMS_PER_BLOCK_MAX, max_actions))


def _evidence_packet_metadata(evidence_packet: Mapping[str, object]) -> dict[str, str]:
    return {
        "evidence_window_gens": str(evidence_packet.get("window_gens", 0)),
        "evidence_items": str(evidence_packet.get("n_items", 0)),
        "evidence_dropped_out_of_surface": str(
            evidence_packet.get("dropped_out_of_surface_targets", 0)
        ),
        "evidence_dropped_out_of_range": str(
            evidence_packet.get("dropped_out_of_range_options", 0)
        ),
    }


def _analysis_payload_metadata(
    analysis_payload: Mapping[str, object],
) -> dict[str, str]:
    exploit_claims = analysis_payload.get("exploit_claims")
    explore_claims = analysis_payload.get("explore_claims")
    exploit_claims_count = (
        len(exploit_claims) if isinstance(exploit_claims, list) else 0
    )
    explore_claims_count = (
        len(explore_claims) if isinstance(explore_claims, list) else 0
    )
    exploit_resolved = analysis_payload.get("resolved_exploit_claims")
    explore_resolved = analysis_payload.get("resolved_explore_claims")
    exploit_count = len(exploit_resolved) if isinstance(exploit_resolved, list) else 0
    explore_count = len(explore_resolved) if isinstance(explore_resolved, list) else 0
    unresolved = analysis_payload.get("unresolved_claims")
    unresolved_count = len(unresolved) if isinstance(unresolved, list) else 0
    support_counts = _resolved_claim_support_counts(analysis_payload)
    return {
        "analysis_claims_exploit": str(exploit_count),
        "analysis_claims_explore": str(explore_count),
        "analysis_claims_total": str(exploit_count + explore_count),
        "analysis_claim_objects_exploit": str(exploit_claims_count),
        "analysis_claim_objects_explore": str(explore_claims_count),
        "analysis_claims_unresolved": str(unresolved_count),
        "analysis_claims_supported": str(support_counts[_CLAIM_SUPPORTED]),
        "analysis_claims_contradicted": str(support_counts[_CLAIM_CONTRADICTED]),
        "analysis_claims_inconclusive": str(support_counts[_CLAIM_INCONCLUSIVE]),
    }


def _to_evidence_line_item(
    *,
    evidence: PipelineEvidence,
    polarity: Literal["positive", "negative"],
    negative_category: Literal["performance", "feasibility", "runtime"] | None,
    target_bindings: Mapping[str, _CategoricalTargetBinding],
) -> EvidenceLineItem:
    algorithm_global_decisions, algorithm_binds = _extract_algorithm_global_decisions(
        pipeline_json=evidence.pipeline_json,
        target_bindings=target_bindings,
    )
    return EvidenceLineItem(
        polarity=polarity,
        generation=int(evidence.generation),
        source=str(evidence.source),
        status=str(evidence.status),
        negative_category=negative_category,
        primary_fitness=_fitness0(evidence),
        pipeline_repr=str(evidence.pipeline_repr),
        decisions=tuple(algorithm_global_decisions[:_ANALYSIS_MAX_DECISIONS_PER_EVIDENCE]),
        binds=tuple(algorithm_binds),
    )


def _categorical_target_bindings(
    surface_index: ActionSurfaceIndex,
) -> dict[str, _CategoricalTargetBinding]:
    bindings: dict[str, _CategoricalTargetBinding] = {}
    for target in surface_index.targets:
        if not isinstance(target, CategoricalTarget):
            continue
        option_idx_by_label: dict[str, int] = {}
        label_by_option_idx: dict[int, str] = {}
        for option in target.option_catalog:
            norm = normalize_option_label(option.label)
            # Keep first-writer deterministic semantics; duplicate labels are
            # validated/rejected upstream in action-surface processing.
            option_idx_by_label.setdefault(norm, int(option.option_idx))
            if isinstance(option.label, str) and option.label:
                label_by_option_idx.setdefault(int(option.option_idx), option.label)
        bindings[target.target] = _CategoricalTargetBinding(
            target=target.target,
            target_family=target.target_family,
            n_options=int(target.n_options),
            option_idx_by_label=option_idx_by_label,
            label_by_option_idx=label_by_option_idx,
        )
    return bindings


def _extract_bound_decisions(
    *,
    evidence: PipelineEvidence,
    target_bindings: Mapping[str, _CategoricalTargetBinding],
    max_decisions: int,
) -> list[str]:
    trace = evidence.sampler_trace
    if not trace:
        return []
    decisions: list[str] = []
    idx = 0
    while True:
        prefix = f"{idx:04d}"
        method = trace.get(f"{prefix}.method")
        if method is None:
            break
        if method in _CATEGORICAL_TRACE_METHODS:
            handle = trace.get(f"{prefix}.handle")
            value = trace.get(f"{prefix}.value")
            if isinstance(handle, str):
                resolved = _resolve_trace_decision(
                    trace_handle=handle,
                    trace_value=value,
                    trace_label=trace.get(f"{prefix}.label"),
                    target_bindings=target_bindings,
                )
                if (
                    resolved is not None
                    and 0 <= resolved.option_idx < resolved.binding.n_options
                    and resolved.binding.target_family == "parameter"
                ):
                    decisions.append(f"{resolved.target}={resolved.option_idx}")
                    if len(decisions) >= max_decisions:
                        break
        idx += 1
    return decisions


def _extract_algorithm_global_decisions(
    *,
    pipeline_json: Mapping[str, object],
    target_bindings: Mapping[str, _CategoricalTargetBinding],
    max_unique: int = 6,
) -> tuple[list[str], list[str]]:
    """Derive algorithm-global decisions from pipeline snapshots.

    Tier-1 sampler traces may omit algorithm decisions, but pipeline snapshots always contain
    a deterministic algorithm list. We bind those algorithm names against the global algorithm
    catalog when available.
    """

    global_binding = target_bindings.get("__ALGORITHM_GLOBAL__")
    if global_binding is None or global_binding.target_family != "algorithm_global":
        return [], []

    raw_algorithms = pipeline_json.get("algorithms")
    if not isinstance(raw_algorithms, list) or not raw_algorithms:
        return [], []

    option_idxs: set[int] = set()
    for entry in raw_algorithms:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            continue
        normalized = normalize_option_label(name)
        option_idx = global_binding.option_idx_by_label.get(normalized)
        if not isinstance(option_idx, int):
            continue
        option_idxs.add(int(option_idx))

    ordered = sorted(option_idxs)[: max(0, int(max_unique))]
    decisions: list[str] = []
    binds: list[str] = []
    for option_idx in ordered:
        decisions.append(f"__ALGORITHM_GLOBAL__={option_idx}")
        label = global_binding.label_by_option_idx.get(option_idx)
        if isinstance(label, str) and label:
            binds.append(f"ALG|{label}")
    return decisions, binds


def _binds_from_parameter_decisions(
    *,
    decisions: Sequence[str],
    target_bindings: Mapping[str, _CategoricalTargetBinding],
) -> list[str]:
    binds: list[str] = []
    for entry in decisions:
        split = _split_decision_entry(entry)
        if split is None:
            continue
        target, option_idx = split
        binding = target_bindings.get(target)
        if binding is None or binding.target_family != "parameter":
            continue
        label = binding.label_by_option_idx.get(int(option_idx))
        if not isinstance(label, str) or not label:
            continue
        binds.append(
            f"TGT|{json.dumps(target, ensure_ascii=True, separators=(',', ':'))}|"
            f"{json.dumps(label, ensure_ascii=True, separators=(',', ':'))}"
        )
    return binds


@dataclass(frozen=True, slots=True)
class _ResolvedTraceDecision:
    target: str
    option_idx: int
    binding: _CategoricalTargetBinding


def _resolve_trace_decision(
    *,
    trace_handle: str,
    trace_value: object,
    trace_label: object,
    target_bindings: Mapping[str, _CategoricalTargetBinding],
) -> _ResolvedTraceDecision | None:
    binding = target_bindings.get(trace_handle)
    target = trace_handle

    if binding is None and trace_handle.startswith("STRUCT.NEXT|"):
        prev_target = trace_handle.split("|", 1)[1]
        candidate = target_bindings.get(prev_target)
        if candidate is not None and candidate.target_family == "algorithm_edge":
            binding = candidate
            target = prev_target

    if binding is None:
        return None

    if binding.target_family == "algorithm_edge":
        if not isinstance(trace_label, str):
            return None
        option_idx = binding.option_idx_by_label.get(
            normalize_option_label(trace_label)
        )
        if not isinstance(option_idx, int):
            return None
        return _ResolvedTraceDecision(
            target=target,
            option_idx=option_idx,
            binding=binding,
        )

    if not isinstance(trace_value, int) or isinstance(trace_value, bool):
        return None

    return _ResolvedTraceDecision(
        target=target,
        option_idx=int(trace_value),
        binding=binding,
    )


def _positive_rank_key(evidence: PipelineEvidence) -> tuple[float, int, int, str, str]:
    fitness0 = _fitness0(evidence)
    sortable_fitness = fitness0 if fitness0 is not None else float("-inf")
    return (
        -sortable_fitness,
        -int(evidence.generation),
        -_normalized_evaluation_seq(evidence),
        str(evidence.pipeline_hash),
        str(evidence.evaluation_id),
    )


def _negative_rank_key(
    *,
    evidence: PipelineEvidence,
    negative_category: Literal["performance", "feasibility", "runtime"] | None,
) -> tuple[int, float, int, int, str, str, str]:
    category_rank = {
        "performance": 0,
        "feasibility": 1,
        "runtime": 2,
        None: 3,
    }[negative_category]
    performance_order = _fitness0(evidence)
    if performance_order is None:
        performance_order = float("inf")
    return (
        category_rank,
        float(performance_order),
        -int(evidence.generation),
        -_normalized_evaluation_seq(evidence),
        str(evidence.status),
        str(evidence.pipeline_hash),
        str(evidence.evaluation_id),
    )


def _build_decision_support_rows(
    *,
    items: Sequence[EvidenceLineItem],
    target_bindings: Mapping[str, _CategoricalTargetBinding],
) -> tuple[dict[str, object], ...]:
    counts: dict[tuple[str, int], dict[str, object]] = {}
    for item in items:
        for decision in item.decisions:
            split = _split_decision_entry(decision)
            if split is None:
                continue
            target, option_idx = split
            binding = target_bindings.get(target)
            if binding is None:
                continue
            canonical_target, pattern_text = _decision_pattern_identity(
                target=target,
                option_idx=option_idx,
                binding=binding,
            )
            key = (canonical_target, option_idx)
            row = counts.setdefault(
                key,
                {
                    "target": canonical_target,
                    "option_idx": int(option_idx),
                    "pattern_text": pattern_text,
                    "positive_hits": 0,
                    "performance_negative_hits": 0,
                    "feasibility_negative_hits": 0,
                    "runtime_negative_hits": 0,
                },
            )
            if item.polarity == "positive":
                row["positive_hits"] = int(row["positive_hits"]) + 1
            elif item.negative_category == "performance":
                row["performance_negative_hits"] = (
                    int(row["performance_negative_hits"]) + 1
                )
            elif item.negative_category == "feasibility":
                row["feasibility_negative_hits"] = (
                    int(row["feasibility_negative_hits"]) + 1
                )
            else:
                row["runtime_negative_hits"] = int(row["runtime_negative_hits"]) + 1

    return tuple(
        counts[key]
        for key in sorted(
            counts,
            key=lambda item: (
                -(
                    int(counts[item]["positive_hits"])
                    + int(counts[item]["performance_negative_hits"])
                    + int(counts[item]["feasibility_negative_hits"])
                    + int(counts[item]["runtime_negative_hits"])
                ),
                str(counts[item]["pattern_text"]),
            ),
        )
    )


def _decision_pattern_identity(
    *,
    target: str,
    option_idx: int,
    binding: _CategoricalTargetBinding,
) -> tuple[str, str]:
    if binding.target_family == "algorithm_global":
        label = binding.label_by_option_idx.get(option_idx)
        canonical_target = (
            label if isinstance(label, str) and len(label) > 0 else binding.target
        )
        return canonical_target, canonical_target
    option_label = binding.label_by_option_idx.get(option_idx)
    if isinstance(option_label, str) and option_label:
        return binding.target, f"{binding.target}={option_label}"
    return binding.target, f"{binding.target}={int(option_idx)}"


def _normalized_evaluation_seq(evidence: PipelineEvidence) -> int:
    seq = evidence.evaluation_seq
    if isinstance(seq, int):
        return int(seq)
    return -1


def _fitness0(evidence: PipelineEvidence) -> float | None:
    fitness = evidence.fitness
    if fitness is None or len(fitness) == 0:
        return None
    value = float(fitness[0])
    if not math.isfinite(value):
        return None
    return value


def _build_action_surface_encoding_payload(
    *,
    surface_index_payload: Mapping[str, object],
    base_model: ProbabilityModel,
) -> dict[str, object]:
    targets_value = surface_index_payload.get("targets")
    if not isinstance(targets_value, list):
        return {"chunk_id": "tier1.global", "targets": []}

    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_index_payload,
        context="_build_action_surface_encoding_payload",
    )
    encoded_targets: list[dict[str, object]] = []

    for target_spec in targets_value:
        if not isinstance(target_spec, dict):
            continue
        if target_spec.get("kind") != "categorical":
            continue
        target_name = target_spec.get("target")
        option_catalog_value = target_spec.get("option_catalog")
        if not isinstance(target_name, str) or not isinstance(
            option_catalog_value, list
        ):
            continue
        target_family = require_categorical_target_family(
            target_spec=target_spec,
            context="_build_action_surface_encoding_payload",
        )
        labels: list[str] = []
        normalized_labels: set[str] = set()
        for option in option_catalog_value:
            if not isinstance(option, dict):
                labels = []
                break
            label_value = option.get("label")
            if label_value is not None and not isinstance(label_value, str):
                labels = []
                break
            normalized = normalize_option_label(label_value)
            if normalized in normalized_labels:
                raise HyperpriorsConfigError(
                    "Action surface contains duplicate option labels for one target "
                    "after normalization.",
                    details={
                        "target": target_name,
                        "option_label": (
                            label_value if label_value is not None else "None"
                        ),
                    },
                )
            normalized_labels.add(normalized)
            labels.append("None" if label_value is None else label_value)
        if len(labels) == 0:
            continue

        option_weights = _resolve_option_weights_for_prompt_encoding(
            target=target_name,
            target_family=target_family,
            labels=labels,
            base_model=base_model,
            algorithm_lookup=algorithm_lookup,
        )
        encoded_options = [
            {"label": label, "weight": float(weight)}
            for label, weight in zip(labels, option_weights, strict=True)
        ]
        encoded_targets.append(
            {
                "target": target_name,
                "target_family": target_family,
                "options": encoded_options,
            }
        )

    return {
        "chunk_id": "tier1.global",
        "targets": encoded_targets,
    }


def _resolve_option_weights_for_prompt_encoding(
    *,
    target: str,
    target_family: Literal["parameter", "algorithm_global", "algorithm_edge"],
    labels: Sequence[str],
    base_model: ProbabilityModel,
    algorithm_lookup: AlgorithmCatalogLookup,
) -> tuple[float, ...]:
    if target_family == "algorithm_global":
        out: list[float] = []
        for label in labels:
            resolved = resolve_algorithm_target_name(
                target_name=label, lookup=algorithm_lookup
            )
            # Keep deterministic defaults when lookup cannot resolve this label.
            if resolved is None:
                out.append(1.0)
                continue
            _, canonical_label = resolved
            weight = base_model.get_pipe_node_weight(canonical_label)
            out.append(1.0 if weight is None else float(weight))
        return tuple(out)

    n_options = len(labels)
    categorical = base_model.get_categorical(target, n_options=n_options)
    if categorical is None:
        return tuple(1.0 for _ in labels)
    return tuple(float(weight) for weight in categorical)


def _build_prompt_budgets_payload(
    surface_index_payload: Mapping[str, object],
) -> dict[str, object]:
    budgets = surface_index_payload.get("budgets")
    if not isinstance(budgets, Mapping):
        return {}

    payload: dict[str, object] = {}
    max_actions = budgets.get("max_actions")
    strength_levels = budgets.get("strength_levels")
    if isinstance(max_actions, int):
        payload["max_actions"] = int(max_actions)
    if isinstance(strength_levels, Sequence) and all(
        isinstance(level, str) for level in strength_levels
    ):
        payload["strength_levels"] = list(strength_levels)
    return payload


def _build_evidence_encoding_payload(
    evidence_packet: Mapping[str, object],
) -> dict[str, object]:
    raw_items = evidence_packet.get("items")
    items: list[dict[str, object]] = []
    if isinstance(raw_items, Sequence):
        for item in raw_items:
            if not isinstance(item, EvidenceLineItem):
                continue
            items.append(
                {
                    "polarity": item.polarity,
                    "generation": item.generation,
                    "source": item.source,
                    "status": item.status,
                    "negative_category": item.negative_category,
                    "fitness0": item.primary_fitness,
                    "pipeline_repr": item.pipeline_repr,
                    "binds": list(item.binds),
                }
            )
    return {
        "schema_version": str(evidence_packet.get("schema_version", "")),
        "window_gens": int(evidence_packet.get("window_gens", 0)),
        "n_input_evidence": int(evidence_packet.get("n_input_evidence", 0)),
        "n_items": int(evidence_packet.get("n_items", len(items))),
        "performance_negative_threshold": evidence_packet.get(
            "performance_negative_threshold"
        ),
        "dropped_out_of_surface_targets": int(
            evidence_packet.get("dropped_out_of_surface_targets", 0)
        ),
        "dropped_out_of_range_options": int(
            evidence_packet.get("dropped_out_of_range_options", 0)
        ),
        "items": items,
    }


def _build_actions_analysis_payload(
    *,
    analysis_payload: Mapping[str, object],
    resolution: AnalysisResolutionResult,
    include_option_idx: bool,
) -> dict[str, object]:
    exploit_claims = analysis_payload.get("exploit_claims")
    explore_claims = analysis_payload.get("explore_claims")
    payload: dict[str, object] = {
        "schema_version": _ANALYSIS_SCHEMA_VERSION,
        "exploit_claims": (
            [item for item in exploit_claims if isinstance(item, dict)]
            if isinstance(exploit_claims, list)
            else []
        ),
        "explore_claims": (
            [item for item in explore_claims if isinstance(item, dict)]
            if isinstance(explore_claims, list)
            else []
        ),
        "resolved_exploit_claims": [
            _resolved_claim_to_payload(claim, include_option_idx=include_option_idx)
            for claim in resolution.exploit_claims
        ],
        "resolved_explore_claims": [
            _resolved_claim_to_payload(claim, include_option_idx=include_option_idx)
            for claim in resolution.explore_claims
        ],
        "unresolved_claims": [dict(item) for item in resolution.unresolved_claims],
    }
    payload["resolution_summary"] = {
        "exploit_total": len(resolution.exploit_claims),
        "explore_total": len(resolution.explore_claims),
        "resolved_total": len(resolution.exploit_claims)
        + len(resolution.explore_claims),
        "unresolved_total": len(resolution.unresolved_claims),
        "supported_total": (
            sum(
                1
                for claim in (
                    *resolution.exploit_claims,
                    *resolution.explore_claims,
                )
                if claim.support_class == _CLAIM_SUPPORTED
            )
        ),
        "contradicted_total": (
            sum(
                1
                for claim in (
                    *resolution.exploit_claims,
                    *resolution.explore_claims,
                )
                if claim.support_class == _CLAIM_CONTRADICTED
            )
        ),
        "inconclusive_total": (
            sum(
                1
                for claim in (
                    *resolution.exploit_claims,
                    *resolution.explore_claims,
                )
                if claim.support_class == _CLAIM_INCONCLUSIVE
            )
        ),
    }
    return payload


def _resolved_claim_to_payload(
    claim: ResolvedAnalysisClaim, *, include_option_idx: bool
) -> dict[str, object]:
    option_label = claim.raw_claim.get("option_label")
    payload: dict[str, object] = {
        "bucket": claim.claim_bucket,
        "target": claim.target,
        "option_label": option_label if isinstance(option_label, str) else None,
        "advice": {"type": claim.advice_type},
        "strength": claim.strength,
        "confidence": claim.confidence,
        "rationale": claim.rationale,
        "novelty_reason": claim.novelty_reason,
        "claim_ref": claim.claim_ref,
        "support_class": claim.support_class,
        "support_basis": claim.support_basis,
        "positive_hits": int(claim.positive_hits),
        "negative_hits": int(claim.negative_hits),
        "total_hits": int(claim.total_hits),
        "performance_negative_hits": int(claim.performance_negative_hits),
        "feasibility_negative_hits": int(claim.feasibility_negative_hits),
        "runtime_negative_hits": int(claim.runtime_negative_hits),
        "raw_claim": dict(claim.raw_claim),
    }
    if include_option_idx:
        payload["option_idx"] = claim.option_idx
    return payload


def _annotate_resolution_with_support_and_refs(
    *,
    resolution: AnalysisResolutionResult,
    surface_index: ActionSurfaceIndex,
    evidence_packet: Mapping[str, object],
    evidence_window: Sequence[PipelineEvidence],
    surface_index_payload: Mapping[str, object],
) -> AnalysisResolutionResult:
    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_index_payload,
        context="_annotate_resolution_with_support_and_refs",
    )
    counters = _build_evidence_decision_hit_counters(evidence_packet=evidence_packet)
    exploit_refs = _build_bucket_claim_ref_lookup(
        claims=resolution.exploit_claims,
        prefix="EXP",
    )
    explore_refs = _build_bucket_claim_ref_lookup(
        claims=resolution.explore_claims,
        prefix="EXR",
    )
    local_observation_counts = _build_local_observation_counts(
        surface_index=surface_index,
        surface_index_payload=surface_index_payload,
        evidence_window=evidence_window,
    )
    updated_exploit = tuple(
        _apply_categorical_strength_gate(
            _annotate_one_claim(
                claim=claim,
                claim_ref=exploit_refs[(claim.target, claim.option_idx)],
                counters=counters,
                algorithm_lookup=algorithm_lookup,
            ),
            local_observation_count=_local_observation_count_for_categorical_claim(
                claim=claim,
                local_observation_counts=local_observation_counts,
            ),
        )
        for claim in resolution.exploit_claims
    )
    updated_explore = tuple(
        _apply_categorical_strength_gate(
            _annotate_one_claim(
                claim=claim,
                claim_ref=explore_refs[(claim.target, claim.option_idx)],
                counters=counters,
                algorithm_lookup=algorithm_lookup,
            ),
            local_observation_count=_local_observation_count_for_categorical_claim(
                claim=claim,
                local_observation_counts=local_observation_counts,
            ),
        )
        for claim in resolution.explore_claims
    )
    return AnalysisResolutionResult(
        exploit_claims=updated_exploit,
        explore_claims=updated_explore,
        unresolved_claims=resolution.unresolved_claims,
    )


def _annotate_one_claim(
    *,
    claim: ResolvedAnalysisClaim,
    claim_ref: str,
    counters: Mapping[str, Counter[tuple[str, int]]],
    algorithm_lookup: AlgorithmCatalogLookup,
) -> ResolvedAnalysisClaim:
    canonical_target = canonicalize_target_for_claim_action_key(
        target=claim.target,
        lookup=algorithm_lookup,
    )
    key = (canonical_target, claim.option_idx)
    positive = int(counters["positive"].get(key, 0))
    performance_negative = int(counters["performance_negative"].get(key, 0))
    feasibility_negative = int(counters["feasibility_negative"].get(key, 0))
    runtime_negative = int(counters["runtime_negative"].get(key, 0))
    negative, _ = effective_negative_hits_and_basis(
        performance_negative_hits=performance_negative,
        feasibility_negative_hits=feasibility_negative,
        runtime_negative_hits=runtime_negative,
    )
    total = positive + negative
    support_class, support_basis = _classify_claim_support(
        advice_type=claim.advice_type,
        positive_hits=positive,
        performance_negative_hits=performance_negative,
        feasibility_negative_hits=feasibility_negative,
        runtime_negative_hits=runtime_negative,
    )
    return replace(
        claim,
        claim_ref=claim_ref,
        support_class=support_class,
        support_basis=support_basis,
        positive_hits=positive,
        negative_hits=negative,
        total_hits=total,
        performance_negative_hits=performance_negative,
        feasibility_negative_hits=feasibility_negative,
        runtime_negative_hits=runtime_negative,
    )


def _apply_categorical_strength_gate(
    claim: ResolvedAnalysisClaim, *, local_observation_count: int
) -> ResolvedAnalysisClaim:
    strength = claim.strength
    if strength == "strong" and local_observation_count < 8:
        strength = "moderate"
    return replace(claim, strength=strength)

def _build_bucket_claim_ref_lookup(
    *,
    claims: Sequence[ResolvedAnalysisClaim],
    prefix: str,
) -> dict[tuple[str, int], str]:
    ordered = sorted(
        claims,
        key=lambda claim: (
            -(claim.confidence if claim.confidence is not None else -1.0),
            claim.target,
            claim.option_idx,
        ),
    )
    claim_ref_by_key: dict[tuple[str, int], str] = {}
    for idx, claim in enumerate(ordered, start=1):
        claim_ref_by_key[(claim.target, claim.option_idx)] = f"{prefix}-{idx:02d}"
    return claim_ref_by_key

def _local_observation_count_for_categorical_claim(
    *,
    claim: ResolvedAnalysisClaim,
    local_observation_counts: Mapping[str, int],
) -> int:
    return int(local_observation_counts.get(claim.target, claim.total_hits))


def _build_local_observation_counts(
    *,
    surface_index: ActionSurfaceIndex,
    surface_index_payload: Mapping[str, object],
    evidence_window: Sequence[PipelineEvidence],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    owner_algorithms = _eligible_owner_algorithms(surface_index)
    if owner_algorithms:
        projection = build_parameter_evidence_projection(
            evidence_window=tuple(evidence_window),
            surface=surface_index,
            eligible_algorithm_ids=owner_algorithms,
        )
        target_counts_value = projection.get("target_counts")
        if isinstance(target_counts_value, Mapping):
            for target, count in target_counts_value.items():
                if isinstance(target, str) and isinstance(count, int):
                    counts[target] = int(count)
    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_index_payload,
        context="_build_local_observation_counts",
    )
    algorithm_counts = Counter[str]()
    canonical_names = set(algorithm_lookup.canonical_name_by_option_idx.values())
    for item in evidence_window:
        present_algorithms = {
            algorithm_name
            for algorithm_name in algorithms_in_pipeline_evidence(item)
            if algorithm_name in canonical_names
        }
        for algorithm_name in present_algorithms:
            algorithm_counts[algorithm_name] += 1
    counts.update({target: int(count) for target, count in algorithm_counts.items()})
    return counts


def _eligible_owner_algorithms(surface_index: ActionSurfaceIndex) -> tuple[str, ...]:
    owners = {
        target.target.split("_", maxsplit=1)[0]
        for target in surface_index.targets
        if isinstance(target, (CategoricalTarget, NumericTarget, BooleanTarget))
        and target.target != "__ALGORITHM_GLOBAL__"
        and "_" in target.target
    }
    return tuple(sorted(owner for owner in owners if owner))


def _build_evidence_decision_hit_counters(
    *,
    evidence_packet: Mapping[str, object],
) -> dict[str, Counter[tuple[str, int]]]:
    return build_pattern_support_counters(evidence_packet=evidence_packet)


def _iter_evidence_decision_keys(
    *,
    evidence_packet: Mapping[str, object],
    algorithm_lookup: AlgorithmCatalogLookup,
) -> Sequence[tuple[Literal["positive", "negative"], tuple[str, int]]]:
    output: list[tuple[Literal["positive", "negative"], tuple[str, int]]] = []
    raw_items = evidence_packet.get("items")
    if not isinstance(raw_items, Sequence):
        return output
    for item in raw_items:
        polarity, decisions = _extract_evidence_item_fields(item)
        if polarity is None:
            continue
        for decision in decisions:
            split = _split_decision_entry(decision)
            if split is None:
                continue
            target, option_idx = split
            canonical_target = canonicalize_target_for_claim_action_key(
                target=target, lookup=algorithm_lookup
            )
            output.append((polarity, (canonical_target, option_idx)))
    return output


def _extract_evidence_item_fields(
    item: object,
) -> tuple[Literal["positive", "negative"] | None, tuple[str, ...]]:
    if isinstance(item, EvidenceLineItem):
        decisions = tuple(d for d in item.decisions if isinstance(d, str))
        return item.polarity, decisions
    if isinstance(item, Mapping):
        polarity_value = item.get("polarity")
        if polarity_value not in {"positive", "negative"}:
            return None, ()
        decisions_value = item.get("decisions")
        if not isinstance(decisions_value, Sequence):
            return polarity_value, ()
        decisions = tuple(d for d in decisions_value if isinstance(d, str))
        return polarity_value, decisions
    return None, ()


def _split_decision_entry(decision: str) -> tuple[str, int] | None:
    if "=" not in decision:
        return None
    target, option_idx_raw = decision.rsplit("=", maxsplit=1)
    if len(target) == 0:
        return None
    try:
        option_idx = int(option_idx_raw)
    except ValueError:
        return None
    return target, option_idx


def _classify_claim_support(
    *,
    advice_type: Literal["PreferCategorical", "AvoidCategorical"],
    positive_hits: int,
    performance_negative_hits: int,
    feasibility_negative_hits: int,
    runtime_negative_hits: int,
) -> tuple[Literal["supported", "contradicted", "inconclusive"], SupportBasis]:
    return classify_typed_claim_support(
        advice_type=advice_type,
        positive_hits=positive_hits,
        performance_negative_hits=performance_negative_hits,
        feasibility_negative_hits=feasibility_negative_hits,
        runtime_negative_hits=runtime_negative_hits,
    )


def _resolved_claim_support_counts(
    analysis_payload: Mapping[str, object],
) -> dict[str, int]:
    counts = {
        _CLAIM_SUPPORTED: 0,
        _CLAIM_CONTRADICTED: 0,
        _CLAIM_INCONCLUSIVE: 0,
    }
    for key in ("resolved_exploit_claims", "resolved_explore_claims"):
        value = analysis_payload.get(key)
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, Mapping):
                continue
            support = item.get("support_class")
            if isinstance(support, str) and support in _CLAIM_SUPPORT_CLASSES:
                counts[support] += 1
    return counts


def _resolve_analysis_claims(
    *,
    analysis_payload: Mapping[str, object],
    surface_index_payload: Mapping[str, object],
) -> AnalysisResolutionResult:
    surface_lookup = _build_surface_lookup(surface_index_payload)
    exploit_claims_value = analysis_payload.get("exploit_claims")
    explore_claims_value = analysis_payload.get("explore_claims")

    exploit_claims, exploit_unresolved = _resolve_claim_bucket(
        bucket="exploit",
        claims_value=exploit_claims_value,
        surface_lookup=surface_lookup,
    )
    explore_claims, explore_unresolved = _resolve_claim_bucket(
        bucket="explore",
        claims_value=explore_claims_value,
        surface_lookup=surface_lookup,
    )
    deduped_exploit, exploit_dedup_unresolved = _deduplicate_bucket_claims(
        bucket="exploit",
        claims=exploit_claims,
    )
    deduped_explore, explore_dedup_unresolved = _deduplicate_bucket_claims(
        bucket="explore",
        claims=explore_claims,
    )
    filtered_explore, cross_bucket_unresolved = _filter_cross_bucket_overlaps(
        exploit_claims=deduped_exploit,
        explore_claims=deduped_explore,
    )
    return AnalysisResolutionResult(
        exploit_claims=tuple(deduped_exploit),
        explore_claims=tuple(filtered_explore),
        unresolved_claims=tuple(
            (
                *exploit_unresolved,
                *explore_unresolved,
                *exploit_dedup_unresolved,
                *explore_dedup_unresolved,
                *cross_bucket_unresolved,
            )
        ),
    )


@dataclass(frozen=True, slots=True)
class _SurfaceLookup:
    algorithm_lookup: AlgorithmCatalogLookup


def _build_surface_lookup(
    surface_index_payload: Mapping[str, object],
) -> _SurfaceLookup:
    return _SurfaceLookup(
        algorithm_lookup=build_algorithm_catalog_lookup(
            surface_payload=surface_index_payload,
            context="_build_surface_lookup",
        ),
    )


def _resolve_claim_bucket(
    *,
    bucket: Literal["exploit", "explore"],
    claims_value: object,
    surface_lookup: _SurfaceLookup,
) -> tuple[list[ResolvedAnalysisClaim], list[dict[str, object]]]:
    resolved: list[ResolvedAnalysisClaim] = []
    unresolved: list[dict[str, object]] = []
    if not isinstance(claims_value, list):
        unresolved.append(
            {
                "bucket": bucket,
                "reason": "claims_must_be_array",
                "claim": claims_value,
            }
        )
        return resolved, unresolved

    for claim in claims_value:
        if not isinstance(claim, dict):
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "invalid_claim_object",
                    "claim": claim,
                }
            )
            continue
        target_name = claim.get("target")
        option_label = claim.get("option_label")
        advice_value = claim.get("advice")
        if not isinstance(target_name, str):
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "invalid_claim_fields",
                    "claim": claim,
                }
            )
            continue
        advice_type, advice_error = _parse_claim_advice_type(
            bucket=bucket, advice_value=advice_value
        )
        if advice_type is None:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": advice_error,
                    "claim": claim,
                }
            )
            continue
        if is_ambiguous_algorithm_target_name(
            target_name=target_name, lookup=surface_lookup.algorithm_lookup
        ):
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "ambiguous_algorithm_target",
                    "claim": claim,
                }
            )
            continue
        algorithm_match = resolve_algorithm_target_name(
            target_name=target_name, lookup=surface_lookup.algorithm_lookup
        )
        if algorithm_match is None:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "single_chunk_algorithm_target_required",
                    "claim": claim,
                }
            )
            continue
        if option_label is not None:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "option_label_must_be_null_for_algorithm_target",
                    "claim": claim,
                }
            )
            continue
        option_idx, _canonical_label = algorithm_match
        strength = _coerce_strength(claim.get("strength"))
        if strength is None:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "invalid_strength",
                    "claim": claim,
                }
            )
            continue
        confidence = _coerce_confidence(claim.get("confidence"))
        if confidence is None:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "invalid_confidence",
                    "claim": claim,
                }
            )
            continue
        rationale = claim.get("rationale")
        if not isinstance(rationale, str) or len(rationale.strip()) == 0:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "invalid_rationale",
                    "claim": claim,
                }
            )
            continue
        rationale_text = rationale
        novelty = claim.get("novelty")
        novelty_reason = novelty if isinstance(novelty, str) else None
        if bucket == "explore" and (
            novelty_reason is None or len(novelty_reason.strip()) == 0
        ):
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "invalid_novelty",
                    "claim": claim,
                }
            )
            continue
        resolved.append(
            ResolvedAnalysisClaim(
                claim_bucket=bucket,
                target=target_name,
                option_idx=option_idx,
                advice_type=advice_type,
                strength=strength,
                confidence=confidence,
                rationale=rationale_text,
                novelty_reason=novelty_reason,
                raw_claim=dict(claim),
            )
        )
    return resolved, unresolved


def _parse_claim_advice_type(
    *, bucket: Literal["exploit", "explore"], advice_value: object
) -> tuple[
    Literal["PreferCategorical", "AvoidCategorical"] | None,
    Literal["invalid_advice", "invalid_advice_type", "invalid_explore_advice"],
]:
    if not isinstance(advice_value, Mapping):
        return None, "invalid_advice"
    advice_type = advice_value.get("type")
    if advice_type not in {"PreferCategorical", "AvoidCategorical"}:
        return None, "invalid_advice_type"
    if bucket == "explore" and advice_type == "AvoidCategorical":
        return None, "invalid_explore_advice"
    if advice_type == "PreferCategorical":
        return "PreferCategorical", "invalid_advice"
    return "AvoidCategorical", "invalid_advice"


def _deduplicate_bucket_claims(
    *,
    bucket: Literal["exploit", "explore"],
    claims: Sequence[ResolvedAnalysisClaim],
) -> tuple[list[ResolvedAnalysisClaim], list[dict[str, object]]]:
    deduped: list[ResolvedAnalysisClaim] = []
    unresolved: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for claim in claims:
        key = (claim.target, claim.option_idx)
        if key in seen:
            unresolved.append(
                {
                    "bucket": bucket,
                    "reason": "duplicate_claim_in_bucket",
                    "claim": dict(claim.raw_claim),
                }
            )
            continue
        seen.add(key)
        deduped.append(claim)
    return deduped, unresolved


def _filter_cross_bucket_overlaps(
    *,
    exploit_claims: Sequence[ResolvedAnalysisClaim],
    explore_claims: Sequence[ResolvedAnalysisClaim],
) -> tuple[list[ResolvedAnalysisClaim], list[dict[str, object]]]:
    filtered_explore: list[ResolvedAnalysisClaim] = []
    unresolved: list[dict[str, object]] = []
    exploit_keys = {(claim.target, claim.option_idx) for claim in exploit_claims}
    for claim in explore_claims:
        key = (claim.target, claim.option_idx)
        if key in exploit_keys:
            unresolved.append(
                {
                    "bucket": "explore",
                    "reason": "conflicts_with_exploit_claim",
                    "claim": dict(claim.raw_claim),
                }
            )
            continue
        filtered_explore.append(claim)
    return filtered_explore, unresolved


def _coerce_confidence(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    if parsed < 0.0 or parsed > 1.0:
        return None
    return parsed


def _coerce_float(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        return None
    return parsed


def _coerce_strength(
    value: object,
) -> Literal["weak", "moderate", "strong"] | None:
    if not isinstance(value, str):
        return None
    if value not in _SEMANTIC_STRENGTHS:
        return None
    return value


def _reject_template_echo_analysis_payload(
    *,
    payload: Mapping[str, object],
    expected_template: Mapping[str, object],
    raw_content: str | None,
) -> None:
    exact_echo = dict(payload) == dict(expected_template)
    placeholder_echo = _contains_template_placeholder(payload)
    if not exact_echo and not placeholder_echo:
        return

    details: dict[str, object] = {
        "reason": "template_echo_detected",
        "exact_template_match": exact_echo,
        "placeholder_token_detected": placeholder_echo,
    }
    raise HyperpriorsTemplateEchoError(
        "Analysis response copied template/example placeholders. "
        "Fix prompt or model settings so the model emits task-specific exploit/explore claims.",
        details=details,
        raw_content=(
            raw_content if isinstance(raw_content, str) else json.dumps(payload)
        ),
    )


def _contains_template_placeholder(value: object) -> bool:
    if isinstance(value, str):
        return bool(_TEMPLATE_ECHO_SENTINEL_RE.search(value))
    if isinstance(value, Mapping):
        return any(
            _contains_template_placeholder(key) or _contains_template_placeholder(item)
            for key, item in value.items()
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_template_placeholder(item) for item in value)
    return False


def _render_action_surface_lines(surface_index: ActionSurfaceIndex) -> str:
    payload_targets = [
        _categorical_target_to_payload(target) for target in surface_index.targets
    ]
    payload = _build_action_surface_encoding_payload(
        surface_index_payload={"targets": payload_targets},
        base_model=ProbabilityModel(),
    )
    encoded = encode_prompt_artifact_with_priority(
        packet=PromptArtifactPacket(kind="action_surface", payload=payload),
        preferred_encoders=("hscn_v4",),
    )
    return encoded.text


def _categorical_target_to_payload(
    target: object,
) -> dict[str, object]:
    if not isinstance(target, CategoricalTarget):
        return {"kind": "unsupported"}
    return {
        "kind": "categorical",
        "target": target.target,
        "target_family": target.target_family,
        "option_catalog": [
            {"option_idx": option.option_idx, "label": option.label}
            for option in target.option_catalog
        ],
    }


def _render_evidence_lines(items: Sequence[EvidenceLineItem]) -> str:
    if len(items) == 0:
        return "- (no evidence items)"
    lines: list[str] = []
    for idx, item in enumerate(items, start=1):
        if item.primary_fitness is None:
            fitness_repr = "None"
        else:
            fitness_repr = f"{item.primary_fitness:.6f}"
        lines.append(
            f"[{item.polarity} #{idx}] generation={item.generation} source={item.source} "
            f"status={item.status} fitness0={fitness_repr}"
        )
        lines.append(f"  pipeline: {item.pipeline_repr}")
        if len(item.decisions) == 0:
            lines.append("  decisions: (none)")
        else:
            lines.append("  decisions: " + ", ".join(item.decisions))
    return "\n".join(lines)
