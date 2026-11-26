"""Tests for the hierarchical Hyperpriors strategy."""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.data.schema import DataSchema, FieldSpec
from hypergoal.core.grammar import (
    BooleanValue,
    CategoricalValue,
    ContinuousValue,
    build_prefix_graph,
)
from hypergoal.core.registry.search_registry_manifest import (
    build_search_registry_manifest_from_graph,
)
from hypergoal.core.pipeline import Pipeline, RaisingStep
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence import raising_step_custom_fields
from hypergoal.optimization.evidence.types import (
    ExecutionStatusStr,
    Generation,
    PipelineEvidence,
)
from hypergoal.optimization.hyperpriors.actions.apply import (
    apply_actions_to_effective_model,
)
from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionEnvelope,
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    CategoricalBounds,
    CategoricalTarget,
    OptionCatalogEntry,
    PreferCategorical,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    load_action_envelope_payload,
    validate_action_envelope_against_surface,
)
from hypergoal.optimization.hyperpriors.config import (
    HyperpriorsConfig,
    HyperpriorsRuntimeConfigError,
)
from hypergoal.optimization.hyperpriors.effective import (
    AppliedGenerationProposal,
    EffectivePolicyBuilder,
    apply_generation_proposal,
)
from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.prompts.loader import load_prompt_bundle
from hypergoal.optimization.hyperpriors.prompts.hierarchical.contracts import (
    render_hierarchical_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.llm.types import (
    CapabilityProfile,
    LLMGateway,
    LLMRequest,
    LLMResponse,
)
from hypergoal.optimization.hyperpriors.strategies import resolve_strategy
from hypergoal.optimization.hyperpriors.strategies.hierarchical.compiler import (
    compile_hierarchical_action_envelope_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.generator import (
    _preflight_compiled_hierarchical_envelope,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.cluster_inventory import (
    build_cluster_inventory_surface,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    algorithms_in_pipeline_evidence,
    build_algorithm_summaries,
    build_parameter_evidence_projection,
    count_evaluations_by_generation,
    generation_span,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.memory import (
    load_prior_memories,
    validate_generation_memory_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _render_coarse_search_state_text,
    _render_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.type_signatures import (
    semantic_type_slug,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.builders import (
    build_algorithm_assessment_surface,
    build_final_action_surface,
    build_full_hierarchical_surface,
    build_numeric_value_types,
    build_parameter_refinement_surface,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    render_cluster_cards_text,
    render_algorithm_cards_text,
    render_eligible_algorithms_text,
    render_parameter_cards_text,
    render_parameter_target_inventory_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    AlgorithmOddsRequest,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    filter_prior_realized_effects_lines,
    render_pipeline_trace_line,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.cluster_assessment import (
    _build_coarse_search_state,
    parse_cluster_assessment_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.cluster_assessment_normalization import (
    normalize_cluster_assessment_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.algorithm_assessment import (
    parse_algorithm_assessment_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.parameter_refinement import (
    parse_parameter_refinement_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.generation_memory import (
    resolve_generation_memory,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.executor import (
    HierarchicalStageExecutor,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessment,
    AlgorithmAssessmentDecision,
    ClusterDescriptor,
    ClusterInventorySurface,
    FocusedCluster,
    NestedSelectorRef,
    PriorMemoryEntry,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.trace import encode_trace_events, TraceEvent
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import GenerationState, SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.types import (
    Document,
    MatrixContinuousDense,
    Seq,
    Target,
    VectorCategorical,
)

_WRAPPED_BASE_MODEL_SELECTOR = object
_COMBINED_VECTOR_SELECTOR = object
_COMBINED_STOPWORDS_SELECTOR = object
_NO_PRIOR_EFFECTS = "No prior generation effects available."


@pytest.fixture()
def isolated_registry() -> Iterator[None]:
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.core.registry.registry import _ALIASES, _REGISTRY

    registry_snapshot = dict(_REGISTRY)
    alias_snapshot = dict(_ALIASES)
    clear_registry()
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(registry_snapshot)
        _ALIASES.clear()
        _ALIASES.update(alias_snapshot)


class CountVectorizer(AlgorithmBase):
    def __init__(
        self,
        *,
        norm: CategoricalValue("l1", "l2", "none") = "l2",
        use_idf: BooleanValue() = True,
    ) -> None:
        self.norm = norm
        self.use_idf = use_idf

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        _ = X
        return [[0.0]]


class TfidfVectorizer(AlgorithmBase):
    def __init__(
        self,
        *,
        norm: CategoricalValue("l1", "l2", "none") = "l2",
        smooth_idf: BooleanValue() = True,
    ) -> None:
        self.norm = norm
        self.smooth_idf = smooth_idf

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        _ = X
        return [[0.0]]


class LogisticRegression(AlgorithmBase):
    def __init__(
        self,
        *,
        penalty: CategoricalValue("l1", "l2", "elasticnet") = "l2",
        C: ContinuousValue(0.1, 10.0) = 1.0,
        fit_intercept: BooleanValue() = True,
    ) -> None:
        self.penalty = penalty
        self.C = C
        self.fit_intercept = fit_intercept

    def run(
        self,
        X: MatrixContinuousDense,
        y: Target[VectorCategorical],
    ) -> VectorCategorical:
        _ = X, y
        return [0]


class LinearSVC(AlgorithmBase):
    def __init__(
        self,
        *,
        penalty: CategoricalValue("l1", "l2") = "l2",
        C: ContinuousValue(0.1, 10.0) = 1.0,
        dual: BooleanValue() = True,
    ) -> None:
        self.penalty = penalty
        self.C = C
        self.dual = dual

    def run(
        self,
        X: MatrixContinuousDense,
        y: Target[VectorCategorical],
    ) -> VectorCategorical:
        _ = X, y
        return [0]


class EchoClassifier(AlgorithmBase):
    def __init__(
        self,
        *,
        strategy: CategoricalValue("majority", "uniform") = "majority",
    ) -> None:
        self.strategy = strategy

    def run(
        self,
        X: Seq[Document],
        y: Target[VectorCategorical],
    ) -> VectorCategorical:
        _ = X, y
        return [0]


class _DummyTextClassificationRef(DataSourceRef):
    def __init__(self) -> None:
        self.schema = DataSchema(
            fields={
                "input": FieldSpec(name="input", semantic_type=Seq[Document]),
                "target": FieldSpec(
                    name="target", semantic_type=Target[VectorCategorical]
                ),
            }
        )

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


@pytest.mark.parametrize(
    ("schema_filename", "payload"),
    [
        (
            "hierarchical_cluster_assessment.schema.json",
            {
                "reasoning": "x" * 1200,
                "focused_clusters": [],
                "exploratory_clusters": [],
                "excluded_clusters": [],
                "cluster_assessment_summary": "summary",
                "confidence": 0.5,
            },
        ),
        (
            "hierarchical_algorithm_assessment.schema.json",
            {
                "reasoning": "x" * 1200,
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "summary",
                "confidence": 0.5,
            },
        ),
        (
            "hierarchical_parameter_refinement.schema.json",
            {
                "reasoning": "x" * 1600,
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "summary",
                "confidence": 0.5,
            },
        ),
        (
            "hierarchical_generation_memory.schema.json",
            {
                "reasoning": "x" * 600,
                "continuity_summary": "summary",
            },
        ),
    ],
)
def test_hierarchical_stage_schemas_allow_long_reasoning(
    schema_filename: str, payload: dict[str, object]
) -> None:
    schema = load_schema(schema_filename)

    validate_payload_against_schema(payload=payload, schema=schema)


def _discard_generation_telemetry_extension(
    generation: int,
    name: str,
    payload: dict[str, JsonValue],
) -> None:
    _ = generation, name, payload


def _make_state(
    *,
    run_root: Path,
    config: HyperpriorsConfig,
    generations: tuple[Generation, ...] = (),
    population_size: int | None = 20,
) -> SearchState:
    graph = build_prefix_graph(
        algorithms=[
            CountVectorizer,
            TfidfVectorizer,
            LogisticRegression,
            LinearSVC,
            EchoClassifier,
        ],
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    return SearchState(
        run_id="hierarchical-test-run",
        graph=graph,
        data_ref=_DummyTextClassificationRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=config,
        hyperpriors_generator=None,
        artifacts_root=run_root / "artifacts",
        population_size=population_size,
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
        generation_telemetry_recorder=_discard_generation_telemetry_extension,
        generations=generations,
    )


def _propose_and_apply(
    *,
    generator,
    state: SearchState,
    gen_state: GenerationState,
    generation: int,
) -> tuple[ActionEnvelope, AppliedGenerationProposal]:
    envelope = generator.propose(state, gen_state, generation)
    applied = apply_generation_proposal(
        state=state,
        generator=generator,
        envelope=envelope,
        generation=generation,
    )
    gen_state.effective_model = applied.build_result.effective_model
    return envelope, applied


def _build_inventory(*, state: SearchState, generation: int) -> ClusterInventorySurface:
    return build_cluster_inventory_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=generation,
        max_focused_clusters=state.hyperpriors_config.max_focused_clusters,
    )


def _classifier_cluster(*, state: SearchState, generation: int) -> ClusterDescriptor:
    inventory = _build_inventory(state=state, generation=generation)
    return next(
        cluster
        for cluster in inventory.clusters
        if "LogisticRegression" in cluster.algorithm_ids
    )


@dataclass
class _SequentialGateway(LLMGateway):
    payloads: list[dict[str, object]]

    def __post_init__(self) -> None:
        self.requests: list[LLMRequest] = []

    def capability_profile(self) -> CapabilityProfile:
        return CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
            requires_api_key=False,
            backend_name="stub",
        )

    def generate_structured(
        self,
        request: LLMRequest,
        response_schema: dict[str, object],
    ) -> LLMResponse:
        _ = response_schema
        self.requests.append(request)
        if not self.payloads:
            raise AssertionError("No more staged payloads available.")
        payload = self.payloads.pop(0)
        return LLMResponse(
            content_json=payload,
            finish_reason="stop",
            raw_content=json.dumps(payload, sort_keys=True),
        )


class _PassEvaluator(Evaluator):
    def __init__(self) -> None:
        self._evaluation_seq = 0

    def evaluate(
        self,
        pipeline: Pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = pipeline, data, objectives, observables, evaluation_seq
        self._evaluation_seq += 1
        return EvaluationSuccess(
            evaluation_id=f"eval-{self._evaluation_seq}",
            fitness=(1.0,),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def test_semantic_type_slug_uses_alias_aware_display_names() -> None:
    assert semantic_type_slug(MatrixContinuousDense) == "matrix_continuous_dense"
    assert semantic_type_slug(VectorCategorical) == "vector_categorical"
    assert semantic_type_slug(Seq[Document]) == "seq_of_document"
    assert semantic_type_slug(Target[MatrixContinuousDense]) == (
        "target_of_matrix_continuous_dense"
    )


def test_build_cluster_inventory_surface_groups_algorithms_by_signature_and_depth() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=0)

    assert [cluster.cluster_id for cluster in inventory.clusters] == [
        "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical",
        "seq_of_document_and_target_of_vector_categorical_to_vector_categorical",
        "seq_of_document_to_matrix_continuous_dense",
    ]


def test_build_cluster_inventory_surface_includes_nested_registry_only_clusters(
    isolated_registry,
) -> None:
    from hypergoal.core.grammar.cfg import select_algorithm
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelB(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    globals()["_WRAPPED_BASE_MODEL_SELECTOR"] = select_algorithm(
        Seq[Document],
        MatrixContinuousDense,
        include_tags=["wrapped-base"],
    )

    @register_algorithm(tags=["wrapped-classifier"])
    class WrappedClassifier(AlgorithmBase):
        def __init__(self, base_model: _WRAPPED_BASE_MODEL_SELECTOR) -> None:
            self.base_model = base_model

        def run(
            self,
            X: Seq[Document],
            y: Target[VectorCategorical],
        ) -> VectorCategorical:
            _ = X, y
            return [0]

    graph = build_prefix_graph(
        algorithms=[WrappedClassifier],
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
        include_target=True,
    )
    inventory = build_cluster_inventory_surface(
        graph=graph,
        run_id="reachable-clusters",
        generation=0,
        max_focused_clusters=4,
    )

    assert len(inventory.clusters) == 2
    nested_cluster = next(
        cluster
        for cluster in inventory.clusters
        if cluster.cluster_id == "seq_of_document_to_matrix_continuous_dense"
    )
    assert nested_cluster.algorithm_ids == ("WrappedBaseModelA", "WrappedBaseModelB")
    assert nested_cluster.reachable_from_root is False
    assert nested_cluster.can_reach_end is False
    assert nested_cluster.min_depth_from_root is None
    assert nested_cluster.min_depth_to_end is None
    assert nested_cluster.nested_selectors == (
        NestedSelectorRef("WrappedClassifier", "base_model", None),
    )

    top_level_cluster = next(
        cluster
        for cluster in inventory.clusters
        if cluster.cluster_id
        == "seq_of_document_and_target_of_vector_categorical_to_vector_categorical"
    )
    assert top_level_cluster.algorithm_ids == ("WrappedClassifier",)
    assert top_level_cluster.min_depth_from_root is not None
    assert top_level_cluster.min_depth_to_end is not None


def test_hierarchical_strategy_rejects_unsupported_heuristic_backend() -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="heuristic",
    )
    with pytest.raises(HyperpriorsRuntimeConfigError, match="backend='llm'"):
        resolve_strategy(config)


def test_hierarchical_cluster_assessment_allocates_floor_based_split_quotas() -> None:
    decision = parse_cluster_assessment_payload(
        payload={
            "reasoning": "Text feature extractors and dense classifiers dominate.",
            "focused_clusters": [
                {
                    "cluster_id": "seq_of_document_to_matrix_continuous_dense",
                    "priority_ratio": 0.6,
                    "rationale": "Text feature extractors remain strongest.",
                },
                {
                    "cluster_id": "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical",
                    "priority_ratio": 0.4,
                    "rationale": "Dense classifiers still deserve coverage.",
                },
            ],
            "exploratory_clusters": [],
            "excluded_clusters": [
                {
                    "cluster_id": "seq_of_document_and_target_of_vector_categorical_to_vector_categorical",
                    "rationale": "Direct predictors are low value this generation.",
                }
            ],
            "cluster_assessment_summary": "Focused feature extraction and dense classification this generation.",
            "confidence": 0.8,
        },
        known_cluster_ids=(
            "seq_of_document_to_matrix_continuous_dense",
            "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical",
            "seq_of_document_and_target_of_vector_categorical_to_vector_categorical",
        ),
        max_focused_clusters=2,
        max_algorithm_actions=8,
        max_parameter_actions=16,
    )

    quotas = {
        cluster.cluster_id: (cluster.algorithm_quota, cluster.parameter_quota)
        for cluster in decision.focused_clusters
    }
    assert quotas["seq_of_document_to_matrix_continuous_dense"] == (5, 9)
    assert quotas[
        "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical"
    ] == (3, 7)


def test_render_coarse_search_state_text_includes_plateau_and_coverage_labels() -> None:
    rendered = _render_coarse_search_state_text(
        {
            "best_fitness": 0.875,
            "best_found_generation": 3,
            "consecutive_generations_without_improvement": 4,
            "evaluations_since_last_improvement": 27,
            "algorithm_coverage_evaluated": 5,
            "algorithm_coverage_active": 12,
            "algorithm_coverage_pct": 41.7,
        }
    )

    assert "best fitness: 0.875 (found in gen 3)" in rendered
    assert "consecutive generations without best-so-far improvement: 4" in rendered
    assert "evaluations since last improvement: 27" in rendered
    assert "algorithm coverage: 5 of 12 active algorithms evaluated (41.7%)" in rendered


def test_build_coarse_search_state_uses_parsed_algorithm_ids_for_coverage() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
        generations=(
            Generation(
                number=0,
                evidence=(
                    _evidence(
                        evaluation_id="ev-linear",
                        generation=0,
                        pipeline_repr="LinearSVC(C=1.0)",
                    ),
                ),
            ),
        ),
    )
    cluster_inventory = ClusterInventorySurface(
        run_id=state.run_id,
        generation=0,
        max_focused_clusters=1,
        clusters=(
            ClusterDescriptor(
                cluster_id="svc_cluster",
                normalized_input_types=("matrix_continuous_dense",),
                normalized_output_type="vector_categorical",
                algorithm_ids=("SVC", "LinearSVC"),
                reachable_from_root=True,
                can_reach_end=True,
                min_depth_from_root=1,
                min_depth_to_end=1,
            ),
        ),
    )

    coarse_state = _build_coarse_search_state(
        state=state,
        cluster_inventory=cluster_inventory,
    )

    assert coarse_state["algorithm_coverage_evaluated"] == 1
    assert coarse_state["algorithm_coverage_active"] == 2
    assert coarse_state["algorithm_coverage_pct"] == pytest.approx(50.0)


def test_hierarchical_cluster_assessment_accepts_exploratory_clusters() -> None:
    decision = parse_cluster_assessment_payload(
        payload={
            "reasoning": "Keep one cluster focused and spend a bounded probe on another.",
            "focused_clusters": [
                {
                    "cluster_id": "seq_of_document_to_matrix_continuous_dense",
                    "priority_ratio": 1.0,
                    "rationale": "Main intervention target.",
                }
            ],
            "exploratory_clusters": [
                {
                    "cluster_id": "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical",
                    "rationale": "Probe for fresh algorithm signal without Stage 3 spend.",
                }
            ],
            "excluded_clusters": [
                {
                    "cluster_id": "seq_of_document_and_target_of_vector_categorical_to_vector_categorical",
                    "rationale": "Lowest current value.",
                }
            ],
            "cluster_assessment_summary": "Focused one cluster and probed one cluster.",
            "confidence": 0.78,
        },
        known_cluster_ids=(
            "seq_of_document_to_matrix_continuous_dense",
            "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical",
            "seq_of_document_and_target_of_vector_categorical_to_vector_categorical",
        ),
        max_focused_clusters=2,
        max_algorithm_actions=8,
        max_parameter_actions=16,
    )

    assert tuple(cluster.cluster_id for cluster in decision.focused_clusters) == (
        "seq_of_document_to_matrix_continuous_dense",
    )
    assert tuple(cluster.cluster_id for cluster in decision.exploratory_clusters) == (
        "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical",
    )
    assert decision.exploratory_clusters[0].algorithm_quota == 2
    assert decision.exploratory_clusters[0].parameter_quota == 0
    assert decision.focused_clusters[0].algorithm_quota == 6
    assert decision.focused_clusters[0].parameter_quota == 16


def test_normalize_cluster_assessment_payload_drops_unknown_and_backfills_omitted_clusters() -> (
    None
):
    result = normalize_cluster_assessment_payload(
        payload={
            "reasoning": "  Keep probing cluster_b.  ",
            "focused_clusters": [
                {
                    "cluster_id": "unknown_cluster",
                    "priority_ratio": 1.0,
                    "rationale": "Invalid focus entry.",
                }
            ],
            "exploratory_clusters": [
                {
                    "cluster_id": "cluster_b",
                    "rationale": "  Probe this cluster with bounded budget.  ",
                }
            ],
            "excluded_clusters": [],
            "cluster_assessment_summary": "  Exploratory-only routing is acceptable.  ",
            "confidence": 0.7,
        },
        known_cluster_ids=("cluster_a", "cluster_b", "cluster_c"),
        max_focused_clusters=2,
        max_algorithm_actions=8,
        max_parameter_actions=8,
    )

    assert result.changed is True
    assert result.normalized_payload["focused_clusters"] == []
    assert result.normalized_payload["exploratory_clusters"] == [
        {
            "cluster_id": "cluster_b",
            "rationale": "Probe this cluster with bounded budget.",
        }
    ]
    assert result.normalized_payload["excluded_clusters"] == [
        {
            "cluster_id": "cluster_a",
            "rationale": "Runtime normalization treated this omitted cluster as excluded.",
        },
        {
            "cluster_id": "cluster_c",
            "rationale": "Runtime normalization treated this omitted cluster as excluded.",
        },
    ]
    assert result.report is not None
    assert (
        result.report["dropped_unknown_entries"][0]["cluster_id"] == "unknown_cluster"
    )
    assert result.report["backfilled_excluded_clusters"] == ["cluster_a", "cluster_c"]


def test_normalize_cluster_assessment_payload_prefers_focused_duplicates_over_other_buckets() -> (
    None
):
    result = normalize_cluster_assessment_payload(
        payload={
            "reasoning": "Focus cluster_a and keep duplicates out.",
            "focused_clusters": [
                {
                    "cluster_id": "cluster_a",
                    "priority_ratio": 1.0,
                    "rationale": "Primary intervention target.",
                }
            ],
            "exploratory_clusters": [
                {
                    "cluster_id": "cluster_a",
                    "rationale": "Duplicate exploratory entry should be dropped.",
                },
                {
                    "cluster_id": "cluster_b",
                    "rationale": "Keep this exploratory entry.",
                },
            ],
            "excluded_clusters": [
                {
                    "cluster_id": "cluster_a",
                    "rationale": "Duplicate excluded entry should be dropped.",
                },
                {
                    "cluster_id": "cluster_c",
                    "rationale": "Explicit exclusion.",
                },
            ],
            "cluster_assessment_summary": "Focused one cluster and kept one exploratory probe.",
            "confidence": 0.8,
        },
        known_cluster_ids=("cluster_a", "cluster_b", "cluster_c"),
        max_focused_clusters=2,
        max_algorithm_actions=8,
        max_parameter_actions=8,
    )

    assert result.normalized_payload["focused_clusters"] == [
        {
            "cluster_id": "cluster_a",
            "priority_ratio": 1.0,
            "rationale": "Primary intervention target.",
        }
    ]
    assert result.normalized_payload["exploratory_clusters"] == [
        {
            "cluster_id": "cluster_b",
            "rationale": "Keep this exploratory entry.",
        }
    ]
    assert result.normalized_payload["excluded_clusters"] == [
        {
            "cluster_id": "cluster_c",
            "rationale": "Explicit exclusion.",
        }
    ]
    assert result.report is not None
    dropped_duplicates = result.report["dropped_duplicate_entries"]
    assert [item["cluster_id"] for item in dropped_duplicates] == [
        "cluster_a",
        "cluster_a",
    ]
    assert {item["bucket"] for item in dropped_duplicates} == {
        "exploratory_clusters",
        "excluded_clusters",
    }


def test_normalize_cluster_assessment_payload_trims_focused_overflow_and_uniformizes_zero_sum_ratios() -> (
    None
):
    result = normalize_cluster_assessment_payload(
        payload={
            "reasoning": "Overflow focused routing must be trimmed deterministically.",
            "focused_clusters": [
                {
                    "cluster_id": "cluster_c",
                    "priority_ratio": 0.0,
                    "rationale": "Third cluster.",
                },
                {
                    "cluster_id": "cluster_a",
                    "priority_ratio": 0.0,
                    "rationale": "First cluster.",
                },
                {
                    "cluster_id": "cluster_b",
                    "priority_ratio": 0.0,
                    "rationale": "Second cluster.",
                },
            ],
            "exploratory_clusters": [],
            "excluded_clusters": [],
            "cluster_assessment_summary": "Focused overflow should trim deterministically.",
            "confidence": 0.6,
        },
        known_cluster_ids=("cluster_a", "cluster_b", "cluster_c"),
        max_focused_clusters=2,
        max_algorithm_actions=4,
        max_parameter_actions=4,
    )

    assert result.normalized_payload["focused_clusters"] == [
        {
            "cluster_id": "cluster_a",
            "priority_ratio": pytest.approx(0.5),
            "rationale": "First cluster.",
        },
        {
            "cluster_id": "cluster_b",
            "priority_ratio": pytest.approx(0.5),
            "rationale": "Second cluster.",
        },
    ]
    assert result.normalized_payload["excluded_clusters"] == [
        {
            "cluster_id": "cluster_c",
            "rationale": "Runtime normalization moved this cluster to excluded because focused routing exceeded the available Stage-1 capacity.",
        }
    ]
    assert result.report is not None
    assert result.report["trimmed_focused_entries"][0]["cluster_id"] == "cluster_c"


def test_normalize_cluster_assessment_payload_trims_exploratory_overflow_in_emitted_order() -> (
    None
):
    result = normalize_cluster_assessment_payload(
        payload={
            "reasoning": "Keep focused cluster and trim exploratory overflow from the tail.",
            "focused_clusters": [
                {
                    "cluster_id": "cluster_a",
                    "priority_ratio": 1.0,
                    "rationale": "Focused cluster.",
                }
            ],
            "exploratory_clusters": [
                {
                    "cluster_id": "cluster_b",
                    "rationale": "First exploratory entry survives.",
                },
                {
                    "cluster_id": "cluster_c",
                    "rationale": "Second exploratory entry is trimmed.",
                },
            ],
            "excluded_clusters": [],
            "cluster_assessment_summary": "Only one exploratory cluster fits after focused seed reservation.",
            "confidence": 0.65,
        },
        known_cluster_ids=("cluster_a", "cluster_b", "cluster_c"),
        max_focused_clusters=2,
        max_algorithm_actions=3,
        max_parameter_actions=4,
    )

    assert result.normalized_payload["exploratory_clusters"] == [
        {
            "cluster_id": "cluster_b",
            "rationale": "First exploratory entry survives.",
        }
    ]
    assert result.normalized_payload["excluded_clusters"] == [
        {
            "cluster_id": "cluster_c",
            "rationale": "Runtime normalization moved this cluster to excluded because exploratory routing exceeded the remaining Stage-1 algorithm budget.",
        }
    ]
    assert result.report is not None
    assert result.report["trimmed_exploratory_entries"][0]["cluster_id"] == "cluster_c"


def test_normalize_cluster_assessment_payload_drops_invalid_focused_entries_and_synthesizes_blank_fields() -> (
    None
):
    result = normalize_cluster_assessment_payload(
        payload={
            "reasoning": "   ",
            "focused_clusters": [
                {
                    "cluster_id": "cluster_a",
                    "priority_ratio": "high",
                    "rationale": "Invalid ratio entry should be dropped.",
                }
            ],
            "exploratory_clusters": [
                {
                    "cluster_id": "cluster_b",
                    "rationale": "   ",
                }
            ],
            "excluded_clusters": [
                {
                    "cluster_id": "cluster_c",
                    "rationale": "Explicit exclusion remains.",
                }
            ],
            "cluster_assessment_summary": "   ",
            "confidence": 0.5,
        },
        known_cluster_ids=("cluster_a", "cluster_b", "cluster_c"),
        max_focused_clusters=2,
        max_algorithm_actions=4,
        max_parameter_actions=4,
    )

    assert result.normalized_payload["reasoning"] == (
        "Runtime normalization synthesized this field because the model left it blank."
    )
    assert result.normalized_payload["cluster_assessment_summary"] == (
        "Runtime normalization synthesized this field because the model left it blank."
    )
    assert result.normalized_payload["focused_clusters"] == []
    assert result.normalized_payload["exploratory_clusters"] == [
        {
            "cluster_id": "cluster_b",
            "rationale": "Runtime normalization synthesized this rationale because the model left it blank.",
        }
    ]
    assert result.normalized_payload["excluded_clusters"] == [
        {
            "cluster_id": "cluster_c",
            "rationale": "Explicit exclusion remains.",
        },
        {
            "cluster_id": "cluster_a",
            "rationale": "Runtime normalization treated this omitted cluster as excluded.",
        },
    ]
    assert result.report is not None
    assert result.report["dropped_invalid_focused_entries"][0]["cluster_id"] == (
        "cluster_a"
    )
    assert {item["field"] for item in result.report["synthesized_fields"]} == {
        "reasoning",
        "cluster_assessment_summary",
        "rationale",
    }


def test_hierarchical_algorithm_assessment_requires_model_strength_for_non_neutral_verdicts() -> (
    None
):
    missing_strength = parse_algorithm_assessment_payload(
        payload={
            "reasoning": "A non-neutral verdict without strength is invalid.",
            "algorithm_assessments": [
                {
                    "algorithm_id": "LogisticRegression",
                    "verdict": "exploit",
                    "confidence": 0.9,
                    "rationale": "Missing strength should be rejected.",
                }
            ],
            "algorithm_assessment_summary": "Invalid summary.",
            "confidence": 0.7,
        },
        cluster_id="cluster-1",
        algorithm_ids=("LogisticRegression",),
    )
    assert missing_strength.algorithm_assessments == ()
    assert missing_strength.rejected_assessments[0].reason == "missing_strength"

    invalid_strength = parse_algorithm_assessment_payload(
        payload={
            "reasoning": "An invalid strength value must be rejected.",
            "algorithm_assessments": [
                {
                    "algorithm_id": "LogisticRegression",
                    "verdict": "exploit",
                    "strength": "very_strong",
                    "confidence": 0.9,
                    "rationale": "Invalid strength should be rejected.",
                }
            ],
            "algorithm_assessment_summary": "Invalid summary.",
            "confidence": 0.7,
        },
        cluster_id="cluster-1",
        algorithm_ids=("LogisticRegression",),
    )
    assert invalid_strength.algorithm_assessments == ()
    assert invalid_strength.rejected_assessments[0].reason == "missing_strength"


def test_hierarchical_algorithm_assessment_keeps_valid_entries_when_one_is_invalid() -> (
    None
):
    decision = parse_algorithm_assessment_payload(
        payload={
            "reasoning": "Keep the valid exploit and reject the malformed sibling.",
            "algorithm_assessments": [
                {
                    "algorithm_id": "LogisticRegression",
                    "verdict": "exploit",
                    "strength": "moderate",
                    "confidence": 0.9,
                    "rationale": "Valid exploit verdict.",
                },
                {
                    "algorithm_id": "LinearSVC",
                    "verdict": "exploit",
                    "confidence": 0.8,
                    "rationale": "Missing strength should be rejected.",
                },
            ],
            "algorithm_assessment_summary": "Partial acceptance should preserve valid entries.",
            "confidence": 0.7,
        },
        cluster_id="cluster-1",
        algorithm_ids=("LogisticRegression", "LinearSVC"),
    )

    assert [
        assessment.algorithm_id for assessment in decision.algorithm_assessments
    ] == ["LogisticRegression"]
    assert decision.rejected_assessments[0].assessment["algorithm_id"] == "LinearSVC"
    assert decision.rejected_assessments[0].reason == "missing_strength"


def test_hierarchical_algorithm_compiler_uses_model_emitted_strength_verbatim() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=(),
    )
    final_surface = build_final_action_surface(
        full_surface=full_surface,
        algorithm_ids=("LogisticRegression",),
        parameter_surface=parameter_surface,
        max_actions=8,
    )

    compiled_envelope = compile_hierarchical_action_envelope_payload(
        run_id=state.run_id,
        generation=0,
        final_surface=final_surface,
        algorithm_routed_clusters=(
            FocusedCluster(
                cluster_id="test_cluster",
                priority_ratio=1.0,
                rationale="only cluster",
                algorithm_quota=1,
                parameter_quota=0,
            ),
        ),
        focused_clusters=(
            FocusedCluster(
                cluster_id="test_cluster",
                priority_ratio=1.0,
                rationale="only cluster",
                algorithm_quota=1,
                parameter_quota=0,
            ),
        ),
        algorithm_decisions=(
            AlgorithmAssessmentDecision(
                reasoning="Confidence is high, but strength stays weak because the model said so.",
                cluster_id="test_cluster",
                algorithm_assessments=(
                    AlgorithmAssessment(
                        algorithm_id="LogisticRegression",
                        verdict="exploit",
                        strength="weak",
                        confidence=0.99,
                        rationale="Model explicitly requested a weak preference.",
                    ),
                ),
                algorithm_assessment_summary="Keep the intervention weak.",
                confidence=0.99,
            ),
        ),
        parameter_decisions=(),
    )

    assert compiled_envelope.envelope_payload["actions"][0]["strength"] == "weak"


def test_hierarchical_algorithm_assessment_compiles_verdicts_to_algorithm_actions() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=(),
    )
    final_surface = build_final_action_surface(
        full_surface=full_surface,
        algorithm_ids=("LinearSVC", "LogisticRegression", "TfidfVectorizer"),
        parameter_surface=parameter_surface,
        max_actions=24,
    )
    global_target = next(
        target
        for target in final_surface.targets
        if target.target == "__ALGORITHM_GLOBAL__"
    )
    full_global_target = next(
        target
        for target in full_surface.targets
        if target.target == "__ALGORITHM_GLOBAL__"
    )
    full_idx_by_label = {
        option.label: option.option_idx for option in full_global_target.option_catalog
    }
    assert [option.label for option in global_target.option_catalog] == [
        "LinearSVC",
        "LogisticRegression",
        "TfidfVectorizer",
    ]
    assert [option.option_idx for option in global_target.option_catalog] == [
        full_idx_by_label["LinearSVC"],
        full_idx_by_label["LogisticRegression"],
        full_idx_by_label["TfidfVectorizer"],
    ]
    compiled_envelope = compile_hierarchical_action_envelope_payload(
        run_id=state.run_id,
        generation=0,
        final_surface=final_surface,
        algorithm_routed_clusters=(
            FocusedCluster(
                cluster_id="test_cluster",
                priority_ratio=1.0,
                rationale="only cluster",
                algorithm_quota=2,
                parameter_quota=0,
            ),
        ),
        focused_clusters=(
            FocusedCluster(
                cluster_id="test_cluster",
                priority_ratio=1.0,
                rationale="only cluster",
                algorithm_quota=2,
                parameter_quota=0,
            ),
        ),
        algorithm_decisions=(
            AlgorithmAssessmentDecision(
                reasoning="LogisticRegression is strongest; LinearSVC should be de-emphasized.",
                cluster_id="test_cluster",
                algorithm_assessments=(
                    AlgorithmAssessment(
                        algorithm_id="LogisticRegression",
                        verdict="exploit",
                        strength="strong",
                        confidence=0.9,
                        rationale="Strong baseline.",
                    ),
                    AlgorithmAssessment(
                        algorithm_id="LinearSVC",
                        verdict="avoid",
                        strength="moderate",
                        confidence=0.7,
                        rationale="Consistent failures.",
                    ),
                    AlgorithmAssessment(
                        algorithm_id="TfidfVectorizer",
                        verdict="explore",
                        strength="weak",
                        confidence=0.6,
                        rationale="Worth probing lightly.",
                    ),
                ),
                algorithm_assessment_summary="Focused cluster summary.",
                confidence=0.8,
            ),
        ),
        parameter_decisions=(),
    )

    envelope_payload = compiled_envelope.envelope_payload
    assert [action["type"] for action in envelope_payload["actions"]] == [
        "AvoidCategorical",
        "PreferCategorical",
    ]
    assert envelope_payload["actions"][0]["target"] == "__ALGORITHM_GLOBAL__"
    assert envelope_payload["actions"][0]["strength"] == "moderate"
    assert envelope_payload["actions"][1]["strength"] == "strong"
    assert [action["option_idx"] for action in envelope_payload["actions"]] == [
        full_idx_by_label["LinearSVC"],
        full_idx_by_label["LogisticRegression"],
    ]

    envelope = load_action_envelope_payload(envelope_payload)
    base_model = ProbabilityModel()
    base_model.ensure_pipe_node_weight("LinearSVC")
    base_model.ensure_pipe_node_weight("LogisticRegression")
    base_model.ensure_pipe_node_weight("TfidfVectorizer")
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=final_surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base_model,
    )
    assert validation.rejected_actions == ()
    applied = apply_actions_to_effective_model(
        base_model=base_model,
        surface=final_surface,
        accepted_actions=validation.accepted_actions,
    )
    assert applied.effective_model.ensure_pipe_node_weight(
        "LinearSVC"
    ) == pytest.approx(1.0 / 3.0)
    assert applied.effective_model.ensure_pipe_node_weight(
        "LogisticRegression"
    ) == pytest.approx(6.0)
    assert applied.effective_model.ensure_pipe_node_weight(
        "TfidfVectorizer"
    ) == pytest.approx(1.0)


def test_hierarchical_compiler_emits_schema_valid_clamp_numeric_actions() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    final_surface = build_final_action_surface(
        full_surface=full_surface,
        algorithm_ids=("LogisticRegression",),
        parameter_surface=parameter_surface,
        max_actions=8,
    )

    compiled_envelope = compile_hierarchical_action_envelope_payload(
        run_id=state.run_id,
        generation=0,
        final_surface=final_surface,
        algorithm_routed_clusters=(
            FocusedCluster(
                cluster_id="test_cluster",
                priority_ratio=1.0,
                rationale="only cluster",
                algorithm_quota=0,
                parameter_quota=1,
            ),
        ),
        focused_clusters=(
            FocusedCluster(
                cluster_id="test_cluster",
                priority_ratio=1.0,
                rationale="only cluster",
                algorithm_quota=0,
                parameter_quota=1,
            ),
        ),
        algorithm_decisions=(),
        parameter_decisions=(
            parse_parameter_refinement_payload(
                payload={
                    "reasoning": "Clamp one numeric target into a stable range.",
                    "categorical_actions": [],
                    "numeric_prior_actions": [],
                    "numeric_diversify_actions": [],
                    "numeric_clamps": [
                        {
                            "target": "LogisticRegression_C",
                            "lo": 0.1,
                            "hi": 10.0,
                            "confidence": 0.8,
                            "rationale": "Keep C inside the stable basin.",
                        }
                    ],
                    "boolean_prior_actions": [],
                    "parameter_refinement_summary": "One clamp action.",
                    "confidence": 0.8,
                },
                cluster_id="test_cluster",
                surface=parameter_surface,
            ),
        ),
    )

    action = compiled_envelope.envelope_payload["actions"][0]
    assert action["type"] == "ClampNumeric"
    assert action["min"] == pytest.approx(0.1)
    assert action["max"] == pytest.approx(10.0)
    assert "lo" not in action
    assert "hi" not in action

    envelope = load_action_envelope_payload(compiled_envelope.envelope_payload)
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=final_surface,
        policy=ActionValidationPolicy(partial_acceptance=False, repair_attempts=0),
        base_model=state.base_model,
    )
    assert len(validation.accepted_actions) == 1
    assert len(validation.rejected_actions) == 0


def test_render_algorithm_cards_text_uses_compact_gen0_fallback() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=0)
    cluster = next(
        item
        for item in inventory.clusters
        if item.cluster_id == "seq_of_document_to_matrix_continuous_dense"
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    surface = build_algorithm_assessment_surface(
        cluster=cluster,
        full_surface=full_surface,
    )

    rendered = render_algorithm_cards_text(
        surface=surface,
        parameter_surface=build_parameter_refinement_surface(
            full_surface=full_surface,
            eligible_algorithm_ids=cluster.algorithm_ids,
        ),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=(),
            cluster=cluster,
        ),
        evaluation_counts=count_evaluations_by_generation(()),
    )

    assert rendered.startswith(
        "All algorithms in this cluster have 0 evaluations in all gens; there is no "
        "empirical differentiation yet.\n\n"
    )
    assert "=== Algorithm: CountVectorizer ===" in rendered
    assert "Sampling now" not in rendered
    assert "Search history" not in rendered
    assert "- categorical: norm" in rendered
    assert "- boolean: use_idf" in rendered
    assert "=== Algorithm: TfidfVectorizer ===" in rendered
    assert "- boolean: smooth_idf" in rendered


def _categorical_test_target(
    *,
    target: str,
    labels: tuple[str, ...],
    target_family: Literal[
        "parameter", "algorithm_global", "algorithm_edge"
    ] = "parameter",
) -> CategoricalTarget:
    return CategoricalTarget(
        chunk_id="chunk",
        target=target,
        target_family=target_family,
        kind="categorical",
        n_options=len(labels),
        option_catalog=tuple(
            OptionCatalogEntry(option_idx=i, label=label)
            for i, label in enumerate(labels)
        ),
        ordering=TargetOrdering(catalog_ordering="test", notes="test"),
        bounds=CategoricalBounds(),
    )


def _surface_with_targets(*targets: CategoricalTarget) -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="nested-selector-surface",
        generation=4,
        created_at_utc="2026-04-29T00:00:00Z",
        strategy="hierarchical",
        chunks=(),
        targets=targets,
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def test_algorithm_assessment_surface_preflights_combined_vectorizer_graph(
    isolated_registry,
) -> None:
    from hypergoal.core.grammar.cfg import select_algorithm
    from hypergoal.core.registry import register_algorithm

    register_algorithm(tags=["inner-vectorizer"])(CountVectorizer)
    register_algorithm(tags=["inner-vectorizer"])(TfidfVectorizer)

    @register_algorithm(tags=["inner-vectorizer"])
    class HashingVectorizer(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    globals()["_COMBINED_VECTOR_SELECTOR"] = select_algorithm(
        Seq[Document],
        MatrixContinuousDense,
        include_tags=["inner-vectorizer"],
    )
    globals()["_COMBINED_STOPWORDS_SELECTOR"] = select_algorithm(
        Seq[Document],
        Seq[Document],
        include_tags=["inner-stopwords"],
    )

    @register_algorithm(tags=["inner-stopwords"])
    class StopwordRemover(AlgorithmBase):
        def run(self, X: Seq[Document]) -> Seq[Document]:
            return X

    @register_algorithm(tags=["nltk-wrapper"])
    class NltkPreprocessedVectorizer(AlgorithmBase):
        def __init__(
            self,
            inner_vectorizer: _COMBINED_VECTOR_SELECTOR,
            inner_stopwords: _COMBINED_STOPWORDS_SELECTOR,
        ) -> None:
            self.inner_vectorizer = inner_vectorizer
            self.inner_stopwords = inner_stopwords

        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    graph = build_prefix_graph(
        algorithms=[
            CountVectorizer,
            HashingVectorizer,
            TfidfVectorizer,
            NltkPreprocessedVectorizer,
            LogisticRegression,
            LinearSVC,
        ],
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
        include_target=True,
    )
    manifest = build_search_registry_manifest_from_graph(graph)
    inventory = build_cluster_inventory_surface(
        graph=graph,
        run_id="combined-vectorizer-preflight",
        generation=0,
        max_focused_clusters=8,
    )
    full_surface = build_full_hierarchical_surface(
        graph=graph,
        run_id="combined-vectorizer-preflight",
        generation=0,
        search_registry_manifest=manifest,
    )

    for cluster in inventory.clusters:
        surface = build_algorithm_assessment_surface(
            cluster=cluster,
            full_surface=full_surface,
        )
        assert surface["algorithms"] == [
            {"algorithm_id": algorithm_id}
            for algorithm_id in sorted(cluster.algorithm_ids)
        ]


def test_global_algorithm_preference_projects_to_repeated_selector_targets() -> None:
    surface = _surface_with_targets(
        _categorical_test_target(
            target="__ALGORITHM_GLOBAL__",
            labels=("NestedA", "Other"),
            target_family="algorithm_global",
        ),
        _categorical_test_target(
            target="ParentFull_base_model",
            labels=("NestedA", "Other"),
        ),
        _categorical_test_target(
            target="ParentLoRA_base_model",
            labels=("Other", "NestedA"),
        ),
    )
    base_model = ProbabilityModel()
    base_model.set_categorical("ParentFull_base_model", weights=(1.0, 1.0))
    base_model.set_categorical("ParentLoRA_base_model", weights=(1.0, 3.0))

    applied = apply_actions_to_effective_model(
        base_model=base_model,
        surface=surface,
        accepted_actions=(
            PreferCategorical(
                type="PreferCategorical",
                chunk_id="chunk",
                target="__ALGORITHM_GLOBAL__",
                option_idx=0,
                strength="moderate",
                confidence=0.9,
                rationale="Boost nested model everywhere it can be sampled.",
            ),
        ),
    )

    full_weights = applied.effective_model.get_categorical(
        "ParentFull_base_model", n_options=2
    )
    lora_weights = applied.effective_model.get_categorical(
        "ParentLoRA_base_model", n_options=2
    )
    assert full_weights is not None
    assert lora_weights is not None
    assert full_weights[0] / sum(full_weights) > 0.5
    assert lora_weights[1] / sum(lora_weights) > 0.75


def test_render_algorithm_cards_text_merges_weight_evidence_and_outcome_traces() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=4)
    cluster = next(
        item
        for item in inventory.clusters
        if item.cluster_id
        == "matrix_continuous_dense_and_target_of_vector_categorical_to_vector_categorical"
    )
    state.base_model.update_pipe_node_weight("LogisticRegression", step=1.3)
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=4,
    )
    surface = build_algorithm_assessment_surface(
        cluster=cluster,
        full_surface=full_surface,
    )
    evidence_window = (
        PipelineEvidence(
            run_id="run-1",
            evaluation_id="eval-success",
            generation=4,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0, penalty=l2)",
            pipeline_json=_pipeline_json(
                ("TfidfVectorizer", {}),
                ("LogisticRegression", {"C": 1.0, "penalty": "l2"}),
            ),
            pipeline_hash="eval-success",
            source="hyperpriors_effective",
            sampler_trace=encode_trace_events(
                [
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=1,
                        label="l2",
                    )
                ]
            ),
            status="SUCCESS",
            fitness=(0.87,),
        ),
        PipelineEvidence(
            run_id="run-1",
            evaluation_id="eval-failure",
            generation=3,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=10.0, penalty=l1)",
            pipeline_json=_pipeline_json(
                ("TfidfVectorizer", {}),
                ("LogisticRegression", {"C": 10.0, "penalty": "l1"}),
            ),
            pipeline_hash="eval-failure",
            source="hyperpriors_effective",
            sampler_trace=encode_trace_events(
                [
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=0,
                        label="l1",
                    )
                ]
            ),
            status="TIMEOUT",
            fitness=None,
            error_type="TimeoutError",
            error_message=(
                "Evaluation exceeded 300.0s timeout after dense projection step."
            ),
            custom=raising_step_custom_fields(
                RaisingStep(
                    index=1, step="LogisticRegression", algorithm="LogisticRegression"
                )
            ),
        ),
        PipelineEvidence(
            run_id="run-1",
            evaluation_id="eval-success-older",
            generation=3,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=0.5, penalty=l2)",
            pipeline_json=_pipeline_json(
                ("TfidfVectorizer", {}),
                ("LogisticRegression", {"C": 0.5, "penalty": "l2"}),
            ),
            pipeline_hash="eval-success-older",
            source="hyperpriors_effective",
            sampler_trace=encode_trace_events(
                [
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=1,
                        label="l2",
                    )
                ]
            ),
            status="SUCCESS",
            fitness=(0.82,),
        ),
    )

    rendered = render_algorithm_cards_text(
        surface=surface,
        parameter_surface=build_parameter_refinement_surface(
            full_surface=full_surface,
            eligible_algorithm_ids=cluster.algorithm_ids,
        ),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=evidence_window,
            cluster=cluster,
            attribute_failures=True,
        ),
        evaluation_counts=count_evaluations_by_generation(evidence_window),
    )

    assert "=== Algorithm: LogisticRegression ===" in rendered
    assert "Sampling now: in 3 of 3 evaluations in gens 3–4 (share 1.00)\n" in rendered
    assert (
        "Search history (gens 3–4):\n"
        "- gen 3: 2 of 2 evals | no request | best=0.820, mean=0.820\n"
        "- gen 4: 1 of 1 evals | no request | best=0.870, mean=0.870\n"
    ) in rendered
    assert "Visible Stage-3 parameters:" in rendered
    assert "- categorical: penalty [l1, l2, elasticnet]" in rendered
    assert "- numeric: C" in rendered
    assert "- boolean: fit_intercept" in rendered
    assert (
        "Failure pattern (all gens):\n- raised in this algorithm's step: TIMEOUT 1\n"
        in rendered
    )
    assert "Representative traces (examples from all gens, up to 5):" in rendered
    assert "gen 4: success, fitness=0.870" in rendered
    assert "gen 3: success, fitness=0.820" in rendered
    assert (
        "gen 3: failure (TIMEOUT, raised in LogisticRegression: TimeoutError: "
        "Evaluation exceeded 300.0s timeout after dense projection step.)"
    ) in rendered
    assert "[matrix_continuous_dense + target_of_vector_categorical]" not in rendered
    assert rendered.startswith("Algorithms with 0 evaluations in all gens:\n\n")
    assert "=== Algorithm: LinearSVC ===\n" in rendered
    assert rendered.count("Sampling now:") == 1
    assert "Aggregate counts:" not in rendered


def test_render_algorithm_cards_text_shows_search_history_sections() -> None:
    """Search history, Current allocation, and trace label appear for evaluated algorithms."""
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=2)
    cluster = next(
        c for c in inventory.clusters if "LogisticRegression" in c.algorithm_ids
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=2,
    )
    surface = build_algorithm_assessment_surface(
        full_surface=full_surface,
        cluster=cluster,
    )
    evidence_window = (
        _evidence(
            evaluation_id="e0",
            generation=2,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0, penalty='l2')",
        ),
        _evidence(
            evaluation_id="e1",
            generation=3,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=0.5, penalty='l2')",
            fitness=(0.85,),
        ),
    )
    rendered = render_algorithm_cards_text(
        surface=surface,
        parameter_surface=build_parameter_refinement_surface(
            full_surface=full_surface,
            eligible_algorithm_ids=cluster.algorithm_ids,
        ),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=evidence_window,
            cluster=cluster,
        ),
        evaluation_counts=count_evaluations_by_generation(evidence_window),
    )
    assert "Sampling now: in 2 of 2 evaluations in gens 2–3 (share 1.00)" in rendered
    assert "Search history (gens 2–3):" in rendered
    assert "- gen 2: 1 of 1 evals | no request" in rendered
    assert "Representative traces (examples from all gens" in rendered
    assert "Sampling state:" not in rendered
    assert "Aggregate counts:" not in rendered


def test_render_algorithm_cards_text_renders_zero_evidence_algorithm_mini_cards() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=0)
    cluster = next(
        c for c in inventory.clusters if "LogisticRegression" in c.algorithm_ids
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    surface = build_algorithm_assessment_surface(
        full_surface=full_surface,
        cluster=cluster,
    )

    rendered = render_algorithm_cards_text(
        surface=surface,
        parameter_surface=build_parameter_refinement_surface(
            full_surface=full_surface,
            eligible_algorithm_ids=cluster.algorithm_ids,
        ),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=(),
            cluster=cluster,
        ),
        evaluation_counts={},
    )

    assert rendered.startswith(
        "All algorithms in this cluster have 0 evaluations in all gens; there is no "
        "empirical differentiation yet."
    )
    assert "=== Algorithm: LogisticRegression ===" in rendered
    assert "Sampling now" not in rendered
    assert "Visible Stage-3 parameters:" in rendered
    assert "- numeric: C" in rendered
    assert "- categorical: penalty [l1, l2, elasticnet]" in rendered


def test_structured_algorithm_attribution_counts_parameterless_algorithms() -> None:
    evidence = _evidence(
        evaluation_id="e0",
        generation=0,
        pipeline_repr="OpaqueLegacyReprWithoutCallableSyntax",
        pipeline_json=_pipeline_json(
            ("DocumentLowerer", {}),
            ("LogisticRegression", {"C": 1.0}),
        ),
    )

    assert algorithms_in_pipeline_evidence(evidence) == (
        "DocumentLowerer",
        "LogisticRegression",
    )


def test_algorithms_in_pipeline_evidence_includes_registered_trace_labels(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    evidence = _evidence(
        evaluation_id="trace-nested",
        generation=0,
        pipeline_repr="WrappedClassifier()",
        trace_events=[
            TraceEvent(
                method="categorical",
                handle="WrappedClassifier_base_model",
                value=0,
                label="WrappedBaseModelA",
            )
        ],
    )

    assert algorithms_in_pipeline_evidence(evidence) == (
        "WrappedBaseModelA",
        "WrappedClassifier",
    )


def test_algorithm_attribution_includes_nested_pipeline_json_base_model(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    evidence = _evidence(
        evaluation_id="nested-base-model",
        generation=0,
        pipeline_repr="OpaqueNestedWrapperWithoutCallableSyntax",
        pipeline_json={
            "algorithms": [
                {
                    "name": "WrappedClassifier",
                    "module": "test",
                    "params": {
                        "base_model": {
                            "algorithm": "test.module.WrappedBaseModelA",
                            "params": {},
                        }
                    },
                }
            ]
        },
        trace_events=[],
    )

    assert algorithms_in_pipeline_evidence(evidence) == (
        "WrappedBaseModelA",
        "WrappedClassifier",
    )


def test_algorithm_attribution_scans_nested_pipeline_json_to_bounded_depth(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelB(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelC(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    evidence = _evidence(
        evaluation_id="nested-depth",
        generation=0,
        pipeline_repr="OpaqueNestedWrapperWithoutCallableSyntax",
        pipeline_json={
            "algorithms": [
                {
                    "name": "WrappedClassifier",
                    "module": "test",
                    "params": {
                        "depth_1": {
                            "algorithm": "pkg.WrappedBaseModelA",
                            "params": {},
                        },
                        "depth_2_wrapper": {
                            "depth_2": {
                                "algorithm": "pkg.WrappedBaseModelB",
                                "params": {},
                            }
                        },
                        "unregistered": {
                            "algorithm": "pkg.UnregisteredBaseModel",
                            "params": {},
                        },
                        "depth_3_wrapper": {
                            "middle": {
                                "too_deep": {
                                    "algorithm": "pkg.WrappedBaseModelC",
                                    "params": {},
                                }
                            }
                        },
                    },
                }
            ]
        },
        trace_events=[],
    )

    names = algorithms_in_pipeline_evidence(evidence)

    assert "WrappedBaseModelA" in names
    assert "WrappedBaseModelB" in names
    assert "UnregisteredBaseModel" not in names
    assert "WrappedBaseModelC" not in names


def test_algorithm_attribution_normalizes_symbol_trace_labels(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    evidence = _evidence(
        evaluation_id="symbol-label",
        generation=0,
        pipeline_repr="OpaqueTraceOnlyRepr",
        trace_events=[
            TraceEvent(
                method="categorical",
                handle="WrappedClassifier_base_model",
                value=0,
                label="Symbol(name='WrappedBaseModelA')",
            ),
            TraceEvent(
                method="categorical",
                handle="WrappedClassifier_unregistered_model",
                value=1,
                label="Symbol(name='UnregisteredBaseModel')",
            ),
        ],
    )

    assert algorithms_in_pipeline_evidence(evidence) == ("WrappedBaseModelA",)


def test_algorithm_attribution_counts_registered_trace_handle_owner(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    evidence = _evidence(
        evaluation_id="handle-owner",
        generation=0,
        pipeline_repr="OpaqueTraceOnlyRepr",
        trace_events=[
            TraceEvent(
                method="categorical",
                handle="WrappedBaseModelA_train_batch_size_level",
                value=1,
                label="large",
            )
        ],
    )

    assert algorithms_in_pipeline_evidence(evidence) == ("WrappedBaseModelA",)


def test_algorithm_summaries_count_nested_base_model_evidence(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    cluster = ClusterDescriptor(
        cluster_id="nested_base_models",
        normalized_input_types=("seq_of_document",),
        normalized_output_type="matrix_continuous_dense",
        algorithm_ids=("WrappedBaseModelA",),
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=None,
        min_depth_to_end=None,
    )
    evidence_window = (
        _evidence(
            evaluation_id="nested-summary",
            generation=2,
            pipeline_repr="WrappedClassifier(base_model=...)",
            pipeline_json={
                "algorithms": [
                    {
                        "name": "WrappedClassifier",
                        "module": "test",
                        "params": {
                            "base_model": {
                                "algorithm": "test.WrappedBaseModelA",
                                "params": {},
                            }
                        },
                    }
                ]
            },
            trace_events=[],
        ),
    )

    summaries = build_algorithm_summaries(
        evidence_window=evidence_window,
        cluster=cluster,
    )

    assert summaries[0]["evaluations"] == 1
    assert summaries[0]["successes"] == 1
    assert summaries[0]["trajectory"] == (
        {
            "generation": 2,
            "evaluations": 1,
            "successes": 1,
            "failures": 0,
            "success_rate": 1.0,
            "mean_fitness": 0.8,
            "best_fitness": 0.8,
        },
    )
    assert summaries[0]["outcome_traces"]


def test_algorithm_cards_use_nested_base_model_evidence_instead_of_all_zero_fallback(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: Seq[Document]) -> MatrixContinuousDense:
            _ = X
            return [[0.0]]

    cluster = ClusterDescriptor(
        cluster_id="nested_base_models",
        normalized_input_types=("seq_of_document",),
        normalized_output_type="matrix_continuous_dense",
        algorithm_ids=("WrappedBaseModelA",),
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=None,
        min_depth_to_end=None,
    )
    evidence_window = (
        _evidence(
            evaluation_id="nested-card",
            generation=2,
            pipeline_repr="WrappedClassifier(base_model=...)",
            pipeline_json={
                "algorithms": [
                    {
                        "name": "WrappedClassifier",
                        "module": "test",
                        "params": {
                            "base_model": {
                                "algorithm": "test.WrappedBaseModelA",
                                "params": {},
                            }
                        },
                    }
                ]
            },
            trace_events=[],
        ),
    )
    parameter_surface = ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="nested-card",
        generation=2,
        created_at_utc="2026-04-23T00:00:00Z",
        strategy="hierarchical",
        chunks=(),
        targets=(),
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )

    rendered = render_algorithm_cards_text(
        surface={"algorithms": [{"algorithm_id": "WrappedBaseModelA"}]},
        parameter_surface=parameter_surface,
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=evidence_window,
            cluster=cluster,
        ),
        evaluation_counts=count_evaluations_by_generation(evidence_window),
    )

    assert "0 evaluations in all gens" not in rendered
    assert "=== Algorithm: WrappedBaseModelA ===" in rendered
    assert "Search history (gen 2):" in rendered
    assert "- gen 2: 1 of 1 evals | no request" in rendered
    assert "Representative traces (examples" in rendered


def test_render_algorithm_cards_text_lists_odds_requests_per_window_generation() -> (
    None
):
    """Every window generation gets a line; one without a request says so."""
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=4)
    cluster = next(
        c for c in inventory.clusters if "LogisticRegression" in c.algorithm_ids
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=4,
    )
    surface = build_algorithm_assessment_surface(
        full_surface=full_surface,
        cluster=cluster,
    )
    evidence_window = tuple(
        _evidence(
            evaluation_id=f"e{i}",
            generation=1 + i // 2,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0, penalty='l2')",
            fitness=(0.80,),
        )
        for i in range(6)
    )
    rendered = render_algorithm_cards_text(
        surface=surface,
        parameter_surface=build_parameter_refinement_surface(
            full_surface=full_surface,
            eligible_algorithm_ids=cluster.algorithm_ids,
        ),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=evidence_window,
            cluster=cluster,
        ),
        evaluation_counts=count_evaluations_by_generation(evidence_window),
        algorithm_odds_requests={
            "LogisticRegression": (
                AlgorithmOddsRequest(
                    generation=1, strength="strong", requested_odds=6.0
                ),
                AlgorithmOddsRequest(
                    generation=3, strength="moderate", requested_odds=1.0 / 3.0
                ),
            )
        },
    )
    assert (
        "Search history (gens 1–3):\n"
        "- gen 1: 2 of 2 evals | requested odds ×6 (strong) | best=0.800, mean=0.800\n"
        "- gen 2: 2 of 2 evals | no request | best=0.800, mean=0.800\n"
        "- gen 3: 2 of 2 evals | requested odds ÷3 (moderate) | best=0.800, mean=0.800\n"
    ) in rendered
    assert "Pattern note" not in rendered


def test_render_parameter_cards_text_categoricals_sorted_by_fitness() -> None:
    """Categorical options appear sorted by success mean fitness descending."""
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=1,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    # l2 wins (fitness 0.90), l1 second (0.70), elasticnet last (0.50)
    evidence_window = (
        _evidence(
            evaluation_id="high",
            generation=0,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0, penalty='l2')",
            trace_events=[
                TraceEvent(
                    method="categorical",
                    handle="LogisticRegression_penalty",
                    value=1,
                    label="l2",
                )
            ],
            fitness=(0.90,),
        ),
        _evidence(
            evaluation_id="mid",
            generation=0,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0, penalty='l1')",
            trace_events=[
                TraceEvent(
                    method="categorical",
                    handle="LogisticRegression_penalty",
                    value=0,
                    label="l1",
                )
            ],
            fitness=(0.70,),
        ),
        _evidence(
            evaluation_id="low",
            generation=0,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0, penalty='elasticnet')",
            trace_events=[
                TraceEvent(
                    method="categorical",
                    handle="LogisticRegression_penalty",
                    value=2,
                    label="elasticnet",
                )
            ],
            fitness=(0.50,),
        ),
    )
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=evidence_window,
        surface=parameter_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    rendered = render_parameter_cards_text(
        surface=parameter_surface,
        base_model=state.base_model,
        parameter_evidence=parameter_evidence,
        prior_parameter_effects_by_algorithm={"LogisticRegression": _NO_PRIOR_EFFECTS},
        verdict_by_algorithm={"LogisticRegression": "exploit"},
        max_rendered_parameters=8,
        max_rendered_traces=5,
        numeric_value_types=build_numeric_value_types(graph=state.graph),
        evidence_window_span=generation_span(evidence_window),
    )
    assert "observed labels (success mean fitness | current probability):" in rendered
    assert "l2: 0.900 mean fitness (1 success)" in rendered
    # l2 must appear before l1 (higher fitness)
    assert rendered.index("l2: 0.900") < rendered.index("l1: 0.700")
    assert rendered.index("l1: 0.700") < rendered.index("elasticnet: 0.500")


def test_render_parameter_cards_text_maps_repr_trace_labels_to_catalog_labels() -> None:
    """Runtime traces label strings with repr; cards must still match the catalog labels."""
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=1,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    evidence_window = tuple(
        _evidence(
            evaluation_id=f"e{idx}",
            generation=0,
            pipeline_repr="TfidfVectorizer() -> LogisticRegression(C=1.0)",
            trace_events=[
                TraceEvent(
                    method="categorical",
                    handle="LogisticRegression_penalty",
                    value=1,
                    label="'l2'",
                )
            ],
            fitness=(0.90,),
        )
        for idx in range(2)
    )
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=evidence_window,
        surface=parameter_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    rendered = render_parameter_cards_text(
        surface=parameter_surface,
        base_model=state.base_model,
        parameter_evidence=parameter_evidence,
        prior_parameter_effects_by_algorithm={"LogisticRegression": _NO_PRIOR_EFFECTS},
        verdict_by_algorithm={"LogisticRegression": "exploit"},
        max_rendered_parameters=8,
        max_rendered_traces=5,
        numeric_value_types=build_numeric_value_types(graph=state.graph),
        evidence_window_span=generation_span(evidence_window),
    )
    assert "  - l2: 0.900 mean fitness (2 successes) | p=" in rendered
    assert "'l2'" not in rendered.split("Representative outcomes")[0]
    assert "  - l2: unobserved" not in rendered
    assert "  recent values: l2, l2" in rendered


def test_surface_package_reexports_public_helpers() -> None:
    assert callable(render_cluster_cards_text)


def test_render_cluster_cards_text_lists_all_cluster_algorithms() -> None:
    cluster = ClusterDescriptor(
        cluster_id="seq_of_document_to_matrix_continuous_dense",
        normalized_input_types=("seq_of_document",),
        normalized_output_type="matrix_continuous_dense",
        algorithm_ids=(
            "WrappedBaseModel00",
            "WrappedBaseModel01",
            "WrappedBaseModel02",
            "WrappedBaseModel03",
            "WrappedBaseModel04",
            "WrappedBaseModel05",
            "WrappedBaseModel06",
        ),
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=None,
        min_depth_to_end=None,
    )
    rendered = render_cluster_cards_text(
        ClusterInventorySurface(
            run_id="run-1",
            generation=0,
            clusters=(cluster,),
            max_focused_clusters=1,
        ),
        semantic_type_glossary={},
        cluster_digest={
            "window_generations": None,
            "clusters": [
                {
                    "cluster_id": cluster.cluster_id,
                    "evaluations": 0,
                    "successes": 0,
                    "failures": 0,
                    "best_fitness": None,
                    "mean_fitness": None,
                    "trajectory": [],
                    "algorithm_coverage_evaluated": 0,
                    "algorithm_coverage_total": len(cluster.algorithm_ids),
                    "algorithm_coverage_pct": 0.0,
                    "algorithm_coverage_untested": len(cluster.algorithm_ids),
                }
            ],
        },
    )

    assert "Algorithms: 7 (" in rendered
    for algorithm_id in cluster.algorithm_ids:
        assert algorithm_id in rendered
    assert "... +" not in rendered


def test_render_cluster_cards_omits_delta_block_for_single_generation_trajectory() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    inventory = _build_inventory(state=state, generation=0)
    cluster = inventory.clusters[0]

    rendered = render_cluster_cards_text(
        inventory,
        semantic_type_glossary={},
        cluster_digest={
            "window_generations": (0, 0),
            "clusters": [
                {
                    "cluster_id": cluster.cluster_id,
                    "evaluations": 20,
                    "successes": 12,
                    "failures": 8,
                    "best_fitness": 0.224,
                    "mean_fitness": 0.156,
                    "failure_attribution": {
                        "own": [],
                        "host": [],
                        "other": [],
                        "unknown": {},
                        "not_recorded": {"ERROR": 8},
                    },
                    "top_failure_messages": [],
                    "trajectory": [
                        {
                            "generation": 0,
                            "evaluations": 20,
                            "successes": 12,
                            "failures": 8,
                            "success_rate": 0.60,
                            "mean_fitness": 0.156,
                            "best_fitness": 0.224,
                        }
                    ],
                    "delta_mean_fitness": None,
                    "delta_best_fitness": None,
                    "delta_success_rate": None,
                }
            ],
        },
    )

    assert f"=== Cluster: {cluster.cluster_id} ===" in rendered
    assert "Recent trajectory (gen 0):" in rendered
    assert "- gen 0: evals=20, success=0.60, mean=0.156, best=0.224" in rendered
    assert "Raw deltas:" not in rendered
    assert "Failures (gen 0): raising step not recorded: ERROR 8" in rendered


def test_render_eligible_algorithms_text_filters_to_stage3_eligible_verdicts() -> None:
    decision = AlgorithmAssessmentDecision(
        reasoning="LogisticRegression and MultinomialNB remain the only eligible targets.",
        cluster_id="test_cluster",
        algorithm_assessments=(
            AlgorithmAssessment(
                algorithm_id="LogisticRegression",
                verdict="explore",
                strength="moderate",
                confidence=0.7,
                rationale="Baseline linear model that typically performs well on text classification.",
            ),
            AlgorithmAssessment(
                algorithm_id="LinearSVC",
                verdict="avoid",
                strength="strong",
                confidence=0.8,
                rationale="Weak local evidence.",
            ),
            AlgorithmAssessment(
                algorithm_id="MultinomialNB",
                verdict="rescue",
                strength="weak",
                confidence=0.6,
                rationale="Likely repairable by avoiding the unstable smoothing region.",
            ),
        ),
        algorithm_assessment_summary="Stage 2 summary.",
        confidence=0.7,
    )

    rendered = render_eligible_algorithms_text(decision)

    assert "- LogisticRegression (explore):" in rendered
    assert "- MultinomialNB (rescue):" in rendered
    assert "LinearSVC" not in rendered


def test_build_parameter_evidence_projection_uses_target_schema_for_kinds() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=1,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=(
            _evidence(
                evaluation_id="eval-0",
                generation=0,
                pipeline_repr="A() -> LogisticRegression(C=1.0, penalty='l2')",
                trace_events=[
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=1,
                        label="l2",
                    ),
                    TraceEvent(
                        method="numeric",
                        handle="LogisticRegression_C",
                        value=1.0,
                    ),
                ],
            ),
        ),
        surface=parameter_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    categorical = parameter_evidence["categorical"]
    numeric = parameter_evidence["numeric"]
    by_algorithm = parameter_evidence["by_algorithm"]

    assert "LogisticRegression_penalty" in categorical
    assert categorical["LogisticRegression_penalty"]["observed_labels"] == {"l2": 1}
    assert "LogisticRegression_penalty" not in numeric
    assert "LogisticRegression" in by_algorithm
    assert by_algorithm["LogisticRegression"]["categorical"][
        "LogisticRegression_penalty"
    ]["observed_labels"] == {"l2": 1}


def test_render_parameter_cards_text_group_targets_by_algorithm() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=1,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=(
            _evidence(
                evaluation_id="eval-success-0",
                generation=0,
                pipeline_repr=(
                    "TfidfVectorizer(norm='l2', use_idf=True) -> "
                    "LogisticRegression(C=1.5, penalty='l2', fit_intercept=False)"
                ),
                trace_events=[
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=1,
                        label="l2",
                    ),
                    TraceEvent(
                        method="numeric",
                        handle="LogisticRegression_C",
                        value=1.5,
                    ),
                    TraceEvent(
                        method="boolean",
                        handle="LogisticRegression_fit_intercept",
                        value=False,
                    ),
                ],
                fitness=(0.88,),
            ),
            _evidence(
                evaluation_id="eval-success-1",
                generation=0,
                pipeline_repr=(
                    "CountVectorizer(norm='l1', use_idf=False) -> "
                    "LogisticRegression(C=0.5, penalty='l1', fit_intercept=False)"
                ),
                trace_events=[
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=0,
                        label="l1",
                    ),
                    TraceEvent(
                        method="numeric",
                        handle="LogisticRegression_C",
                        value=0.5,
                    ),
                    TraceEvent(
                        method="boolean",
                        handle="LogisticRegression_fit_intercept",
                        value=False,
                    ),
                ],
                fitness=(0.87,),
            ),
            _evidence(
                evaluation_id="eval-success-2",
                generation=0,
                pipeline_repr=(
                    "HashingVectorizer(norm='l2') -> "
                    "LogisticRegression(C=4.0, penalty='elasticnet', fit_intercept=True)"
                ),
                trace_events=[
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=2,
                        label="elasticnet",
                    ),
                    TraceEvent(
                        method="numeric",
                        handle="LogisticRegression_C",
                        value=4.0,
                    ),
                    TraceEvent(
                        method="boolean",
                        handle="LogisticRegression_fit_intercept",
                        value=True,
                    ),
                ],
                fitness=(0.59,),
            ),
            _evidence(
                evaluation_id="eval-failure-oom",
                generation=0,
                pipeline_repr=(
                    "TfidfVectorizer(norm='none', use_idf=True) -> "
                    "LogisticRegression(C=8.0, penalty='elasticnet', fit_intercept=False)"
                ),
                trace_events=[
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=2,
                        label="elasticnet",
                    ),
                    TraceEvent(
                        method="numeric",
                        handle="LogisticRegression_C",
                        value=8.0,
                    ),
                    TraceEvent(
                        method="boolean",
                        handle="LogisticRegression_fit_intercept",
                        value=False,
                    ),
                ],
                status="OOM",
                fitness=None,
                error_message=(
                    "Peak memory 3.2 GiB exceeded 2.0 GiB limit during "
                    "LogisticRegression fit."
                ),
            ),
            _evidence(
                evaluation_id="eval-failure-timeout",
                generation=0,
                pipeline_repr=(
                    "CountVectorizer(norm='l2', use_idf=True) -> "
                    "LogisticRegression(C=10.0, penalty='l1', fit_intercept=False)"
                ),
                trace_events=[
                    TraceEvent(
                        method="categorical",
                        handle="LogisticRegression_penalty",
                        value=0,
                        label="l1",
                    ),
                    TraceEvent(
                        method="numeric",
                        handle="LogisticRegression_C",
                        value=10.0,
                    ),
                    TraceEvent(
                        method="boolean",
                        handle="LogisticRegression_fit_intercept",
                        value=False,
                    ),
                ],
                status="TIMEOUT",
                fitness=None,
                error_message=(
                    "Evaluation exceeded 180.0s timeout while scoring "
                    "CountVectorizer pipeline."
                ),
            ),
        ),
        surface=parameter_surface,
        eligible_algorithm_ids=("LogisticRegression",),
        attribute_failures=True,
    )

    rendered = render_parameter_cards_text(
        surface=parameter_surface,
        base_model=state.base_model,
        parameter_evidence=parameter_evidence,
        prior_parameter_effects_by_algorithm={"LogisticRegression": _NO_PRIOR_EFFECTS},
        verdict_by_algorithm={"LogisticRegression": "explore"},
        max_rendered_parameters=8,
        max_rendered_traces=10,
        numeric_value_types=build_numeric_value_types(graph=state.graph),
        evidence_window_span=(0, 0),
    )

    assert "=== Eligible algorithm: LogisticRegression ===" in rendered
    assert "Stage-2 verdict: explore" in rendered
    assert "Algorithm trajectory (gen 0):" in rendered
    assert "- gen 0: evals=5, success=0.60, mean=0.780, best=0.880" in rendered
    assert "Raw deltas:" not in rendered
    assert "Representative outcomes (examples" in rendered
    assert (
        "  - gen 0: success, fitness=0.880, pipeline=TfidfVectorizer(norm='l2', "
        "use_idf=True) -> LogisticRegression(C=1.5, penalty='l2', fit_intercept=False)"
        in rendered
    )
    assert (
        "  - gen 0: success, fitness=0.870, pipeline=CountVectorizer(norm='l1', "
        "use_idf=False) -> LogisticRegression(C=0.5, penalty='l1', fit_intercept=False)"
        in rendered
    )
    assert (
        "  - gen 0: success, fitness=0.590, pipeline=HashingVectorizer(norm='l2') -> "
        "LogisticRegression(C=4.0, penalty='elasticnet', fit_intercept=True)"
        in rendered
    )
    assert (
        "  - gen 0: failure (OOM, raising step not recorded: Peak memory 3.2 GiB "
        "exceeded 2.0 GiB limit during LogisticRegression fit.), "
        "pipeline=TfidfVectorizer(norm='none', use_idf=True) -> "
        "LogisticRegression(C=8.0, penalty='elasticnet', fit_intercept=False)"
        in rendered
    )
    assert (
        "  - gen 0: failure (TIMEOUT, raising step not recorded: Evaluation exceeded "
        "180.0s timeout while scoring CountVectorizer pipeline.), "
        "pipeline=CountVectorizer(norm='l2', use_idf=True) -> "
        "LogisticRegression(C=10.0, penalty='l1', fit_intercept=False)" in rendered
    )
    assert rendered.index("Algorithm trajectory (gen 0):") < rendered.index(
        "Categorical targets:"
    )
    assert "Categorical targets:" in rendered
    assert "- LogisticRegression_penalty" in rendered
    assert "observed labels (success mean fitness | current probability):" in rendered
    assert "l2: 0.880 mean fitness (1 success)" in rendered
    assert "l1: 0.870 mean fitness (1 success)" in rendered
    assert "elasticnet: 0.590 mean fitness (1 success)" in rendered
    assert "p=0.33" in rendered
    assert "Numeric targets:" in rendered
    assert "- LogisticRegression_C (float)" in rendered
    assert "observed: count=5, mean=4.8" in rendered
    assert (
        "  sampling distribution: Gaussian mean=5.05, dev=1.65 "
        "(initial, not yet updated)" in rendered
    )
    assert "  declared range: [0.1, 10]" in rendered
    assert "Boolean targets:" in rendered
    assert "observed: false (4), true (1)" in rendered
    assert rendered.endswith(f"\n{_NO_PRIOR_EFFECTS}")


def test_render_parameter_cards_text_renders_learned_numeric_distribution() -> None:
    """A learned numeric prior renders as the sampling distribution, with no warning."""
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    state.base_model.set_numeric("LogisticRegression_C", mean=6.34, dev=0.0)
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=1,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=(),
        surface=parameter_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    rendered = render_parameter_cards_text(
        surface=parameter_surface,
        base_model=state.base_model,
        parameter_evidence=parameter_evidence,
        prior_parameter_effects_by_algorithm={"LogisticRegression": _NO_PRIOR_EFFECTS},
        verdict_by_algorithm={"LogisticRegression": "exploit"},
        max_rendered_parameters=8,
        max_rendered_traces=4,
        numeric_value_types=build_numeric_value_types(graph=state.graph),
        evidence_window_span=None,
    )

    assert "  sampling distribution: Gaussian mean=6.34, dev=0\n" in rendered
    assert "Decision warning" not in rendered
    assert "Current state" not in rendered


def test_filter_prior_realized_effects_lines_rewrites_global_header_for_local_cards() -> (
    None
):
    lines = filter_prior_realized_effects_lines(
        prior_realized_effects_text=(
            "Prior generation (gen 0) realized effects — 17 touched targets:\n"
            "- LogisticRegression_C: moderate numeric prior"
            " → mean 5.05→1, dev 1.65→0.5"
            " (outcome: effect realized)\n"
            "- MLPClassifier_alpha: moderate numeric prior"
            " → mean 0.000505→0.0001, dev 0.000165→5e-05"
            " (outcome: effect realized)"
        ),
        owner="LogisticRegression",
    )

    assert lines == [
        "Prior generation (gen 0) local realized effects:",
        "- LogisticRegression_C: moderate numeric prior"
        " → mean 5.05→1, dev 1.65→0.5"
        " (outcome: effect realized)",
    ]


def test_render_pipeline_trace_line_compacts_nested_pipeline_json() -> None:
    rendered = render_pipeline_trace_line(
        {
            "generation": 2,
            "status": "OOM",
            "fitness": [],
            "pipeline_repr": "fallback unavailable",
            "pipeline_json": _pipeline_json(
                (
                    "NltkPreprocessedVectorizer",
                    {
                        "stemmer": {
                            "algorithm": "hypergoal_nltk._generated.ARLSTem2",
                            "params": {"language": "swedish"},
                        }
                    },
                ),
                (
                    "CategoricalNB",
                    {"alpha": 6.413452711576479},
                ),
            ),
            "error_message": (
                "Peak memory 2.4 GiB exceeded 2.0 GiB limit while fitting "
                "CategoricalNB on dense features."
            ),
        },
        owner="CategoricalNB",
        local_view="stage3",
    )

    assert "hypergoal_nltk._generated" not in rendered
    assert "ARLSTem2(language='swedish')" in rendered
    assert "alpha=6.41" in rendered
    assert (
        "failure (OOM, Peak memory 2.4 GiB exceeded 2.0 GiB limit while fitting "
        "CategoricalNB on dense features.)" in rendered
    )


def test_render_pipeline_trace_line_falls_back_to_unknown_cause_without_error_detail() -> (
    None
):
    rendered = render_pipeline_trace_line(
        {
            "generation": 2,
            "status": "ERROR",
            "fitness": [],
            "pipeline_repr": "fallback unavailable",
            "pipeline_json": _pipeline_json(
                ("LogisticRegression", {"C": 1.0, "penalty": "l2"}),
            ),
        },
        owner="LogisticRegression",
        local_view="stage2",
    )

    assert "failure (ERROR, pipeline-level cause unknown)" in rendered


def test_render_pipeline_trace_line_stage2_omits_cluster_input_signature() -> None:
    rendered = render_pipeline_trace_line(
        {
            "generation": 4,
            "status": "SUCCESS",
            "fitness": (0.87,),
            "pipeline_repr": "fallback unavailable",
            "pipeline_json": _pipeline_json(
                ("StandardScaler", {}),
                ("LogisticRegression", {"C": 1.0, "penalty": "l2"}),
            ),
        },
        owner="LogisticRegression",
        stage2_input_signature="matrix_continuous_dense + target_of_vector_categorical",
        local_view="stage2",
    )

    assert rendered == (
        "gen 4: success, fitness=0.870, pipeline=LogisticRegression(C=1, penalty='l2')"
    )


def test_render_parameter_cards_text_is_exhaustive_for_targets_traces_and_legal_labels() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=1,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=(
            _evidence(
                evaluation_id="eval-0",
                generation=0,
                pipeline_repr="A() -> LogisticRegression(C=1.0, penalty='l2')",
            ),
            _evidence(
                evaluation_id="eval-1",
                generation=1,
                pipeline_repr="B() -> LogisticRegression(C=1.0, penalty='l2')",
            ),
            _evidence(
                evaluation_id="eval-2",
                generation=2,
                pipeline_repr="C() -> LogisticRegression(C=1.0, penalty='l2')",
            ),
        ),
        surface=parameter_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    rendered = render_parameter_cards_text(
        surface=parameter_surface,
        base_model=state.base_model,
        parameter_evidence=parameter_evidence,
        prior_parameter_effects_by_algorithm={"LogisticRegression": _NO_PRIOR_EFFECTS},
        verdict_by_algorithm={"LogisticRegression": "explore"},
        max_rendered_parameters=1,
        max_rendered_traces=1,
        numeric_value_types=build_numeric_value_types(graph=state.graph),
        evidence_window_span=(0, 2),
    )

    assert (
        "  - gen 2: success, fitness=0.800, pipeline=C() -> LogisticRegression(C=1.0, penalty='l2')"
        in rendered
    )
    assert (
        "  - gen 1: success, fitness=0.800, pipeline=B() -> LogisticRegression(C=1.0, penalty='l2')"
        in rendered
    )
    assert (
        "  - gen 0: success, fitness=0.800, pipeline=A() -> LogisticRegression(C=1.0, penalty='l2')"
        in rendered
    )
    assert "... 1 more traces omitted by trace budget." not in rendered
    assert "- LogisticRegression_penalty" in rendered
    assert "- LogisticRegression_C" in rendered
    assert "- LogisticRegression_fit_intercept" in rendered
    assert "  remaining legal labels (current probability):" in rendered
    assert "  - l1: unobserved | p=0.33" in rendered
    assert "  - elasticnet: unobserved | p=0.33" in rendered


def test_hierarchical_parameter_refinement_rejects_algorithm_global_targets() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Invalid target must be rejected explicitly.",
            "categorical_actions": [
                {
                    "target": "__ALGORITHM_GLOBAL__",
                    "option_label": "LogisticRegression",
                    "intent": "prefer",
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Not allowed here.",
                }
            ],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Invalid summary.",
            "confidence": 0.5,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )
    assert decision.actions == ()
    assert decision.rejected_actions[0].reason == "forbidden_target"


def test_hierarchical_parameter_refinement_parses_family_arrays_in_canonical_order() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Each action family contributes one canonical proposal.",
            "categorical_actions": [
                {
                    "target": "LogisticRegression_penalty",
                    "option_label": "l2",
                    "intent": "prefer",
                    "strength": "moderate",
                    "confidence": 0.81,
                    "rationale": "Stay on the strongest penalty.",
                }
            ],
            "numeric_prior_actions": [
                {
                    "target": "LogisticRegression_C",
                    "mean": 1.0,
                    "dev": 0.25,
                    "strength": "weak",
                    "confidence": 0.74,
                    "rationale": "Keep C close to the recent optimum.",
                }
            ],
            "numeric_diversify_actions": [],
            "numeric_clamps": [
                {
                    "target": "LogisticRegression_C",
                    "lo": 0.1,
                    "hi": 10.0,
                    "confidence": 0.7,
                    "rationale": "Stay inside the stable numeric range.",
                }
            ],
            "boolean_prior_actions": [
                {
                    "target": "LogisticRegression_fit_intercept",
                    "p_true": 0.9,
                    "strength": "moderate",
                    "confidence": 0.78,
                    "rationale": "Intercept remains important.",
                }
            ],
            "parameter_refinement_summary": "One action from each family.",
            "confidence": 0.7,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert [action.action_type for action in decision.actions] == [
        "PreferCategorical",
        "SetNumericPrior",
        "ClampNumeric",
        "SetBooleanPrior",
    ]


def test_hierarchical_parameter_refinement_fails_fast_when_any_action_is_invalid() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "One valid action should survive one invalid action.",
            "categorical_actions": [
                {
                    "target": "LogisticRegression_penalty",
                    "option_label": "l2",
                    "intent": "prefer",
                    "strength": "strong",
                    "confidence": 0.81,
                    "rationale": "Strong text baseline.",
                }
            ],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [],
            "numeric_clamps": [
                {
                    "target": "HashingVectorizer_n_features",
                    "lo": 1024,
                    "hi": 4096,
                    "confidence": 0.75,
                    "rationale": "Off-surface target should be rejected.",
                }
            ],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Invalid actions no longer abort the stage.",
            "confidence": 0.6,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )
    assert [action.action_type for action in decision.actions] == ["PreferCategorical"]
    assert decision.rejected_actions[0].reason == "unknown_target"


def test_hierarchical_parameter_refinement_rejects_boolean_targets_in_categorical_family() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("CountVectorizer",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Boolean targets must use boolean_prior_actions.",
            "categorical_actions": [
                {
                    "target": "CountVectorizer_use_idf",
                    "option_label": "true",
                    "intent": "prefer",
                    "strength": "moderate",
                    "confidence": 0.65,
                    "rationale": "Boolean intent expressed with categorical syntax.",
                }
            ],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Boolean misuse should be rejected.",
            "confidence": 0.55,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )
    assert decision.actions == ()
    assert decision.rejected_actions[0].reason == "kind_mismatch"


def test_hierarchical_parameter_refinement_rejects_misplaced_boolean_numeric_priors() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Keep the valid numeric prior and reject the misplaced boolean target.",
            "categorical_actions": [],
            "numeric_prior_actions": [
                {
                    "target": "LogisticRegression_C",
                    "mean": 1.0,
                    "dev": 0.25,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Valid numeric target.",
                },
                {
                    "target": "LogisticRegression_fit_intercept",
                    "mean": 0.0,
                    "dev": 0.0,
                    "strength": "moderate",
                    "confidence": 0.7,
                    "rationale": "Invalid boolean target in numeric family.",
                },
            ],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Reject family mismatches.",
            "confidence": 0.6,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )
    assert [action.action_type for action in decision.actions] == ["SetNumericPrior"]
    assert decision.rejected_actions[0].details["target"] == (
        "LogisticRegression_fit_intercept"
    )
    assert decision.rejected_actions[0].reason == "kind_mismatch"


def test_hierarchical_algorithm_assessment_rejects_out_of_range_confidence() -> None:
    decision = parse_algorithm_assessment_payload(
        payload={
            "reasoning": "Keep only valid confidence values.",
            "algorithm_assessments": [
                {
                    "algorithm_id": "LogisticRegression",
                    "verdict": "exploit",
                    "strength": "moderate",
                    "confidence": 1.2,
                    "rationale": "Invalid confidence must be dropped.",
                },
                {
                    "algorithm_id": "LinearSVC",
                    "verdict": "explore",
                    "strength": "weak",
                    "confidence": 0.6,
                    "rationale": "Valid entry should survive.",
                },
            ],
            "algorithm_assessment_summary": "Reject only the invalid entry.",
            "confidence": 0.7,
        },
        cluster_id="cluster-1",
        algorithm_ids=("LogisticRegression", "LinearSVC"),
    )

    assert [item.algorithm_id for item in decision.algorithm_assessments] == [
        "LinearSVC"
    ]
    assert decision.rejected_assessments[0].reason == "invalid_confidence"


def test_hierarchical_parameter_refinement_rejects_unknown_option_labels() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Reject labels outside the shipped option catalog.",
            "categorical_actions": [
                {
                    "target": "LogisticRegression_penalty",
                    "option_label": "bogus-penalty",
                    "intent": "prefer",
                    "strength": "moderate",
                    "confidence": 0.6,
                    "rationale": "Not a legal option for this test surface.",
                }
            ],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Invalid label should be recorded only.",
            "confidence": 0.5,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert decision.actions == ()
    assert decision.rejected_actions[0].reason == "unknown_option_label"


def test_hierarchical_parameter_refinement_accepts_numeric_diversify_actions() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Flatten the collapsed C region for one generation.",
            "categorical_actions": [],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [
                {
                    "target": "LogisticRegression_C",
                    "lo": 0.5,
                    "hi": 5.0,
                    "strength": "moderate",
                    "confidence": 0.81,
                    "rationale": "Recent widen attempts re-collapsed immediately.",
                }
            ],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Diversified LogisticRegression_C for one generation.",
            "confidence": 0.81,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert len(decision.actions) == 1
    diversify = decision.actions[0]
    assert diversify.action_type == "DiversifyNumericPrior"
    assert diversify.target == "LogisticRegression_C"
    assert diversify.lo == pytest.approx(0.5)
    assert diversify.hi == pytest.approx(5.0)


def test_hierarchical_parameter_refinement_rejects_numeric_prior_mean_oob() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Out-of-range means must be dropped locally.",
            "categorical_actions": [],
            "numeric_prior_actions": [
                {
                    "target": "LogisticRegression_C",
                    "mean": 101.0,
                    "dev": 0.25,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Outside the legal mean range.",
                }
            ],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Reject out-of-bounds numeric prior.",
            "confidence": 0.6,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert decision.actions == ()
    assert decision.rejected_actions[0].reason == "mean_oob"


def test_hierarchical_parameter_refinement_rejects_invalid_numeric_clamp() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Invalid clamps must be dropped locally.",
            "categorical_actions": [],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [],
            "numeric_clamps": [
                {
                    "target": "LogisticRegression_C",
                    "lo": 3.0,
                    "hi": 1.0,
                    "confidence": 0.7,
                    "rationale": "Inverted clamp bounds are invalid.",
                }
            ],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Reject invalid clamp bounds.",
            "confidence": 0.6,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert decision.actions == ()
    assert decision.rejected_actions[0].reason == "invalid_clamp"


def test_hierarchical_parameter_refinement_rejects_boolean_prior_probability_oob() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Out-of-range boolean priors must be dropped locally.",
            "categorical_actions": [],
            "numeric_prior_actions": [],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [
                {
                    "target": "LogisticRegression_fit_intercept",
                    "p_true": 1.2,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Outside the legal probability range.",
                }
            ],
            "parameter_refinement_summary": "Reject out-of-bounds boolean prior.",
            "confidence": 0.6,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert decision.actions == ()
    assert decision.rejected_actions[0].reason == "p_true_oob"


def test_hierarchical_parameter_refinement_keeps_valid_actions_when_one_entry_has_invalid_confidence() -> (
    None
):
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    decision = parse_parameter_refinement_payload(
        payload={
            "reasoning": "Keep the valid action and reject only the bad confidence.",
            "categorical_actions": [
                {
                    "target": "LogisticRegression_penalty",
                    "option_label": "l2",
                    "intent": "prefer",
                    "strength": "moderate",
                    "confidence": 1.3,
                    "rationale": "Invalid confidence should be dropped.",
                }
            ],
            "numeric_prior_actions": [
                {
                    "target": "LogisticRegression_C",
                    "mean": 1.0,
                    "dev": 0.25,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Valid numeric prior should survive.",
                }
            ],
            "numeric_diversify_actions": [],
            "numeric_clamps": [],
            "boolean_prior_actions": [],
            "parameter_refinement_summary": "Keep only the valid action.",
            "confidence": 0.6,
        },
        cluster_id="test_cluster",
        surface=parameter_surface,
    )

    assert [action.action_type for action in decision.actions] == ["SetNumericPrior"]
    assert decision.rejected_actions[0].reason == "invalid_confidence"


def test_hierarchical_compiled_preflight_filters_invalid_actions() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )
    final_surface = build_final_action_surface(
        full_surface=full_surface,
        algorithm_ids=("LogisticRegression",),
        parameter_surface=parameter_surface,
        max_actions=8,
    )

    preflight = _preflight_compiled_hierarchical_envelope(
        envelope_payload={
            "schema_version": "hyperpriors.action_envelope",
            "run_id": state.run_id,
            "generation": 0,
            "actions": [
                {
                    "type": "PreferCategorical",
                    "chunk_id": "tier1.global",
                    "target": "__ALGORITHM_GLOBAL__",
                    "option_idx": 3,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Keep the algorithm in play.",
                },
                {
                    "type": "SetNumericPrior",
                    "chunk_id": "tier1.global",
                    "target": "LogisticRegression_C",
                    "mean": 101.0,
                    "dev": 0.25,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Invalid mean must be dropped.",
                },
            ],
            "constraints": [],
            "notes": None,
        },
        final_surface=final_surface,
    )

    assert preflight.filtering_applied is True
    assert [action["type"] for action in preflight.envelope_payload["actions"]] == [
        "PreferCategorical"
    ]


def test_render_parameter_target_inventory_uses_visible_targets() -> None:
    state = _make_state(
        run_root=Path("/tmp/hierarchical-test"),
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
    )
    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    parameter_surface = build_parameter_refinement_surface(
        full_surface=full_surface,
        eligible_algorithm_ids=("LogisticRegression",),
    )

    inventory = render_parameter_target_inventory_text(surface=parameter_surface)
    assert "=== Algorithm: LogisticRegression ===" in inventory
    assert "Categorical targets:" in inventory
    assert "- LogisticRegression_penalty" in inventory
    assert "Numeric targets:" in inventory
    assert "Boolean targets:" in inventory
    assert "HashingVectorizer_n_features" not in inventory


def test_hierarchical_memory_is_loaded_from_prior_generation_artifacts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts" / "hyperpriors"
    (root / "gen_0000" / "generation_memory").mkdir(parents=True)
    (root / "gen_0002" / "generation_memory").mkdir(parents=True)
    (root / "gen_0000" / "generation_memory" / "decision.json").write_text(
        json.dumps({"continuity_summary": "gen0", "best_so_far_fitness": 0.75}) + "\n",
        encoding="utf-8",
    )
    (root / "gen_0002" / "generation_memory" / "decision.json").write_text(
        json.dumps({"continuity_summary": "gen2", "best_so_far_fitness": 0.88}) + "\n",
        encoding="utf-8",
    )

    result = load_prior_memories(
        artifacts_root=tmp_path / "artifacts",
        generation=3,
        limit=2,
    )
    assert result == (
        PriorMemoryEntry(
            generation=0,
            summary="gen0",
            observed_generation=None,
            generation_best_fitness=None,
            best_so_far_fitness=0.75,
        ),
        PriorMemoryEntry(
            generation=2,
            summary="gen2",
            observed_generation=1,
            generation_best_fitness=None,
            best_so_far_fitness=0.88,
        ),
    )


def test_hierarchical_memory_window_ignores_missing_prior_generations(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts" / "hyperpriors"
    (root / "gen_0001" / "generation_memory").mkdir(parents=True)
    (root / "gen_0001" / "generation_memory" / "decision.json").write_text(
        json.dumps({"continuity_summary": "gen1"}) + "\n",
        encoding="utf-8",
    )

    result = load_prior_memories(
        artifacts_root=tmp_path / "artifacts",
        generation=4,
        limit=3,
    )
    assert result == (
        PriorMemoryEntry(
            generation=1,
            summary="gen1",
            observed_generation=0,
            generation_best_fitness=None,
            best_so_far_fitness=None,
        ),
    )


def test_render_prior_memories_labels_decision_and_observed_generation() -> None:
    rendered = _render_prior_memories(
        (
            PriorMemoryEntry(generation=0, summary="cold start"),
            PriorMemoryEntry(
                generation=1,
                summary="first adjustment",
                observed_generation=0,
                generation_best_fitness=0.2104,
                best_so_far_fitness=0.2104,
            ),
            PriorMemoryEntry(
                generation=2,
                summary="second adjustment",
                observed_generation=1,
                generation_best_fitness=0.2367,
                best_so_far_fitness=0.2367,
            ),
        ),
        current_generation=3,
        objective_name="f1_macro",
    )

    assert rendered.splitlines() == [
        "Showing decision gens 0–2 of 3:",
        "- [decision gen 0 | no prior evidence] cold start",
        "- [decision gen 1 | after observing gen 0: generation best f1_macro=0.210, "
        "best-so-far=0.210] first adjustment",
        "- [decision gen 2 | after observing gen 1: generation best f1_macro=0.237, "
        "best-so-far=0.237 (+0.026)] second adjustment",
    ]


def test_hierarchical_generation_memory_payload_rejects_invalid_continuity_summary() -> (
    None
):
    with pytest.raises(Exception, match="non-empty string"):
        validate_generation_memory_payload(
            payload={
                "reasoning": "Need a usable summary.",
                "continuity_summary": "   ",
            },
            cluster_assessment_summary="stage1",
            algorithm_assessment_summary="stage2",
            parameter_refinement_summary="stage3",
        )

    with pytest.raises(Exception, match="runtime-owned tokens"):
        validate_generation_memory_payload(
            payload={
                "reasoning": "The summary leaks runtime-owned tokens.",
                "continuity_summary": "Do not forget chunk_id=abc",
            },
            cluster_assessment_summary="stage1",
            algorithm_assessment_summary="stage2",
            parameter_refinement_summary="stage3",
        )


def test_resolve_generation_memory_writes_effect_and_delta_context_to_input_artifact(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=False,
    )
    state = _make_state(
        run_root=tmp_path,
        config=config,
        generations=(
            Generation(
                number=0,
                evidence=(
                    _evidence(
                        evaluation_id="g0-e0",
                        generation=0,
                        pipeline_repr="CountVectorizer() -> LogisticRegression(C=1.0)",
                        fitness=(0.21,),
                    ),
                ),
            ),
            Generation(
                number=1,
                evidence=(
                    _evidence(
                        evaluation_id="g1-e0",
                        generation=1,
                        pipeline_repr="CountVectorizer() -> LogisticRegression(C=1.0)",
                        fitness=(0.24,),
                    ),
                    _evidence(
                        evaluation_id="g1-e1",
                        generation=1,
                        pipeline_repr="OpaqueLegacyReprWithoutCallableSyntax",
                        pipeline_json=_pipeline_json(
                            ("DocumentLowerer", {}),
                            ("LogisticRegression", {"C": 1.0}),
                        ),
                        fitness=(0.20,),
                    ),
                ),
            ),
        ),
    )
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0002"
    prior_final_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001" / "final"
    prior_final_dir.mkdir(parents=True, exist_ok=True)
    (prior_final_dir / "effective_policy_effects.json").write_text(
        json.dumps(
            {
                "schema_version": "hyperpriors.effective_policy_effects",
                "run_id": "hierarchical-test-run",
                "generation": 1,
                "created_at_utc": "2026-01-01T00:00:00Z",
                "strategy": "hierarchical",
                "touched_targets": 2,
                "effects": [
                    _recorded_effect(
                        target="__ALGORITHM_GLOBAL__",
                        effect_kind="categorical_odds_shift",
                        option_idx=2,
                        option_label="LogisticRegression",
                        base_probability=0.35,
                        effective_probability=0.42,
                        odds_ratio_shift=1.34,
                        minimum_effect_target=3.0,
                        minimum_effect_achieved=False,
                    ),
                    _recorded_effect(
                        target="LogisticRegression_C",
                        effect_kind="numeric_prior_shift",
                        base_summary={"mean": 1.0, "dev": 0.4},
                        effective_summary={"mean": 1.5, "dev": 0.2},
                        minimum_effect_target=1.0,
                        minimum_effect_achieved=True,
                    ),
                ],
            }
        ),
        encoding="utf-8",
    )
    (prior_final_dir / "action_envelope.json").write_text(
        json.dumps(
            {
                "schema_version": "hyperpriors.action_envelope",
                "run_id": "hierarchical-test-run",
                "generation": 1,
                "notes": None,
                "constraints": [],
                "actions": [
                    {
                        "type": "SetNumericPrior",
                        "chunk_id": "tier1.global",
                        "target": "LogisticRegression_C",
                        "mean": 1.5,
                        "dev": 0.2,
                        "strength": "moderate",
                        "confidence": 0.7,
                        "rationale": "Center C on the best observed region.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Best-so-far rose by 0.03 (gen 0 → gen 1).",
                "continuity_summary": "Best-so-far rose by 0.03 before this generation's decisions, and the focused region still has untested algorithms.",
            }
        ]
    )
    stage_executor = HierarchicalStageExecutor(
        config=config,
        runtime_config=_llm_runtime_config(),
        executor=StructuredOutputExecutor(
            gateway=gateway,
            require_structured_outputs=True,
            require_json_schema=True,
            max_prompt_chars=None,
            max_repair_attempts=0,
        ),
    )

    record = resolve_generation_memory(
        stage_executor=stage_executor,
        state=state,
        common_prompt_vars={
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "f1_macro",
            "objective_directions": "maximize",
            **render_hierarchical_prompt_contract_sections(stage="generation_memory"),
        },
        prior_memories=(),
        generation=2,
        gen_dir=gen_dir,
        now="2026-04-04T10:47:00Z",
        cluster_assessment_summary="Focused the classifier cluster.",
        algorithm_assessment_summary="Explored LogisticRegression.",
        parameter_refinement_summary="Adjusted LogisticRegression_C.",
        cluster_trajectory_digest_text="cluster digest",
        algorithm_trajectory_digest_text="algorithm digest",
        algorithm_coverage_text="Algorithm coverage in focused clusters:\ncluster_a:\n  Evaluated: 1 of 3 (33%) — LogisticRegression\n  Untested (2): DocumentLowerer, LinearSVC",
        nested_algorithm_ids=frozenset(),
        observed_generation=1,
        generation_best_fitness=0.24,
        best_so_far_fitness=0.24,
    )

    assert record.continuity_summary.startswith("Best-so-far rose by 0.03")
    input_payload = json.loads(
        (gen_dir / "generation_memory" / "input.json").read_text(encoding="utf-8")
    )
    assert input_payload["prior_realized_effects_text"] == (
        "Prior generation (gen 1) parameter-level effects (1):\n"
        "- LogisticRegression_C: moderate numeric prior, requested mean 1.5, dev 0.2"
        " → sampling mean 1→1.5, dev 0.4→0.2"
    )
    assert input_payload["algorithm_effect_history_text"] == (
        "Algorithm odds requests in gens 0–1, most recently requested first "
        "(1 algorithm):\n"
        "- LogisticRegression: gen 1: 2 of 2 evals | requested odds ×3 (moderate)"
    )
    assert input_payload["parameter_effect_history_text"] == (
        "Parameter-level effects in gens 0–1, newest first (1):\n"
        "- gen 1 LogisticRegression_C: moderate numeric prior"
    )
    assert "generation_outcome_deltas_text" in input_payload
    assert (
        "best-so-far delta vs previous completed generation"
        in input_payload["generation_outcome_deltas_text"]
    )


def test_hierarchical_cluster_failures_abort_generation_and_suppress_final_outputs(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    inventory = _build_inventory(state=state, generation=0)
    focused_ids = [cluster.cluster_id for cluster in inventory.clusters[:2]]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Two clusters show signal; third excluded.",
                "focused_clusters": [
                    {
                        "cluster_id": focused_ids[0],
                        "priority_ratio": 0.6,
                        "rationale": "Primary focus.",
                    },
                    {
                        "cluster_id": focused_ids[1],
                        "priority_ratio": 0.4,
                        "rationale": "Secondary focus.",
                    },
                ],
                "exploratory_clusters": [],
                "excluded_clusters": [
                    {
                        "cluster_id": inventory.clusters[2].cluster_id,
                        "rationale": "Excluded.",
                    }
                ],
                "cluster_assessment_summary": "Focused two clusters.",
                "confidence": 0.8,
            },
            {
                "reasoning": "First algorithm shows strong fit.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": inventory.clusters[0].algorithm_ids[0],
                        "verdict": "exploit",
                        "strength": "strong",
                        "confidence": 0.8,
                        "rationale": "Strong local fit.",
                    }
                ],
                "algorithm_assessment_summary": "Cluster A summary.",
                "confidence": 0.8,
            },
            {},
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime = _llm_runtime_config()

    with pytest.raises(
        HyperpriorsSchemaValidationError, match="stage=algorithm_assessment"
    ):
        resolve_strategy(
            config,
            llm_runtime_config=llm_runtime,
            llm_executor=executor,
        ).propose(state, GenerationState(number=0), 0)

    final_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "final"
    assert not (final_dir / "validation_report.json").exists()
    assert not (final_dir / "action_envelope.json").exists()
    assert (
        tmp_path
        / "artifacts"
        / "hyperpriors"
        / "gen_0000"
        / f"cluster_{focused_ids[1]}"
        / "algorithm_assessment"
        / "failure.json"
    ).exists()


def test_hierarchical_transport_failure_writes_raw_payload_and_failure_json(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    raw_payload = "provider returned a malformed envelope"

    @dataclass
    class _TransportFailingGateway(LLMGateway):
        def __post_init__(self) -> None:
            self.requests: list[LLMRequest] = []

        def capability_profile(self) -> CapabilityProfile:
            return CapabilityProfile(
                supports_structured_outputs=True,
                supports_json_schema=True,
                requires_api_key=False,
                backend_name="stub",
            )

        def generate_structured(
            self,
            request: LLMRequest,
            response_schema: dict[str, object],
        ) -> LLMResponse:
            _ = response_schema
            self.requests.append(request)
            raise HyperpriorsTransportError(
                "malformed provider envelope",
                details={
                    "provider_profile": "fireworks",
                    "transport_error_kind": "malformed_response_envelope",
                },
                raw_content=raw_payload,
            )

    gateway = _TransportFailingGateway()
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    with pytest.raises(
        HyperpriorsTransportError, match="stage=cluster_assessment"
    ) as exc:
        resolve_strategy(
            config,
            llm_runtime_config=_llm_runtime_config(),
            llm_executor=executor,
        ).propose(state, GenerationState(number=0), 0)

    stage_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "cluster_assessment"
    )
    assert (stage_dir / "llm_response_raw.txt").read_text(
        encoding="utf-8"
    ) == raw_payload
    failure = json.loads((stage_dir / "failure.json").read_text(encoding="utf-8"))
    assert failure["error_type"] == "HyperpriorsTransportError"
    assert failure["details"]["transport_error_kind"] == "malformed_response_envelope"
    assert exc.value.raw_content == raw_payload
    assert len(gateway.requests) == 1


def _memory_stage_regression_payloads(
    state: SearchState,
) -> list[dict[str, object]]:
    """Stage-1 and Stage-2 payloads that reach the memory stage with no actions."""

    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    return [
        {
            "reasoning": "Classifier cluster is the primary focus.",
            "focused_clusters": [
                {
                    "cluster_id": classifier_cluster.cluster_id,
                    "priority_ratio": 1.0,
                    "rationale": "Classifier cluster owns the regression target.",
                }
            ],
            "exploratory_clusters": [],
            "excluded_clusters": excluded_clusters,
            "cluster_assessment_summary": "Focus the classifier cluster.",
            "confidence": 0.8,
        },
        {
            "reasoning": "No algorithm actions are needed.",
            "algorithm_assessments": [],
            "algorithm_assessment_summary": "No safe algorithm actions this generation.",
            "confidence": 0.4,
        },
    ]


@pytest.mark.parametrize(
    ("memory_payload", "rejected_by"),
    [
        pytest.param(
            {"continuity_summary": "Missing reasoning fails the response schema."},
            "HyperpriorsSchemaValidationError",
            id="schema",
        ),
        pytest.param(
            {
                "reasoning": "Carry the focus forward.",
                "continuity_summary": "Kept chunk_id=7 focused for the next generation.",
            },
            "HierarchicalStageValidationError",
            id="forbidden-token",
        ),
    ],
)
def test_hierarchical_memory_validation_failure_is_recorded_and_generation_continues(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    memory_payload: dict[str, object],
    rejected_by: str,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gateway = _SequentialGateway(
        payloads=[*_memory_stage_regression_payloads(state), memory_payload]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    strategy = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    )
    with caplog.at_level(logging.WARNING):
        envelope = strategy.propose(state, GenerationState(number=0), 0)

    assert envelope.actions == ()
    assert strategy.consume_build_request(generation=0) is not None
    memory_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "generation_memory"
    )
    assert not (memory_dir / "decision.json").exists()
    failure = json.loads((memory_dir / "failure.json").read_text(encoding="utf-8"))
    assert failure["fatal"] is False
    assert failure["error_type"] == "HierarchicalMemoryOutputRejectedError"
    assert failure["details"]["rejected_by"] == rejected_by
    assert failure["cluster_trajectory_digest_text"] == "No completed generations yet."
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "generation_memory" in record.message
    ]
    assert len(warnings) == 1
    assert (
        load_prior_memories(
            artifacts_root=tmp_path / "artifacts", generation=1, limit=5
        )
        == ()
    )


def test_hierarchical_memory_transport_failure_still_aborts_generation(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)

    @dataclass
    class _MemoryTransportFailingGateway(_SequentialGateway):
        def generate_structured(
            self,
            request: LLMRequest,
            response_schema: dict[str, object],
        ) -> LLMResponse:
            if not self.payloads:
                self.requests.append(request)
                raise HyperpriorsTransportError("provider connection reset")
            return super().generate_structured(request, response_schema)

    executor = StructuredOutputExecutor(
        gateway=_MemoryTransportFailingGateway(
            payloads=_memory_stage_regression_payloads(state)
        ),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    strategy = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    )
    with pytest.raises(HyperpriorsTransportError, match="stage=generation_memory"):
        strategy.propose(state, GenerationState(number=0), 0)

    with pytest.raises(RuntimeError, match="no pending build request"):
        strategy.consume_build_request(generation=0)
    memory_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "generation_memory"
    )
    failure = json.loads((memory_dir / "failure.json").read_text(encoding="utf-8"))
    assert "fatal" not in failure
    assert failure["error_type"] == "HyperpriorsTransportError"


def test_hierarchical_cluster_assessment_normalizes_repairable_semantic_conflicts_and_writes_artifacts(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    inventory = _build_inventory(state=state, generation=0)
    exploratory_cluster = inventory.clusters[0]
    malformed_cluster_id = "unknown_cluster"
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "   ",
                "focused_clusters": [
                    {
                        "cluster_id": malformed_cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Invalid focus entry should be dropped.",
                    }
                ],
                "exploratory_clusters": [
                    {
                        "cluster_id": exploratory_cluster.cluster_id,
                        "rationale": "  Probe this cluster with bounded budget.  ",
                    }
                ],
                "excluded_clusters": [],
                "cluster_assessment_summary": "   ",
                "confidence": 0.8,
            },
            {
                "reasoning": "No algorithm actions are needed.",
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "No safe algorithm actions this generation.",
                "confidence": 0.4,
            },
            {
                "reasoning": "No cross-cluster changes are worth carrying forward.",
                "continuity_summary": "No memory updates beyond the corrected Stage-1 routing.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=1,
    )

    envelope = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    assert envelope.actions == ()
    assert len(gateway.requests) == 3
    stage_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "cluster_assessment"
    )
    raw_response = json.loads(
        (stage_dir / "llm_response.json").read_text(encoding="utf-8")
    )
    assert raw_response["focused_clusters"][0]["cluster_id"] == malformed_cluster_id
    assert raw_response["reasoning"] == "   "
    normalized_response = json.loads(
        (stage_dir / "llm_response_normalized.json").read_text(encoding="utf-8")
    )
    assert normalized_response["focused_clusters"] == []
    assert normalized_response["exploratory_clusters"] == [
        {
            "cluster_id": exploratory_cluster.cluster_id,
            "rationale": "Probe this cluster with bounded budget.",
        }
    ]
    assert normalized_response["reasoning"] == (
        "Runtime normalization synthesized this field because the model left it blank."
    )
    normalization_report = json.loads(
        (stage_dir / "llm_normalization_report.json").read_text(encoding="utf-8")
    )
    assert normalization_report["dropped_unknown_entries"][0]["cluster_id"] == (
        malformed_cluster_id
    )
    response_meta = json.loads(
        (stage_dir / "llm_response_meta.json").read_text(encoding="utf-8")
    )
    assert response_meta["repair_attempts"] == 0


def test_hierarchical_cluster_assessment_repairs_schema_invalid_outputs(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    inventory = _build_inventory(state=state, generation=0)
    malformed_cluster_id = f"{classifier_cluster.cluster_id}_to_vector_categorical"
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this repair regression.",
        }
        for cluster in inventory.clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": {
                    "cluster_id": malformed_cluster_id,
                    "priority_ratio": 1.0,
                    "rationale": "Broken container shape should trigger schema repair.",
                },
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the regression target.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "No algorithm actions are needed.",
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "No safe algorithm actions this generation.",
                "confidence": 0.4,
            },
            {
                "reasoning": "No cross-cluster changes are worth carrying forward.",
                "continuity_summary": "No memory updates beyond the repaired Stage-1 payload.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=1,
    )

    envelope = resolve_strategy(
        config,
        llm_runtime_config=dataclasses.replace(
            _llm_runtime_config(), reasoning_effort="low"
        ),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    assert envelope.actions == ()
    assert len(gateway.requests) == 4
    assert "Repair attempt 1" in gateway.requests[1].user_prompt
    # Every stage request, the repair included, carries the configured effort.
    assert {request.reasoning_effort for request in gateway.requests} == {"low"}
    stage_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "cluster_assessment"
    )
    response_meta = json.loads(
        (stage_dir / "llm_response_meta.json").read_text(encoding="utf-8")
    )
    assert response_meta["repair_attempts"] == 1
    assert not (stage_dir / "llm_response_normalized.json").exists()
    assert not (stage_dir / "llm_normalization_report.json").exists()


def test_hierarchical_cluster_assessment_unroutable_normalized_payload_fails(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    malformed_cluster_id = "unknown_cluster"
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "   ",
                "focused_clusters": [
                    {
                        "cluster_id": malformed_cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Invalid focus entry should be dropped.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": [],
                "cluster_assessment_summary": "   ",
                "confidence": 0.8,
            }
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    with pytest.raises(
        HierarchicalStageValidationError,
        match="cluster_assessment normalization left no usable focused or exploratory routing",
    ):
        resolve_strategy(
            config,
            llm_runtime_config=_llm_runtime_config(),
            llm_executor=executor,
        ).propose(state, GenerationState(number=0), 0)

    stage_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "cluster_assessment"
    )
    assert (stage_dir / "failure.json").exists()
    assert not (stage_dir / "llm_parse_error.json").exists()
    response_meta = json.loads(
        (stage_dir / "llm_response_meta.json").read_text(encoding="utf-8")
    )
    assert response_meta["repair_attempts"] == 0
    normalization_report = json.loads(
        (stage_dir / "llm_normalization_report.json").read_text(encoding="utf-8")
    )
    assert normalization_report["dropped_unknown_entries"][0]["cluster_id"] == (
        malformed_cluster_id
    )


def test_hierarchical_algorithm_assessment_repairs_invalid_entries(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this repair regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the regression target.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression should be emphasized.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "confidence": 0.9,
                        "rationale": "Missing strength should trigger repair.",
                    }
                ],
                "algorithm_assessment_summary": "Broken Stage-2 payload.",
                "confidence": 0.7,
            },
            {
                "reasoning": "LogisticRegression should be emphasized.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "moderate",
                        "confidence": 0.9,
                        "rationale": "Recovered valid exploit verdict.",
                    }
                ],
                "algorithm_assessment_summary": "Recovered Stage-2 payload.",
                "confidence": 0.7,
            },
            {
                "reasoning": "No parameter interventions are needed.",
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "No parameter changes required.",
                "confidence": 0.5,
            },
            {
                "reasoning": "Classifier preference held steady this generation.",
                "continuity_summary": "Keep the classifier preference next generation.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=1,
    )

    envelope = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    assert envelope.actions
    stage_dir = (
        tmp_path
        / "artifacts"
        / "hyperpriors"
        / "gen_0000"
        / f"cluster_{classifier_cluster.cluster_id}"
        / "algorithm_assessment"
    )
    response_meta = json.loads(
        (stage_dir / "llm_response_meta.json").read_text(encoding="utf-8")
    )
    assert response_meta["repair_attempts"] == 1
    assert "Repair attempt 1" in gateway.requests[2].user_prompt


def test_hierarchical_parameter_refinement_rejects_invalid_entries_without_aborting_generation(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the regression target.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression has the clearest evidence.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "moderate",
                        "confidence": 0.9,
                        "rationale": "Promote the strongest classifier.",
                    }
                ],
                "algorithm_assessment_summary": "Promote LogisticRegression this generation.",
                "confidence": 0.9,
            },
            {
                "reasoning": "Keep the valid numeric prior and reject the misplaced boolean target.",
                "categorical_actions": [],
                "numeric_prior_actions": [
                    {
                        "target": "LogisticRegression_C",
                        "mean": 1.0,
                        "dev": 0.25,
                        "strength": "moderate",
                        "confidence": 0.82,
                        "rationale": "Valid numeric prior should survive.",
                    },
                    {
                        "target": "LogisticRegression_fit_intercept",
                        "mean": 0.0,
                        "dev": 0.0,
                        "strength": "moderate",
                        "confidence": 0.7,
                        "rationale": "Invalid boolean target in numeric family should be rejected.",
                    },
                ],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "Reject the family mismatch and keep the valid numeric prior.",
                "confidence": 0.6,
            },
            {
                "reasoning": "Classifier preference should carry forward.",
                "continuity_summary": "Keep the valid classifier prior and ignore the rejected parameter entry.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    envelope = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    assert any(action.target == "__ALGORITHM_GLOBAL__" for action in envelope.actions)
    assert any(action.target == "LogisticRegression_C" for action in envelope.actions)
    assert all(
        action.target != "LogisticRegression_fit_intercept"
        for action in envelope.actions
    )
    stage_dir = (
        tmp_path
        / "artifacts"
        / "hyperpriors"
        / "gen_0000"
        / f"cluster_{classifier_cluster.cluster_id}"
        / "parameter_refinement"
    )
    decision = json.loads((stage_dir / "decision.json").read_text(encoding="utf-8"))
    assert decision["accepted_action_count"] == 1
    assert decision["rejected_action_count"] == 1
    assert decision["rejected_actions"][0]["details"]["target"] == (
        "LogisticRegression_fit_intercept"
    )
    assert decision["rejected_actions"][0]["reason"] == "kind_mismatch"
    assert not (stage_dir / "failure.json").exists()


def test_hierarchical_compiled_preflight_artifacts_capture_filtered_runtime_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the regression target.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression has the clearest evidence.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "moderate",
                        "confidence": 0.9,
                        "rationale": "Promote the strongest classifier.",
                    }
                ],
                "algorithm_assessment_summary": "Promote LogisticRegression this generation.",
                "confidence": 0.9,
            },
            {
                "reasoning": "Emit one valid parameter action.",
                "categorical_actions": [],
                "numeric_prior_actions": [
                    {
                        "target": "LogisticRegression_C",
                        "mean": 1.0,
                        "dev": 0.25,
                        "strength": "moderate",
                        "confidence": 0.82,
                        "rationale": "Valid numeric prior should survive.",
                    }
                ],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "Keep the valid numeric prior.",
                "confidence": 0.6,
            },
            {
                "reasoning": "Classifier preference should carry forward.",
                "continuity_summary": "Keep the valid classifier prior.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    generator = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    )
    original_compile = compile_hierarchical_action_envelope_payload

    def _compile_with_extra_invalid_action(**kwargs: object):
        compiled = original_compile(**kwargs)
        injected_envelope = dict(compiled.envelope_payload)
        injected_actions = list(compiled.envelope_payload["actions"])
        injected_actions.append(
            {
                "type": "SetNumericPrior",
                "chunk_id": "tier1.global",
                "target": "LogisticRegression_C",
                "mean": 101.0,
                "dev": 0.25,
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "Injected invalid mean should be filtered by preflight.",
            }
        )
        injected_envelope["actions"] = injected_actions
        return replace(compiled, envelope_payload=injected_envelope)

    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.strategies.hierarchical.generator.compile_hierarchical_action_envelope_payload",
        _compile_with_extra_invalid_action,
    )

    envelope, _ = _propose_and_apply(
        generator=generator,
        state=state,
        gen_state=GenerationState(number=0),
        generation=0,
    )

    assert any(action.target == "__ALGORITHM_GLOBAL__" for action in envelope.actions)
    assert any(action.target == "LogisticRegression_C" for action in envelope.actions)
    preflight_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "compiled_preflight"
    )
    validation_report = json.loads(
        (preflight_dir / "validation_report.json").read_text(encoding="utf-8")
    )
    accepted_envelope = json.loads(
        (preflight_dir / "accepted_action_envelope.json").read_text(encoding="utf-8")
    )
    final_envelope = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0000"
            / "final"
            / "action_envelope.json"
        ).read_text(encoding="utf-8")
    )
    assert validation_report["accepted_counts"]["actions"] == 2
    assert validation_report["input_counts"]["actions"] == 3
    assert validation_report["rejected_actions"][0]["reason"] == "mean_oob"
    assert len(accepted_envelope["actions"]) == 2
    assert len(final_envelope["actions"]) == 2


def test_hierarchical_final_validation_failures_write_first_rejection_details(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the regression target.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression has the clearest evidence.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "moderate",
                        "confidence": 0.9,
                        "rationale": "Promote the strongest classifier.",
                    }
                ],
                "algorithm_assessment_summary": "Promote LogisticRegression this generation.",
                "confidence": 0.9,
            },
            {
                "reasoning": "Emit one valid parameter action.",
                "categorical_actions": [],
                "numeric_prior_actions": [
                    {
                        "target": "LogisticRegression_C",
                        "mean": 1.0,
                        "dev": 0.25,
                        "strength": "moderate",
                        "confidence": 0.82,
                        "rationale": "Valid numeric prior should survive.",
                    }
                ],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "Keep the valid numeric prior.",
                "confidence": 0.6,
            },
            {
                "reasoning": "Classifier preference should carry forward.",
                "continuity_summary": "Keep the valid classifier prior.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    generator = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    )
    gen_state = GenerationState(number=0)
    envelope = generator.propose(state, gen_state, 0)

    full_surface = build_full_hierarchical_surface(
        graph=state.graph,
        run_id=state.run_id,
        generation=0,
    )
    bad_request_surface = build_final_action_surface(
        full_surface=full_surface,
        algorithm_ids=(),
        parameter_surface=build_parameter_refinement_surface(
            full_surface=full_surface,
            eligible_algorithm_ids=(),
        ),
        max_actions=8,
    )
    request = generator._pending_build_requests[0]  # type: ignore[attr-defined]
    generator._pending_build_requests[0] = replace(  # type: ignore[attr-defined]
        request,
        surface=bad_request_surface,
    )

    with pytest.raises(
        HyperpriorsActionPayloadError, match="partial_acceptance is disabled"
    ):
        apply_generation_proposal(
            state=state,
            generator=generator,
            envelope=envelope,
            generation=0,
        )

    failure_payload = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0000"
            / "final"
            / "failure.json"
        ).read_text(encoding="utf-8")
    )
    assert failure_payload["stage"] == "final"
    assert failure_payload["error_type"] == "HyperpriorsActionPayloadError"
    assert failure_payload["first_rejected_action"]["reason"] == "unknown_target"
    assert (
        failure_payload["details"]["first_rejected_action"]["reason"]
        == "unknown_target"
    )


def test_hierarchical_propose_installs_effective_model_from_applied_overlays(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary regression target.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the regression target.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression dominates; LinearSVC underperforms.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "strong",
                        "confidence": 0.9,
                        "rationale": "Boost the strongest classifier.",
                    },
                    {
                        "algorithm_id": "LinearSVC",
                        "verdict": "avoid",
                        "strength": "strong",
                        "confidence": 0.8,
                        "rationale": "Reduce the weaker alternative.",
                    },
                ],
                "algorithm_assessment_summary": "Classifier weights should move.",
                "confidence": 0.9,
            },
            {
                "reasoning": "No parameter interventions needed this generation.",
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "No parameter changes required.",
                "confidence": 0.5,
            },
            {
                "reasoning": "Classifier preference held steady this generation.",
                "continuity_summary": "Keep the classifier preference next generation.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    gen_state = GenerationState(number=0)

    envelope, _ = _propose_and_apply(
        generator=resolve_strategy(
            config,
            llm_runtime_config=_llm_runtime_config(),
            llm_executor=executor,
        ),
        state=state,
        gen_state=gen_state,
        generation=0,
    )

    assert len(envelope.actions) == 2
    assert gen_state.effective_model is not None
    assert state.base_model.get_pipe_node_weight("LogisticRegression") is None
    assert state.base_model.get_pipe_node_weight("LinearSVC") is None
    assert gen_state.effective_model.get_pipe_node_weight(
        "LogisticRegression"
    ) == pytest.approx(6.0)
    assert gen_state.effective_model.get_pipe_node_weight("LinearSVC") == pytest.approx(
        1.0 / 6.0
    )
    validation_report = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0000"
            / "final"
            / "validation_report.json"
        ).read_text(encoding="utf-8")
    )
    assert validation_report["degraded_clusters"] == []


def test_hierarchical_llm_response_artifacts_preserve_reasoning_first_order(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]

    @dataclass
    class _RawlessSequentialGateway(LLMGateway):
        payloads: list[dict[str, object]]

        def __post_init__(self) -> None:
            self.requests: list[LLMRequest] = []

        def capability_profile(self) -> CapabilityProfile:
            return CapabilityProfile(
                supports_structured_outputs=True,
                supports_json_schema=True,
                requires_api_key=False,
                backend_name="stub",
            )

        def generate_structured(
            self,
            request: LLMRequest,
            response_schema: dict[str, object],
        ) -> LLMResponse:
            _ = response_schema
            self.requests.append(request)
            if not self.payloads:
                raise AssertionError("No more staged payloads available.")
            return LLMResponse(
                content_json=self.payloads.pop(0),
                finish_reason="stop",
                raw_content=None,
            )

    gateway = _RawlessSequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster is the primary focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the generation.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression has the clearest evidence.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "strong",
                        "confidence": 0.9,
                        "rationale": "Promote the stronger classifier.",
                    }
                ],
                "algorithm_assessment_summary": (
                    "Promote LogisticRegression this generation."
                ),
                "confidence": 0.9,
            },
            {
                "reasoning": "No parameter interventions are warranted.",
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "No parameter changes required.",
                "confidence": 0.5,
            },
            {
                "reasoning": "The promoted classifier should stay preferred.",
                "continuity_summary": "Keep using the promoted classifier.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    generator = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    )

    _ = generator.propose(state, GenerationState(number=0), 0)

    cluster_stage_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "cluster_assessment"
    )
    cluster_response_json = (cluster_stage_dir / "llm_response.json").read_text(
        encoding="utf-8"
    )
    cluster_response_raw = (cluster_stage_dir / "llm_response_raw.txt").read_text(
        encoding="utf-8"
    )
    assert cluster_response_json.startswith('{\n  "reasoning"')
    assert cluster_response_raw.startswith('{"reasoning":')

    parameter_stage_dir = (
        tmp_path
        / "artifacts"
        / "hyperpriors"
        / "gen_0000"
        / f"cluster_{classifier_cluster.cluster_id}"
        / "parameter_refinement"
    )
    parameter_response_json = (parameter_stage_dir / "llm_response.json").read_text(
        encoding="utf-8"
    )
    parameter_response_raw = (parameter_stage_dir / "llm_response_raw.txt").read_text(
        encoding="utf-8"
    )
    assert parameter_response_json.startswith('{\n  "reasoning"')
    assert parameter_response_raw.startswith('{"reasoning":')


def test_hierarchical_propose_installs_base_clone_when_no_actions_are_accepted(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
    )
    state = _make_state(run_root=tmp_path, config=config)
    state.base_model.update_pipe_node_weight("LogisticRegression", step=0.25)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "No intervention this generation.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Inspect classifier cluster only; no other clusters warrant focus.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Inspect the classifier cluster only.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.7,
            },
            {
                "reasoning": "No algorithm actions are safe this generation.",
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "No safe algorithm actions this generation.",
                "confidence": 0.4,
            },
            {
                "reasoning": "The classifier baseline remained unchanged.",
                "continuity_summary": "Carry forward the unchanged classifier baseline.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    gen_state = GenerationState(number=0)

    envelope, _ = _propose_and_apply(
        generator=resolve_strategy(
            config,
            llm_runtime_config=_llm_runtime_config(),
            llm_executor=executor,
        ),
        state=state,
        gen_state=gen_state,
        generation=0,
    )

    assert len(envelope.actions) == 0
    assert gen_state.effective_model is not None
    assert gen_state.effective_model is not state.base_model
    assert state.base_model.get_pipe_node_weight("LogisticRegression") == pytest.approx(
        1.25
    )
    assert gen_state.effective_model.get_pipe_node_weight(
        "LogisticRegression"
    ) == pytest.approx(1.25)


def test_hierarchical_search_uses_effective_sampling_when_enabled(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    classifier_cluster = _classifier_cluster(state=state, generation=0)
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "No intervention this generation.",
        }
        for cluster in _build_inventory(state=state, generation=0).clusters
        if cluster.cluster_id != classifier_cluster.cluster_id
    ]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Classifier cluster shows strong signal this generation.",
                "focused_clusters": [
                    {
                        "cluster_id": classifier_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Classifier cluster owns the generation.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focus the classifier cluster.",
                "confidence": 0.8,
            },
            {
                "reasoning": "LogisticRegression has the strongest evidence.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": "LogisticRegression",
                        "verdict": "exploit",
                        "strength": "strong",
                        "confidence": 0.9,
                        "rationale": "Promote the stronger classifier.",
                    }
                ],
                "algorithm_assessment_summary": "Promote LogisticRegression this generation.",
                "confidence": 0.9,
            },
            {
                "reasoning": "No parameter interventions needed this generation.",
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "No parameter changes required.",
                "confidence": 0.5,
            },
            {
                "reasoning": "The promoted classifier should remain preferred.",
                "continuity_summary": "Keep using the promoted classifier.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    generator = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    )
    state = replace(state, hyperpriors_generator=generator)

    final_state = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        random_state=0,
    ).run_state(state, _PassEvaluator(), max_generations=1)

    evidence = [
        item for generation in final_state.generations for item in generation.evidence
    ]
    assert evidence
    assert {item.source for item in evidence} == {"hyperpriors_effective"}

    effective_policy_summary = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0000"
            / "final"
            / "effective_policy_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert effective_policy_summary["touched_targets"] >= 1


def test_hierarchical_stage_summaries_flow_downstream_within_generation(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    inventory = _build_inventory(state=state, generation=0)
    focused_id = inventory.clusters[0].cluster_id
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "One cluster shows clear signal; others excluded.",
                "focused_clusters": [
                    {
                        "cluster_id": focused_id,
                        "priority_ratio": 1.0,
                        "rationale": "Only focus.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": [
                    {
                        "cluster_id": inventory.clusters[1].cluster_id,
                        "rationale": "Excluded.",
                    },
                    {
                        "cluster_id": inventory.clusters[2].cluster_id,
                        "rationale": "Excluded.",
                    },
                ],
                "cluster_assessment_summary": "Stage 1 summary.",
                "confidence": 0.7,
            },
            {
                "reasoning": "Algorithm shows improving recent trajectory.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": inventory.clusters[0].algorithm_ids[0],
                        "verdict": "exploit",
                        "strength": "moderate",
                        "confidence": 0.8,
                        "rationale": "Stage 2 rationale.",
                    }
                ],
                "algorithm_assessment_summary": "Stage 2 summary.",
                "confidence": 0.8,
            },
            {
                "reasoning": "No parameter interventions needed.",
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "Stage 3 summary.",
                "confidence": 0.5,
            },
            {
                "reasoning": "The generation stayed on the same broad course.",
                "continuity_summary": "Stage memory summary.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    assert "Algorithm cards" in gateway.requests[1].user_prompt
    assert "Algorithm evidence summaries" not in gateway.requests[1].user_prompt
    assert "machine-readable" not in gateway.requests[1].user_prompt
    assert "=== Algorithm: LinearSVC ===" in gateway.requests[1].user_prompt
    assert "=== Algorithm: LogisticRegression ===" in gateway.requests[1].user_prompt
    assert (
        "All algorithms in this cluster have 0 evaluations in all gens; there is no "
        "empirical differentiation yet." in gateway.requests[1].user_prompt
    )
    assert "Sampling now" not in gateway.requests[1].user_prompt
    assert "- categorical: penalty" in gateway.requests[1].user_prompt
    assert "- numeric: C" in gateway.requests[1].user_prompt
    assert "- boolean: fit_intercept" in gateway.requests[1].user_prompt
    assert "Stage 1 summary." in gateway.requests[1].user_prompt
    assert "Generation: 0" in gateway.requests[2].user_prompt
    assert "Stage 1 summary." in gateway.requests[2].user_prompt
    assert "Stage 2 summary." in gateway.requests[2].user_prompt
    assert "Algorithm assessment summary" in gateway.requests[2].user_prompt
    assert "Parameter evidence:" not in gateway.requests[2].user_prompt
    assert (
        "Algorithm trajectory (no completed gens):" in gateway.requests[2].user_prompt
    )
    assert "  - no evaluations\n" in gateway.requests[2].user_prompt
    assert "algorithm_stage_summary_json" not in gateway.requests[2].user_prompt
    assert "Evidence items" not in gateway.requests[2].user_prompt
    assert "Stage 1 summary." in gateway.requests[3].user_prompt
    assert "Stage 2 summary." in gateway.requests[3].user_prompt
    assert "Stage 3 summary." in gateway.requests[3].user_prompt
    assert "Focused-cluster trajectory digest:" in gateway.requests[3].user_prompt
    assert "Focused-algorithm trajectory digest:" in gateway.requests[3].user_prompt
    assert "Algorithm coverage:" in gateway.requests[3].user_prompt
    assert "Probabilistic Grammatical Evolution" in gateway.requests[3].system_prompt
    assert (
        "These are records of past decisions, not instructions for the current generation."
        not in gateway.requests[3].user_prompt
    )


def test_hierarchical_prior_memory_prompts_precede_evidence_and_are_labeled_as_records(
    tmp_path: Path,
) -> None:
    previous_generation = Generation(
        number=0,
        evidence=(
            _evidence(
                evaluation_id="eval-0",
                generation=0,
                pipeline_repr="TfidfVectorizer() -> LogisticRegression()",
            ),
        ),
    )
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(
        run_root=tmp_path,
        config=config,
        generations=(previous_generation,),
    )
    memory_dir = (
        tmp_path / "artifacts" / "hyperpriors" / "gen_0000" / "generation_memory"
    )
    memory_dir.mkdir(parents=True)
    (memory_dir / "decision.json").write_text(
        json.dumps(
            {
                "cluster_assessment_summary": "old stage1",
                "algorithm_assessment_summary": "old stage2",
                "parameter_refinement_summary": "old stage3",
                "continuity_summary": "Earlier continuity summary.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    inventory = _build_inventory(state=state, generation=1)
    focused_id = inventory.clusters[0].cluster_id
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "One cluster selected; others have no evidence.",
                "focused_clusters": [
                    {
                        "cluster_id": focused_id,
                        "priority_ratio": 1.0,
                        "rationale": "Only focus.",
                    }
                ],
                "exploratory_clusters": [],
                "excluded_clusters": [
                    {
                        "cluster_id": inventory.clusters[1].cluster_id,
                        "rationale": "Excluded.",
                    },
                    {
                        "cluster_id": inventory.clusters[2].cluster_id,
                        "rationale": "Excluded.",
                    },
                ],
                "cluster_assessment_summary": "Stage 1 summary.",
                "confidence": 0.7,
            },
            {
                "reasoning": "No algorithms with sufficient evidence for intervention.",
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "No successful clusters.",
                "confidence": 0.4,
            },
            {
                "reasoning": "No new deviations appeared this generation.",
                "continuity_summary": "Memory.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=1), 1)

    cluster_prompt = gateway.requests[0].user_prompt
    assert "past hyperprior decisions" in cluster_prompt
    assert cluster_prompt.index("Prior continuity records") < cluster_prompt.index(
        "Cluster cards"
    )


def test_hierarchical_stage2_prompts_are_cross_cluster_isolated(tmp_path: Path) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    inventory = _build_inventory(state=state, generation=0)
    focused_ids = [cluster.cluster_id for cluster in inventory.clusters[:2]]
    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Two clusters selected; third excluded.",
                "focused_clusters": [
                    {
                        "cluster_id": focused_ids[0],
                        "priority_ratio": 0.6,
                        "rationale": "Primary focus.",
                    },
                    {
                        "cluster_id": focused_ids[1],
                        "priority_ratio": 0.4,
                        "rationale": "Secondary focus.",
                    },
                ],
                "exploratory_clusters": [],
                "excluded_clusters": [
                    {
                        "cluster_id": inventory.clusters[2].cluster_id,
                        "rationale": "Excluded.",
                    }
                ],
                "cluster_assessment_summary": "Shared stage1 summary.",
                "confidence": 0.8,
            },
            {
                "reasoning": "No algorithm interventions for cluster A.",
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "Cluster A summary.",
                "confidence": 0.5,
            },
            {
                "reasoning": "No algorithm interventions for cluster B.",
                "algorithm_assessments": [],
                "algorithm_assessment_summary": "Cluster B summary.",
                "confidence": 0.5,
            },
            {
                "reasoning": "No cross-cluster changes are worth carrying forward.",
                "continuity_summary": "Memory.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    first_stage2_prompt = gateway.requests[1].user_prompt
    second_stage2_prompt = gateway.requests[2].user_prompt
    assert focused_ids[0] in first_stage2_prompt
    assert focused_ids[1] not in first_stage2_prompt
    assert focused_ids[1] in second_stage2_prompt
    assert focused_ids[0] not in second_stage2_prompt


def test_hierarchical_exploratory_clusters_run_stage2_only(tmp_path: Path) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        strategy="hierarchical",
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    inventory = _build_inventory(state=state, generation=0)
    focused_cluster = _classifier_cluster(state=state, generation=0)
    exploratory_cluster = next(
        cluster
        for cluster in inventory.clusters
        if cluster.cluster_id != focused_cluster.cluster_id
    )
    excluded_clusters = [
        {
            "cluster_id": cluster.cluster_id,
            "rationale": "Not needed for this regression.",
        }
        for cluster in inventory.clusters
        if cluster.cluster_id
        not in {focused_cluster.cluster_id, exploratory_cluster.cluster_id}
    ]
    stage2_cluster_ids = sorted(
        (focused_cluster.cluster_id, exploratory_cluster.cluster_id)
    )
    stage2_payloads: list[dict[str, object]] = []
    for cluster_id in stage2_cluster_ids:
        cluster = next(
            item for item in inventory.clusters if item.cluster_id == cluster_id
        )
        stage2_payloads.append(
            {
                "reasoning": f"{cluster.algorithm_ids[0]} has the clearest signal.",
                "algorithm_assessments": [
                    {
                        "algorithm_id": cluster.algorithm_ids[0],
                        "verdict": (
                            "exploit"
                            if cluster_id == focused_cluster.cluster_id
                            else "explore"
                        ),
                        "strength": "moderate",
                        "confidence": 0.8,
                        "rationale": "Emit one non-neutral verdict for this routed cluster.",
                    }
                ],
                "algorithm_assessment_summary": f"Stage 2 summary for {cluster_id}.",
                "confidence": 0.8,
            }
        )

    gateway = _SequentialGateway(
        payloads=[
            {
                "reasoning": "Keep the classifier cluster focused and probe one neighboring cluster.",
                "focused_clusters": [
                    {
                        "cluster_id": focused_cluster.cluster_id,
                        "priority_ratio": 1.0,
                        "rationale": "Primary intervention target.",
                    }
                ],
                "exploratory_clusters": [
                    {
                        "cluster_id": exploratory_cluster.cluster_id,
                        "rationale": "Probe bounded algorithm signal without Stage 3 spend.",
                    }
                ],
                "excluded_clusters": excluded_clusters,
                "cluster_assessment_summary": "Focused the classifier cluster and probed one exploratory cluster.",
                "confidence": 0.8,
            },
            *stage2_payloads,
            {
                "reasoning": "No parameter interventions are needed for the focused cluster.",
                "categorical_actions": [],
                "numeric_prior_actions": [],
                "numeric_diversify_actions": [],
                "numeric_clamps": [],
                "boolean_prior_actions": [],
                "parameter_refinement_summary": "No parameter changes required.",
                "confidence": 0.5,
            },
            {
                "reasoning": "The focused classifier cluster stayed primary while the exploratory probe added bounded new signal.",
                "continuity_summary": "The generation kept the classifier cluster focused, ran one exploratory cluster through Stage 2 only, and made no parameter interventions.",
            },
        ]
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )

    envelope = resolve_strategy(
        config,
        llm_runtime_config=_llm_runtime_config(),
        llm_executor=executor,
    ).propose(state, GenerationState(number=0), 0)

    assert [request.metadata["hierarchical_stage"] for request in gateway.requests] == [
        "cluster_assessment",
        "algorithm_assessment",
        "algorithm_assessment",
        "parameter_refinement",
        "generation_memory",
    ]
    assert (
        len(
            [
                request
                for request in gateway.requests
                if request.metadata["hierarchical_stage"] == "parameter_refinement"
            ]
        )
        == 1
    )
    assert focused_cluster.algorithm_ids[0] in gateway.requests[3].user_prompt
    assert exploratory_cluster.algorithm_ids[0] not in gateway.requests[3].user_prompt
    assert len(envelope.actions) == 2
    assert {action.target for action in envelope.actions} == {"__ALGORITHM_GLOBAL__"}


def _llm_runtime_config() -> HyperpriorsLLMRuntimeConfig:
    return HyperpriorsLLMRuntimeConfig(
        endpoint_url="http://127.0.0.1:1234/v1",
        model="stub-model",
        provider_profile="openai",
        timeout_s=30.0,
        max_retries=0,
        require_structured_outputs=True,
        require_json_schema=True,
        api_key=None,
        api_key_source="none",
        configured_api_key_env=None,
        configured_api_key_keyring=None,
        credential_lookup_error=None,
        prompt_encodings=("json_v1", "toons"),
        dataset_description="IMDb sentiment classification dataset.",
    )


def _recorded_effect(**fields: object) -> dict[str, object]:
    """Return one schema-complete ``effective_policy_effects.json`` effect record."""

    return {
        "chunk_id": "tier1.global",
        "requested_strength": "moderate",
        "confidence": 0.7,
        "rationale": None,
        "option_idx": None,
        "option_label": None,
        "base_probability": None,
        "effective_probability": None,
        "base_summary": None,
        "effective_summary": None,
        "odds_ratio_shift": None,
        "equivalent_effect_shift": None,
        "minimum_effect_target": None,
        "minimum_effect_achieved": None,
        "option_rank_before": None,
        "option_rank_after": None,
        **fields,
    }


def _evidence(
    *,
    evaluation_id: str,
    generation: int,
    pipeline_repr: str,
    pipeline_json: dict[str, object] | None = None,
    trace_events: list[TraceEvent] | None = None,
    status: ExecutionStatusStr = "SUCCESS",
    fitness: tuple[float, ...] | None = (0.8,),
    error_type: str | None = None,
    error_message: str | None = None,
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr=pipeline_repr,
        pipeline_json={} if pipeline_json is None else pipeline_json,
        pipeline_hash=evaluation_id,
        source="hyperpriors_effective",
        sampler_trace=encode_trace_events(
            trace_events
            if trace_events is not None
            else [
                TraceEvent(
                    method="categorical",
                    handle="LogisticRegression_penalty",
                    value=1,
                    label="l2",
                )
            ]
        ),
        status=status,
        fitness=fitness,
        error_type=error_type,
        error_message=error_message,
    )


def _pipeline_json(
    *steps: tuple[str, dict[str, JsonValue]],
) -> dict[str, object]:
    return {
        "algorithms": [
            {
                "name": name,
                "module": "hypergoal.tests.optimization.hyperpriors.test_hierarchical_strategy",
                "params": params,
            }
            for name, params in steps
        ]
    }


def test_hierarchical_stage_requests_use_runtime_decoding_settings() -> None:
    manifest = load_prompt_bundle(
        strategy="hierarchical", version="generation_memory"
    ).manifest
    gateway = _SequentialGateway(
        payloads=[{"reasoning": "r", "continuity_summary": "Best-so-far held."}]
    )
    stage_executor = HierarchicalStageExecutor(
        config=HyperpriorsConfig(enabled=True, strategy="hierarchical", backend="llm"),
        runtime_config=replace(
            _llm_runtime_config(), temperature=0.6, max_output_tokens=32_768
        ),
        executor=StructuredOutputExecutor(
            gateway=gateway,
            require_structured_outputs=True,
            require_json_schema=True,
            max_prompt_chars=None,
            max_repair_attempts=0,
        ),
    )

    stage_executor.execute(
        stage_name="generation_memory",
        variables={name: "x" for name in manifest.allowed_vars},
        generation=0,
        stage_dir=None,
        now="2026-10-21T00:00:00Z",
        run_id="hierarchical-test-run",
    )

    (request,) = gateway.requests
    assert request.temperature == 0.6
    assert request.max_output_tokens == 32_768
