"""Tests for the Single-Chunk Hyperpriors strategy (Tier 1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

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
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionEnvelope,
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    BooleanBounds,
    BooleanTarget,
    CategoricalBounds,
    CategoricalTarget,
    ChunkSpec,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.actions.apply import (
    apply_actions_to_effective_model,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    ActionValidationResult,
    load_action_envelope_payload,
    load_action_surface_index_payload,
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
    HyperpriorsConfigError,
    HyperpriorsContextBudgetExceededError,
    HyperpriorsSchemaValidationError,
    HyperpriorsTemplateEchoError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.llm.types import (
    CapabilityProfile,
    LLMGateway,
    LLMRequest,
    LLMResponse,
)
from hypergoal.optimization.hyperpriors.strategies import (
    resolve_strategy,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends import (
    LLMProposer,
    _render_action_surface_lines,
    _resolve_analysis_claims,
    _resolve_analysis_claims_per_block,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.llm import (
    _CategoricalTargetBinding,
    _build_action_surface_encoding_payload,
    _extract_bound_decisions,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.generator import (
    _assess_claim_coverage_policy,
    _assert_single_chunk_no_algorithm_edge_actions,
    _build_action_compile_report_payload,
    _resolve_label_actions_to_canonical_envelope,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.trace import SamplerTrace
from hypergoal.optimization.search.state import GenerationState, SearchState
from hypergoal.types import (
    MatrixContinuousDense,
    Target,
    VectorContinuous,
)


class Tunable(AlgorithmBase):
    def __init__(self, *, mode: CategoricalValue("bad", "good") = "bad") -> None:
        self.mode = str(mode)

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class _DummyRef(DataSourceRef):
    def __init__(self) -> None:
        self.schema = DataSchema(
            fields={
                "x0": FieldSpec(name="x0", semantic_type=MatrixContinuousDense),
                "target": FieldSpec(
                    name="target", semantic_type=Target[VectorContinuous]
                ),
            }
        )

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


class _DummyRefNoTarget(DataSourceRef):
    def __init__(self) -> None:
        self.schema = DataSchema(
            fields={
                "x0": FieldSpec(name="x0", semantic_type=MatrixContinuousDense),
            }
        )

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


class _DummyRefWithRows(_DummyRef):
    def __init__(self, *, rows: int) -> None:
        super().__init__()
        self.num_rows = rows


def test_single_chunk_analysis_schema_allows_long_reasoning() -> None:
    schema = load_schema("single_chunk_analysis.schema.json")
    payload = {
        "reasoning": "x" * 1200,
        "exploit_claims": [],
        "explore_claims": [],
    }

    validate_payload_against_schema(payload=payload, schema=schema)


def test_single_chunk_analysis_schema_requires_claim_strength() -> None:
    schema = load_schema("single_chunk_analysis.schema.json")
    payload = {
        "reasoning": "Exploit the best-supported option.",
        "exploit_claims": [
            {
                "target": "Tunable",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "confidence": 0.8,
                "rationale": "Positive evidence dominates.",
            }
        ],
        "explore_claims": [],
    }

    with pytest.raises(HyperpriorsSchemaValidationError) as excinfo:
        validate_payload_against_schema(payload=payload, schema=schema)
    errors = excinfo.value.details.get("validation_errors", [])
    assert isinstance(errors, list)
    assert any("strength" in str(item) for item in errors)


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
    evidence: tuple[PipelineEvidence, ...] = (),
    data_ref: DataSourceRef | None = None,
) -> SearchState:
    graph = build_prefix_graph(
        algorithms=[Tunable],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    artifacts_root = run_root / "artifacts"

    generations = ()
    if evidence:
        generations = (Generation(number=0, evidence=evidence),)

    return SearchState(
        run_id="test-run",
        graph=graph,
        data_ref=_DummyRef() if data_ref is None else data_ref,
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=config,
        hyperpriors_generator=None,
        artifacts_root=artifacts_root,
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
        generations=generations,
        generation_telemetry_recorder=_discard_generation_telemetry_extension,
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


def _make_llm_proposer(
    *,
    dataset_description: str | None = None,
) -> LLMProposer:
    class _NoopGateway(LLMGateway):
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
            _ = request, response_schema
            raise AssertionError(
                "generate_structured should not be called in this test"
            )

    runtime = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
        dataset_description=dataset_description,
    )
    executor = StructuredOutputExecutor(
        gateway=_NoopGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    return LLMProposer(runtime_config=runtime, executor=executor)


def test_noop_proposer_emits_artifacts(tmp_path: Path) -> None:
    """backend=noop produces the required artifacts with zero actions."""

    config = HyperpriorsConfig(
        enabled=True,
        backend="noop",
        audit_enabled=True,
        audit_capture_model_probabilities_raw=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    gen = resolve_strategy(config)
    envelope, _ = _propose_and_apply(
        generator=gen,
        state=state,
        gen_state=gen_state,
        generation=0,
    )

    assert len(envelope.actions) == 0
    assert len(envelope.constraints) == 0

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert (gen_dir / "action_surface_index.json").exists()
    assert (gen_dir / "action_envelope.json").exists()
    assert (gen_dir / "validation_report.json").exists()
    assert (gen_dir / "effective_policy_summary.json").exists()
    assert (gen_dir / "constraints_summary.json").exists()
    assert not (gen_dir / "base_model_probabilities.raw.json").exists()
    assert not (gen_dir / "effective_model_probabilities.raw.json").exists()

    effective_path = (
        tmp_path
        / "artifacts"
        / "model_probabilities_raw"
        / "model_probabilities.effective.g0.json"
    )
    base_path = (
        tmp_path
        / "artifacts"
        / "model_probabilities_raw"
        / "model_probabilities.raw.g0.json"
    )
    assert base_path.exists()
    base_payload = json.loads(base_path.read_text())
    assert base_payload["artifact_type"] == "model_probabilities.raw"
    assert base_payload["generation"] == 0
    assert base_payload["run_id"] == state.run_id
    assert effective_path.exists()
    effective_payload = json.loads(effective_path.read_text())
    assert effective_payload["artifact_type"] == "model_probabilities.effective"
    assert effective_payload["generation"] == 0
    assert effective_payload["run_id"] == state.run_id


def test_heuristic_proposer_deterministic_action_envelope_bytes(tmp_path: Path) -> None:
    """backend=heuristic produces byte-identical action_envelope.json for fixed inputs."""

    trace: SamplerTrace = {
        "0000.method": "categorical",
        "0000.handle": "Tunable_mode",
        "0000.value": 1,
    }
    evidence = (
        PipelineEvidence(
            run_id="test-run",
            evaluation_id="e1",
            generation=0,
            pipeline_repr="p1",
            pipeline_json={},
            pipeline_hash="h1",
            source="base",
            sampler_trace=trace,
            status="SUCCESS",
            fitness=(0.9,),
        ),
    )

    config = HyperpriorsConfig(
        enabled=True, backend="heuristic", evidence_window_gens=2, audit_enabled=True
    )

    payload_bytes: list[bytes] = []
    for i in range(2):
        run_root = tmp_path / f"run_{i}"
        state = _make_state(run_root=run_root, config=config, evidence=evidence)
        gen_state = GenerationState(number=1)
        gen = resolve_strategy(config)
        envelope, _ = _propose_and_apply(
            generator=gen,
            state=state,
            gen_state=gen_state,
            generation=1,
        )

        assert (
            len(envelope.actions) > 0
        ), "Expected heuristic proposer to produce an action"

        envelope_path = (
            run_root / "artifacts" / "hyperpriors" / "gen_0001" / "action_envelope.json"
        )
        payload_bytes.append(envelope_path.read_bytes())

    assert payload_bytes[0] == payload_bytes[1]


def test_heuristic_proposer_emits_semantic_strengths(tmp_path: Path) -> None:
    trace: SamplerTrace = {
        "0000.method": "categorical",
        "0000.handle": "Tunable_mode",
        "0000.value": 1,
    }
    evidence = (
        PipelineEvidence(
            run_id="test-run",
            evaluation_id="e1",
            generation=0,
            pipeline_repr="p1",
            pipeline_json={},
            pipeline_hash="h1",
            source="base",
            sampler_trace=trace,
            status="SUCCESS",
            fitness=(0.9,),
        ),
    )
    config = HyperpriorsConfig(
        enabled=True,
        backend="heuristic",
        evidence_window_gens=2,
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config, evidence=evidence)
    gen_state = GenerationState(number=1)

    envelope, _ = _propose_and_apply(
        generator=resolve_strategy(config),
        state=state,
        gen_state=gen_state,
        generation=1,
    )

    assert envelope.actions
    assert {action.strength for action in envelope.actions} == {"weak"}
    assert {action.confidence for action in envelope.actions} == {1.0}

    surface_payload = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0001"
            / "action_surface_index.json"
        ).read_text()
    )
    assert surface_payload["budgets"]["strength_levels"] == [
        "weak",
        "moderate",
        "strong",
    ]


def test_removed_context_aware_is_rejected() -> None:
    """The removed placeholder strategy key is rejected explicitly."""

    config = HyperpriorsConfig(enabled=True, strategy="context_aware")
    with pytest.raises(ValueError, match="context_aware"):
        resolve_strategy(config)


def test_unknown_strategy_raises() -> None:
    """Unknown strategy key raises ValueError."""

    config = HyperpriorsConfig(enabled=True, strategy="unknown_thing")
    with pytest.raises(ValueError, match="unknown_thing"):
        resolve_strategy(config)


def test_fatal_error_emits_error_report(tmp_path: Path) -> None:
    """Fatal failures emit error_report.json before raising when audit is enabled."""

    config = HyperpriorsConfig(enabled=True, backend="noop", audit_enabled=True)

    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)
    gen = resolve_strategy(config)

    with patch(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk.generator"
        ".build_tier1_action_surface_index_payload",
        side_effect=RuntimeError("test fatal error"),
    ):
        with pytest.raises(RuntimeError, match="test fatal error"):
            gen.propose(state, gen_state, 0)

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    error_report = gen_dir / "error_report.json"
    assert error_report.exists(), "error_report.json must be emitted before raising"
    payload = json.loads(error_report.read_text())
    assert payload["error_type"] == "RuntimeError"
    assert "test fatal error" in payload["message"]
    assert payload["stage"] == "context_build"


def test_single_chunk_strategy_passes_configured_surface_budgets(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="noop",
        audit_enabled=False,
        max_targets=77,
        max_actions=48,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)
    gen = resolve_strategy(config)
    captured: dict[str, object] = {}

    def _fake_build_tier1_action_surface_index_payload(**kwargs: object) -> object:
        captured.update(kwargs)
        raise RuntimeError("stop after surface build")

    with patch(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk.generator"
        ".build_tier1_action_surface_index_payload",
        side_effect=_fake_build_tier1_action_surface_index_payload,
    ):
        with pytest.raises(RuntimeError, match="stop after surface build"):
            gen.propose(state, gen_state, 0)

    assert captured["max_targets"] == 77
    budgets = captured["budgets"]
    assert getattr(budgets, "max_actions", None) == 48


def test_build_analysis_task_context_uses_row_count_and_dataset_description(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(enabled=True, backend="llm", audit_enabled=False)
    state = _make_state(
        run_root=tmp_path,
        config=config,
        data_ref=_DummyRefWithRows(rows=1234),
    )
    proposer = _make_llm_proposer(
        dataset_description="IMDb binary sentiment with text reviews.",
    )

    task_context = proposer.build_analysis_task_context(state=state)

    assert task_context["dataset_num_rows"] == "1234"
    assert (
        task_context["dataset_description"]
        == "IMDb binary sentiment with text reviews."
    )
    assert task_context["problem_family"] == "regression"
    assert "MatrixContinuousDense" in task_context["input_type_names"]
    assert "VectorContinuous" in task_context["output_type_name"]


def test_build_analysis_task_context_defaults_unknown_when_values_missing(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(enabled=True, backend="llm", audit_enabled=False)
    state = _make_state(
        run_root=tmp_path,
        config=config,
        data_ref=_DummyRefNoTarget(),
    )
    proposer = _make_llm_proposer(dataset_description=None)

    task_context = proposer.build_analysis_task_context(state=state)

    assert task_context["problem_family"] == "unsupervised"
    assert task_context["output_type_name"] == "unknown"
    assert task_context["dataset_num_rows"] == "unknown"
    assert task_context["dataset_description"] == "unknown"


def test_analysis_claims_per_block_scales_with_budget_up_to_hard_limit() -> None:
    assert (
        _resolve_analysis_claims_per_block(
            surface_index_payload={"budgets": {"max_actions": 32}}
        )
        == 32
    )
    assert (
        _resolve_analysis_claims_per_block(
            surface_index_payload={"budgets": {"max_actions": 128}}
        )
        == 32
    )
    assert (
        _resolve_analysis_claims_per_block(
            surface_index_payload={"budgets": {"max_actions": 8}}
        )
        == 8
    )


def test_extract_bound_decisions_includes_weighted_categorical_methods() -> None:
    evidence = PipelineEvidence(
        run_id="run-1",
        evaluation_id="eval-1",
        generation=1,
        pipeline_repr="Tunable(mode=good)",
        pipeline_json={},
        pipeline_hash="pipe-hash",
        source="base",
        sampler_trace={
            "0000.method": "weighted_choice",
            "0000.handle": "Tunable_mode",
            "0000.value": 1,
            "0001.method": "weighted_categorical",
            "0001.handle": "STRUCT.NEXT|__START__",
            "0001.value": 0,
            "0001.label": "Tunable",
            "0002.method": "categorical",
            "0002.handle": "Tunable_mode",
            "0002.value": 0,
            "0003.method": "weighted_choice",
            "0003.handle": "Unknown_handle",
            "0003.value": 0,
        },
        status="SUCCESS",
        fitness=(0.95,),
    )
    decisions = _extract_bound_decisions(
        evidence=evidence,
        target_bindings={
            "Tunable_mode": _CategoricalTargetBinding(
                target="Tunable_mode",
                target_family="parameter",
                n_options=2,
                option_idx_by_label={"bad": 0, "good": 1},
                label_by_option_idx={0: "bad", 1: "good"},
            ),
            "__START__": _CategoricalTargetBinding(
                target="__START__",
                target_family="algorithm_edge",
                n_options=3,
                option_idx_by_label={
                    "tunable": 0,
                    "other": 1,
                    "__end__": 2,
                },
                label_by_option_idx={0: "Tunable", 1: "Other", 2: "__END__"},
            ),
        },
        max_decisions=8,
    )
    assert "Tunable_mode=1" in decisions
    assert "Tunable_mode=0" in decisions
    assert all(not item.startswith("__START__=") for item in decisions)
    assert all(not item.startswith("Unknown_handle=") for item in decisions)


def test_action_compile_report_records_diversification_metrics() -> None:
    report = _build_action_compile_report_payload(
        run_id="run-1",
        generation=2,
        created_at_utc="2026-03-01T00:00:00Z",
        surface_payload={
            "targets": [
                {
                    "kind": "categorical",
                    "target": "__START__",
                    "target_family": "algorithm_edge",
                },
                {
                    "kind": "categorical",
                    "target": "Tunable_mode",
                    "target_family": "parameter",
                },
            ]
        },
        analysis_payload={
            "exploit_claims": [],
            "explore_claims": [],
            "resolved_exploit_claims": [{"target": "Tunable_mode", "option_idx": 1}],
            "resolved_explore_claims": [
                {"target": "__START__", "option_idx": 0},
                {"target": "Tunable_mode", "option_idx": 0},
            ],
            "unresolved_claims": [],
        },
        proposed_envelope_payload={
            "actions": [
                {"target": "__START__", "option_idx": 0},
                {"target": "Tunable_mode", "option_idx": 1},
                {"target": "Tunable_mode", "option_idx": 0},
            ]
        },
        proposed_candidate_payload={
            "actions": [
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXR-01"},
            ]
        },
        validation=ActionValidationResult(
            accepted_actions=(),
            rejected_actions=(),
            accepted_constraints=(),
            rejected_constraints=(),
        ),
        mix_policy_required=False,
        mix_policy_initially_satisfied=True,
        mix_policy_satisfied=True,
        mix_policy_repair_attempted=False,
        claim_coverage_policy_required=False,
        claim_coverage_policy_initially_satisfied=True,
        claim_coverage_policy_satisfied=True,
        claim_coverage_policy_repair_attempted=False,
    )
    assert report["proposed_unique_targets"] == 2
    assert report["proposed_unique_algorithm_groups"] == 2
    assert report["proposed_algorithm_edge_action_count"] == 1
    assert report["proposed_algorithm_global_action_count"] == 0
    assert report["proposed_parameter_action_count"] == 2
    assert report["proposed_top_target_share"] == pytest.approx(2 / 3)
    assert report["proposed_explore_top_target_share"] == pytest.approx(0.5)
    assert report["proposed_exploit_top_target_share"] == pytest.approx(1.0)
    assert report["accepted_unique_targets"] == 0
    assert report["accepted_algorithm_edge_action_count"] == 0
    assert report["accepted_algorithm_global_action_count"] == 0
    assert report["accepted_parameter_action_count"] == 0
    assert report["accepted_top_target_share"] == pytest.approx(0.0)


def test_action_compile_report_records_exploit_support_diagnostics() -> None:
    report = _build_action_compile_report_payload(
        run_id="run-1",
        generation=1,
        created_at_utc="2026-03-01T00:00:00Z",
        surface_payload={
            "targets": [
                {
                    "kind": "categorical",
                    "target": "Tunable_mode",
                    "target_family": "parameter",
                }
            ]
        },
        analysis_payload={
            "exploit_claims": [],
            "explore_claims": [],
            "resolved_exploit_claims": [
                {
                    "claim_ref": "EXP-01",
                    "target": "Tunable_mode",
                    "option_idx": 1,
                    "support_class": "supported",
                    "support_basis": "positive_dominant",
                },
                {
                    "claim_ref": "EXP-02",
                    "target": "Tunable_mode",
                    "option_idx": 0,
                    "support_class": "contradicted",
                    "support_basis": "performance_negative_dominant",
                },
                {
                    "claim_ref": "EXP-03",
                    "target": "Tunable_mode",
                    "option_idx": 2,
                    "support_class": "inconclusive",
                    "support_basis": "tie",
                },
            ],
            "resolved_explore_claims": [],
            "unresolved_claims": [],
        },
        proposed_envelope_payload={
            "actions": [
                {"target": "Tunable_mode", "option_idx": 1},
                {"target": "Tunable_mode", "option_idx": 2},
            ]
        },
        proposed_candidate_payload={
            "actions": [
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-03"},
            ]
        },
        validation=ActionValidationResult(
            accepted_actions=(),
            rejected_actions=(),
            accepted_constraints=(),
            rejected_constraints=(),
        ),
        mix_policy_required=False,
        mix_policy_initially_satisfied=True,
        mix_policy_satisfied=True,
        mix_policy_repair_attempted=False,
        claim_coverage_policy_required=False,
        claim_coverage_policy_initially_satisfied=True,
        claim_coverage_policy_satisfied=True,
        claim_coverage_policy_repair_attempted=False,
    )
    assert report["supported_exploit_claims_used_by_actions"] == 1
    assert report["inconclusive_exploit_claims_used_by_actions"] == 1
    assert report["contradicted_exploit_claims_filtered_total"] == 1
    assert report["exploit_claims_supported_by_positive_total"] == 1
    assert report["exploit_claims_contradicted_by_performance_negative_total"] == 1
    assert report["exploit_claims_inconclusive_total"] == 1


def test_single_chunk_invariant_rejects_algorithm_edge_actions_in_compile_report() -> (
    None
):
    with pytest.raises(
        HyperpriorsRuntimeConfigError, match="algorithm_edge actions are not allowed"
    ):
        _assert_single_chunk_no_algorithm_edge_actions(
            report_payload={
                "proposed_algorithm_edge_action_count": 1,
                "accepted_algorithm_edge_action_count": 0,
            }
        )


def test_actions_compiler_has_no_minimum_action_or_claim_gate() -> None:
    report = _build_action_compile_report_payload(
        run_id="run-1",
        generation=0,
        created_at_utc="2026-03-01T00:00:00Z",
        surface_payload={"targets": []},
        analysis_payload={
            "exploit_claims": [],
            "explore_claims": [],
            "resolved_exploit_claims": [],
            "resolved_explore_claims": [],
            "unresolved_claims": [],
        },
        proposed_envelope_payload={"actions": []},
        proposed_candidate_payload={"actions": []},
        validation=ActionValidationResult(
            accepted_actions=(),
            rejected_actions=(),
            accepted_constraints=(),
            rejected_constraints=(),
        ),
        mix_policy_required=False,
        mix_policy_initially_satisfied=True,
        mix_policy_satisfied=True,
        mix_policy_repair_attempted=False,
        claim_coverage_policy_required=False,
        claim_coverage_policy_initially_satisfied=True,
        claim_coverage_policy_satisfied=True,
        claim_coverage_policy_repair_attempted=False,
    )
    assert report["proposed_actions_total"] == 0
    assert report["accepted_actions_total"] == 0
    assert report["analysis_claims_total"] == 0
    assert "min_actions" not in report
    assert "minimum_actions" not in report
    assert "min_claims" not in report
    assert "minimum_claims" not in report


def test_action_compile_report_rejects_invalid_resolved_support_class() -> None:
    with pytest.raises(HyperpriorsRuntimeConfigError, match="support class is invalid"):
        _build_action_compile_report_payload(
            run_id="run-1",
            generation=0,
            created_at_utc="2026-03-01T00:00:00Z",
            surface_payload={"targets": []},
            analysis_payload={
                "exploit_claims": [],
                "explore_claims": [],
                "resolved_exploit_claims": [
                    {
                        "target": "Tunable_mode",
                        "option_idx": 1,
                        "claim_ref": "EXP-01",
                        "support_class": "unsupported_value",
                    }
                ],
                "resolved_explore_claims": [],
                "unresolved_claims": [],
            },
            proposed_envelope_payload={"actions": []},
            proposed_candidate_payload={"actions": []},
            validation=ActionValidationResult(
                accepted_actions=(),
                rejected_actions=(),
                accepted_constraints=(),
                rejected_constraints=(),
            ),
            mix_policy_required=False,
            mix_policy_initially_satisfied=True,
            mix_policy_satisfied=True,
            mix_policy_repair_attempted=False,
            claim_coverage_policy_required=False,
            claim_coverage_policy_initially_satisfied=True,
            claim_coverage_policy_satisfied=True,
            claim_coverage_policy_repair_attempted=False,
        )


def test_claim_coverage_policy_triggers_when_supported_claim_usage_is_weak() -> None:
    assessment = _assess_claim_coverage_policy(
        analysis_payload={
            "resolved_exploit_claims": [
                {"claim_ref": "EXP-01", "support_class": "supported"},
                {"claim_ref": "EXP-02", "support_class": "supported"},
                {"claim_ref": "EXP-03", "support_class": "supported"},
                {"claim_ref": "EXP-04", "support_class": "supported"},
            ],
            "resolved_explore_claims": [],
        },
        candidate_payload={
            "actions": [{"source_claim_ref": "EXP-01"}],
        },
        surface_payload={"budgets": {"max_actions": 8}},
    )
    assert assessment.required is True
    assert assessment.satisfied is False
    assert assessment.supported_claims_total == 4
    assert assessment.supported_claims_used_by_actions == 1
    assert assessment.supported_claim_usage_ratio == pytest.approx(0.25)


def test_claim_coverage_policy_does_not_trigger_when_at_action_capacity() -> None:
    assessment = _assess_claim_coverage_policy(
        analysis_payload={
            "resolved_exploit_claims": [
                {"claim_ref": "EXP-01", "support_class": "supported"},
                {"claim_ref": "EXP-02", "support_class": "supported"},
                {"claim_ref": "EXP-03", "support_class": "supported"},
                {"claim_ref": "EXP-04", "support_class": "supported"},
            ],
            "resolved_explore_claims": [],
        },
        candidate_payload={
            "actions": [
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
                {"source_claim_ref": "EXP-01"},
            ],
        },
        surface_payload={"budgets": {"max_actions": 8}},
    )
    assert assessment.required is False
    assert assessment.satisfied is True
    assert assessment.actions_total == 8


def test_claim_coverage_policy_does_not_trigger_below_supported_threshold() -> None:
    assessment = _assess_claim_coverage_policy(
        analysis_payload={
            "resolved_exploit_claims": [
                {"claim_ref": "EXP-01", "support_class": "supported"},
                {"claim_ref": "EXP-02", "support_class": "supported"},
                {"claim_ref": "EXP-03", "support_class": "supported"},
            ],
            "resolved_explore_claims": [],
        },
        candidate_payload={
            "actions": [{"source_claim_ref": "EXP-01"}],
        },
        surface_payload={"budgets": {"max_actions": 8}},
    )
    assert assessment.required is False
    assert assessment.satisfied is True
    assert assessment.supported_claims_total == 3


def test_action_surface_encoding_requires_target_family_for_categorical_targets() -> (
    None
):
    with pytest.raises(HyperpriorsConfigError, match="target_family"):
        _ = _build_action_surface_encoding_payload(
            surface_index_payload={
                "targets": [
                    {
                        "kind": "categorical",
                        "target": "Tunable_mode",
                        "option_catalog": [
                            {"option_idx": 0, "label": "bad"},
                            {"option_idx": 1, "label": "good"},
                        ],
                    }
                ]
            },
            base_model=ProbabilityModel(),
        )


def test_single_chunk_llm_emits_analysis_llm_artifacts_and_compiled_candidates(
    tmp_path: Path,
) -> None:
    """backend=llm emits analysis-stage artifacts and compiles actions deterministically."""

    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
        audit_prompt_excerpt_chars=4000,
        audit_capture_llm_prompt_text=True,
        audit_capture_model_probabilities_raw=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _StubGateway(LLMGateway):
        def __init__(self) -> None:
            self.calls: list[tuple[LLMRequest, dict[str, object]]] = []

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
            self.calls.append((request, response_schema))
            schema_id = response_schema.get("$id")
            if schema_id == "hyperpriors.single_chunk_analysis":
                payload = {
                    "reasoning": "Mode good dominates positives; bad is underexplored.",
                    "exploit_claims": [
                        {
                            "target": "Tunable",
                            "option_label": None,
                            "advice": {"type": "PreferCategorical"},
                            "strength": "strong",
                            "confidence": 0.70,
                            "rationale": "Mode good appears in stronger examples.",
                        }
                    ],
                    "explore_claims": [
                        {
                            "target": "OtherChoice",
                            "option_label": None,
                            "advice": {"type": "PreferCategorical"},
                            "strength": "weak",
                            "confidence": 0.30,
                            "novelty": "Counterfactual probe for diversification.",
                            "rationale": "Test counterfactual mode for uncertainty.",
                        }
                    ],
                }
                return LLMResponse(
                    content_json=payload,
                    finish_reason="stop",
                    usage=None,
                    raw_id="stub-analysis",
                    raw_content=None,
                )
            raise AssertionError(f"Unexpected schema id: {schema_id!r}")

    stub_gateway = _StubGateway()
    llm_executor = StructuredOutputExecutor(
        gateway=stub_gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
        dataset_description="Toy regression-style fixture for strategy tests.",
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    envelope, _ = _propose_and_apply(
        generator=gen,
        state=state,
        gen_state=gen_state,
        generation=0,
    )

    assert len(stub_gateway.calls) == 1
    request_analysis, schema_analysis = stub_gateway.calls[0]
    assert request_analysis.prompt_id == "hyperpriors.single_chunk"
    assert request_analysis.prompt_version == "analysis"
    assert request_analysis.max_output_tokens is None
    assert "Task Context:" in request_analysis.user_prompt
    assert "problem_family=regression" in request_analysis.user_prompt
    assert (
        "dataset_description=Toy regression-style fixture for strategy tests."
        in request_analysis.user_prompt
    )
    assert "Algorithm-local cards:" in request_analysis.user_prompt
    assert "Nested parameter cards:" not in request_analysis.user_prompt
    assert "Tunable_mode" not in request_analysis.user_prompt
    assert "Action Surface Encoding:" not in request_analysis.user_prompt
    assert schema_analysis.get("$id") == "hyperpriors.single_chunk_analysis"
    assert gen_state.effective_model is not None
    assert state.base_model.get_pipe_node_weight("Tunable") is None
    assert gen_state.effective_model.get_pipe_node_weight("Tunable") is not None

    assert len(envelope.actions) == 1
    assert {action.type for action in envelope.actions} == {"PreferCategorical"}

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert (gen_dir / "action_surface_index.json").exists()
    assert (gen_dir / "action_envelope.json").exists()
    assert (gen_dir / "validation_report.json").exists()
    assert (gen_dir / "effective_policy_summary.json").exists()
    assert (gen_dir / "constraints_summary.json").exists()
    assert (gen_dir / "llm_request.analysis.json").exists()
    assert not (gen_dir / "llm_request.actions.json").exists()
    assert not (gen_dir / "llm_system_prompt.actions.txt").exists()
    assert not (gen_dir / "llm_user_prompt.actions.txt").exists()
    assert not (gen_dir / "llm_response_raw.actions.txt").exists()
    assert not (gen_dir / "llm_response_meta.actions.json").exists()
    assert not (gen_dir / "llm_request.actions.mix_policy_repair.json").exists()
    assert not (gen_dir / "llm_response_raw.actions.mix_policy_repair.txt").exists()
    assert not (gen_dir / "llm_parse_error.actions.mix_policy_repair.json").exists()
    assert (gen_dir / "compiled_action_candidates.json").exists()
    assert not (gen_dir / "base_model_probabilities.raw.json").exists()
    assert not (gen_dir / "effective_model_probabilities.raw.json").exists()

    persisted_envelope = json.loads((gen_dir / "action_envelope.json").read_text())
    assert persisted_envelope["schema_version"] == "hyperpriors.action_envelope.tier1"
    assert persisted_envelope["run_id"] == state.run_id
    assert persisted_envelope["generation"] == 0
    persisted_actions = persisted_envelope["actions"]
    assert isinstance(persisted_actions, list)
    assert {action["target"] for action in persisted_actions} == {
        "__ALGORITHM_GLOBAL__"
    }
    assert sorted(action["option_idx"] for action in persisted_actions) == [0]

    llm_request_analysis_payload = json.loads(
        (gen_dir / "llm_request.analysis.json").read_text()
    )
    assert llm_request_analysis_payload["prompt_id"] == "hyperpriors.single_chunk"
    assert llm_request_analysis_payload["prompt_version"] == "analysis"
    assert isinstance(llm_request_analysis_payload["system_prompt_excerpt"], str)
    assert isinstance(llm_request_analysis_payload["user_prompt_excerpt"], str)
    assert llm_request_analysis_payload["max_output_tokens"] is None
    assert llm_request_analysis_payload["user_prompt_excerpt"].startswith("Generation:")

    compiled_candidates = json.loads(
        (gen_dir / "compiled_action_candidates.json").read_text()
    )
    assert isinstance(compiled_candidates.get("actions"), list)
    assert len(compiled_candidates["actions"]) == 1
    assert {a["source_claim_ref"] for a in compiled_candidates["actions"]} == {
        "EXP-01",
    }

    assert (gen_dir / "analysis_report.md").exists()
    assert (gen_dir / "analysis_claims.json").exists()
    assert (gen_dir / "action_compile_report.json").exists()
    compile_report_payload = json.loads(
        (gen_dir / "action_compile_report.json").read_text()
    )
    assert compile_report_payload["proposed_actions_total"] == 1
    assert compile_report_payload["accepted_actions_total"] == 1
    assert compile_report_payload["proposed_algorithm_edge_action_count"] == 0
    assert compile_report_payload["accepted_algorithm_edge_action_count"] == 0
    assert "proposed_claims_used_by_actions" in compile_report_payload
    assert "accepted_claims_used_by_actions" in compile_report_payload
    assert "claim_coverage_ratio" in compile_report_payload
    assert "supported_claim_usage_ratio" in compile_report_payload
    assert "contradicted_actions_total" in compile_report_payload
    assert "supported_exploit_claims_used_by_actions" in compile_report_payload
    assert "inconclusive_exploit_claims_used_by_actions" in compile_report_payload
    assert "contradicted_exploit_claims_filtered_total" in compile_report_payload
    assert "repeated_target_share_delta" in compile_report_payload
    analysis_claims_payload = json.loads((gen_dir / "analysis_claims.json").read_text())
    assert isinstance(analysis_claims_payload["exploit_claims"], list)
    assert isinstance(analysis_claims_payload["explore_claims"], list)
    assert isinstance(analysis_claims_payload["resolved_exploit_claims"], list)
    assert isinstance(analysis_claims_payload["resolved_explore_claims"], list)
    assert len(analysis_claims_payload["resolved_exploit_claims"]) >= 1
    assert analysis_claims_payload["resolved_exploit_claims"][0]["strength"] in {
        "weak",
        "moderate",
        "strong",
    }
    assert "option_idx" in analysis_claims_payload["resolved_exploit_claims"][0]
    assert "option_label" in analysis_claims_payload["resolved_exploit_claims"][0]
    assert "claim_ref" in analysis_claims_payload["resolved_exploit_claims"][0]
    assert analysis_claims_payload["resolved_exploit_claims"][0]["support_class"] in {
        "supported",
        "contradicted",
        "inconclusive",
    }
    assert isinstance(
        analysis_claims_payload["resolved_exploit_claims"][0]["positive_hits"], int
    )
    assert isinstance(
        analysis_claims_payload["resolved_exploit_claims"][0]["negative_hits"], int
    )

    assert (gen_dir / "llm_system_prompt.analysis.txt").exists()
    assert (gen_dir / "llm_user_prompt.analysis.txt").exists()
    assert (gen_dir / "llm_response_raw.analysis.txt").exists()
    analysis_response_raw = (gen_dir / "llm_response_raw.analysis.txt").read_text(
        encoding="utf-8"
    )
    assert analysis_response_raw.startswith('{"reasoning":')
    assert (gen_dir / "llm_response_meta.analysis.json").exists()
    llm_meta_payload = json.loads(
        (gen_dir / "llm_response_meta.analysis.json").read_text()
    )
    assert llm_meta_payload["request_count"] == 1
    assert llm_meta_payload["retry_count"] == 0
    assert llm_meta_payload["parse_success"] is True
    assert llm_meta_payload["validation_success"] is True
    assert llm_meta_payload["provider_error_count"] is None
    assert llm_meta_payload["latency_ms"] is None
    assert llm_meta_payload["credential_slot"] is None
    assert llm_meta_payload["credential_rotation_count"] is None
    assert llm_meta_payload["tried_credential_slots"] is None
    assert llm_meta_payload["rate_limit_wait_count"] is None
    assert llm_meta_payload["rate_limit_wait_seconds_total"] is None
    assert llm_meta_payload["pool_retry_cycle_count"] is None
    assert (gen_dir / "effective_policy_effects.json").exists()
    effective_policy_effects = json.loads(
        (gen_dir / "effective_policy_effects.json").read_text()
    )
    assert (
        effective_policy_effects["schema_version"]
        == "hyperpriors.effective_policy_effects"
    )
    assert effective_policy_effects["run_id"] == state.run_id
    assert effective_policy_effects["generation"] == 0

    effective_path = (
        tmp_path
        / "artifacts"
        / "model_probabilities_raw"
        / "model_probabilities.effective.g0.json"
    )
    base_path = (
        tmp_path
        / "artifacts"
        / "model_probabilities_raw"
        / "model_probabilities.raw.g0.json"
    )
    assert base_path.exists()
    base_payload = json.loads(base_path.read_text())
    assert base_payload["artifact_type"] == "model_probabilities.raw"
    assert base_payload["generation"] == 0
    assert base_payload["run_id"] == state.run_id
    assert effective_path.exists()
    effective_payload = json.loads(effective_path.read_text())
    assert effective_payload["artifact_type"] == "model_probabilities.effective"
    assert effective_payload["generation"] == 0
    assert effective_payload["run_id"] == state.run_id


def test_single_chunk_llm_fails_when_prompt_encoder_compatibility_has_no_overlap(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _StubGateway(LLMGateway):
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
            _ = request
            _ = response_schema
            raise AssertionError("Gateway should not be called when encoding fails.")

    llm_executor = StructuredOutputExecutor(
        gateway=_StubGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4",),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    with pytest.raises(HyperpriorsConfigError, match="No overlap"):
        _ = gen.propose(state, gen_state, 0)


def test_effective_model_snapshot_gated_by_capture_model_probabilities_raw(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="noop",
        audit_enabled=True,
        audit_capture_model_probabilities_raw=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    gen = resolve_strategy(config)
    _ = gen.propose(state, gen_state, 0)

    effective_path = (
        tmp_path
        / "artifacts"
        / "model_probabilities_raw"
        / "model_probabilities.effective.g0.json"
    )
    base_path = (
        tmp_path
        / "artifacts"
        / "model_probabilities_raw"
        / "model_probabilities.raw.g0.json"
    )
    assert not base_path.exists()
    assert not effective_path.exists()


def test_single_chunk_llm_context_budget_failure_persists_full_prompt_text(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
        audit_capture_llm_prompt_text=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _ContextBudgetErrorGateway(LLMGateway):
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
            raise HyperpriorsContextBudgetExceededError(
                "Provider rejected prompt due context budget.",
                details={
                    "provider": "stub",
                    "prompt_id": request.prompt_id,
                    "prompt_version": request.prompt_version,
                },
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_ContextBudgetErrorGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )

    with pytest.raises(HyperpriorsContextBudgetExceededError) as exc:
        _ = gen.propose(state, gen_state, 0)

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert (gen_dir / "llm_request.analysis.json").exists()
    assert (gen_dir / "llm_system_prompt.analysis.txt").exists()
    assert (gen_dir / "llm_user_prompt.analysis.txt").exists()
    assert (gen_dir / "llm_system_prompt.analysis.full.txt").exists()
    assert (gen_dir / "llm_user_prompt.analysis.full.txt").exists()
    assert not (gen_dir / "llm_request.actions.json").exists()

    system_prompt = (gen_dir / "llm_system_prompt.analysis.full.txt").read_text()
    user_prompt = (gen_dir / "llm_user_prompt.analysis.full.txt").read_text()
    assert "[truncated]" not in system_prompt
    assert "[truncated]" not in user_prompt

    details = exc.value.details
    assert details.get("stage") == "analysis"
    assert details.get("generation") == 0
    assert (
        details.get("system_prompt_full_path") == "llm_system_prompt.analysis.full.txt"
    )
    assert details.get("user_prompt_full_path") == "llm_user_prompt.analysis.full.txt"
    assert details.get("system_prompt_full") == system_prompt
    assert details.get("user_prompt_full") == user_prompt


def test_single_chunk_llm_compiles_candidates_and_satisfies_explore_mix_policy(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
        audit_capture_llm_prompt_text=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _MixPolicyGateway(LLMGateway):
        def __init__(self) -> None:
            self.calls = 0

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
            self.calls += 1
            schema_id = response_schema.get("$id")
            if schema_id == "hyperpriors.single_chunk_analysis":
                return LLMResponse(
                    content_json={
                        "reasoning": "Good option dominates; bad is underexplored.",
                        "exploit_claims": [
                            {
                                "target": "Tunable",
                                "option_label": None,
                                "advice": {"type": "PreferCategorical"},
                                "strength": "strong",
                                "confidence": 0.80,
                                "rationale": "Strong prior.",
                            }
                        ],
                        "explore_claims": [
                            {
                                "target": "OtherChoice",
                                "option_label": None,
                                "advice": {"type": "PreferCategorical"},
                                "strength": "weak",
                                "confidence": 0.40,
                                "novelty": "Probe underexplored option.",
                                "rationale": "Informative unknown branch.",
                            }
                        ],
                    },
                    finish_reason="stop",
                )
            raise AssertionError("Actions-stage schema should not be requested.")

    gateway = _MixPolicyGateway()
    llm_executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    envelope, _ = _propose_and_apply(
        generator=gen,
        state=state,
        gen_state=gen_state,
        generation=0,
    )
    assert len(envelope.actions) == 1
    assert gateway.calls == 1

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert not (gen_dir / "error_report.json").exists()
    assert not (gen_dir / "llm_request.actions.mix_policy_repair.json").exists()
    compiled_candidates = json.loads(
        (gen_dir / "compiled_action_candidates.json").read_text()
    )
    assert all(
        action.get("source_claim_ref") != "EXR-01"
        for action in compiled_candidates.get("actions", [])
        if isinstance(action, dict)
    )
    compile_report = json.loads((gen_dir / "action_compile_report.json").read_text())
    assert compile_report["mix_policy_required"] is False
    assert compile_report["mix_policy_initially_satisfied"] is True
    assert compile_report["mix_policy_repair_attempted"] is False
    assert compile_report["mix_policy_satisfied"] is True
    assert compile_report["claim_coverage_policy_repair_attempted"] is False


def test_llm_request_artifact_gated_by_capture_llm_io(tmp_path: Path) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _EmptyGateway(LLMGateway):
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
            schema_id = response_schema.get("$id")
            if schema_id == "hyperpriors.single_chunk_analysis":
                return LLMResponse(
                    content_json={
                        "reasoning": "Weak evidence; low-confidence claims only.",
                        "exploit_claims": [
                            {
                                "target": "Tunable",
                                "option_label": None,
                                "advice": {"type": "PreferCategorical"},
                                "strength": "weak",
                                "confidence": 0.10,
                                "rationale": "weak",
                            }
                        ],
                        "explore_claims": [
                            {
                                "target": "OtherChoice",
                                "option_label": None,
                                "advice": {"type": "PreferCategorical"},
                                "strength": "weak",
                                "confidence": 0.10,
                                "novelty": "weak",
                                "rationale": "weak",
                            }
                        ],
                    },
                    finish_reason="stop",
                )
            return LLMResponse(
                content_json={
                    "actions": [],
                    "constraints": [],
                    "notes": None,
                },
                finish_reason="stop",
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_EmptyGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    _ = gen.propose(state, gen_state, 0)

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert not (gen_dir / "llm_request.analysis.json").exists()
    assert not (gen_dir / "llm_request.actions.json").exists()
    assert (gen_dir / "compiled_action_candidates.json").exists()


def test_llm_invalid_json_emits_parse_error_artifacts(tmp_path: Path) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
        audit_prompt_excerpt_chars=0,
        audit_capture_llm_prompt_text=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    raw = "{" + ("x" * 250_000)
    excerpt = raw[:400]

    class _InvalidJsonGateway(LLMGateway):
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
            _ = request, response_schema
            raise HyperpriorsSchemaValidationError(
                "LLM response content is not valid JSON.",
                details={
                    "content_excerpt": excerpt,
                    "content_length": len(raw),
                    "parse_error_message": "Unterminated string starting at",
                    "parse_error_pos": 129,
                    "finish_reason": "length",
                    "likely_truncated": True,
                },
                raw_content=raw,
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_InvalidJsonGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )

    with pytest.raises(HyperpriorsSchemaValidationError, match="not valid JSON"):
        _ = gen.propose(state, gen_state, 0)

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert (gen_dir / "llm_request.analysis.json").exists()
    assert (gen_dir / "llm_response_raw.analysis.txt").exists()
    assert (gen_dir / "llm_parse_error.analysis.json").exists()
    assert (gen_dir / "error_report.json").exists()

    llm_request_payload = json.loads(
        (gen_dir / "llm_request.analysis.json").read_text()
    )
    assert llm_request_payload["system_prompt_excerpt"] is None
    assert llm_request_payload["user_prompt_excerpt"] is None

    response_raw = (gen_dir / "llm_response_raw.analysis.txt").read_text(
        encoding="utf-8"
    )
    assert not response_raw.endswith("...[truncated]\n")
    assert len(response_raw) == len(raw)

    parse_error = json.loads((gen_dir / "llm_parse_error.analysis.json").read_text())
    assert parse_error["schema_version"] == "hyperpriors.llm_parse_error"
    assert parse_error["error_type"] == "HyperpriorsSchemaValidationError"
    assert parse_error["truncated"] is False
    assert parse_error["parse_diagnostics"]["parse_error_message"] is not None
    assert parse_error["parse_diagnostics"]["parse_error_pos"] == 129
    assert parse_error["parse_diagnostics"]["finish_reason"] == "length"
    assert parse_error["parse_diagnostics"]["likely_truncated"] is True

    error_report = json.loads((gen_dir / "error_report.json").read_text())
    assert error_report["stage"] == "gateway_call"


def test_analysis_template_echo_is_rejected_with_typed_error(tmp_path: Path) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _TemplateEchoGateway(LLMGateway):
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
            _ = request, response_schema
            return LLMResponse(
                content_json={
                    "reasoning": "<scratchpad before decision fields>",
                    "exploit_claims": [
                        {
                            "target": "AlgorithmNameFromALG",
                            "option_label": None,
                            "advice": {"type": "PreferCategorical"},
                            "strength": "strong",
                            "confidence": 0.78,
                            "rationale": "<why this algorithm choice is exploitative>",
                        },
                        {
                            "target": "AnotherAlgorithmNameFromALG",
                            "option_label": None,
                            "advice": {"type": "AvoidCategorical"},
                            "strength": "moderate",
                            "confidence": 0.74,
                            "rationale": "<why this algorithm choice is exploitative>",
                        },
                    ],
                    "explore_claims": [
                        {
                            "target": "AlgorithmNameFromALG",
                            "option_label": None,
                            "advice": {"type": "PreferCategorical"},
                            "strength": "weak",
                            "confidence": 0.42,
                            "novelty": "<why this algorithm choice is exploratory>",
                            "rationale": "<what uncertainty this explores>",
                        },
                        {
                            "target": "AnotherAlgorithmNameFromALG",
                            "option_label": None,
                            "advice": {"type": "PreferCategorical"},
                            "strength": "moderate",
                            "confidence": 0.39,
                            "novelty": "<why this algorithm choice is exploratory>",
                            "rationale": "<what uncertainty this explores>",
                        },
                    ],
                },
                finish_reason="stop",
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_TemplateEchoGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    with pytest.raises(HyperpriorsTemplateEchoError, match="template/example") as exc:
        _ = gen.propose(state, gen_state, 0)
    assert exc.value.details.get("reason") == "template_echo_detected"
    assert exc.value.details.get("exact_template_match") is False
    assert exc.value.details.get("placeholder_token_detected") is True

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    parse_error = json.loads((gen_dir / "llm_parse_error.analysis.json").read_text())
    assert parse_error["error_type"] == "HyperpriorsTemplateEchoError"
    assert parse_error["parse_diagnostics"]["parse_error_message"] is None
    assert parse_error["parse_diagnostics"]["parse_error_pos"] is None
    assert parse_error["parse_diagnostics"]["finish_reason"] is None
    assert parse_error["parse_diagnostics"]["likely_truncated"] is None
    error_report = json.loads((gen_dir / "error_report.json").read_text())
    typed = error_report["details"]["typed_error_details"]
    assert typed["reason"] == "template_echo_detected"
    assert typed["exact_template_match"] is False


def test_llm_prompt_text_files_are_gated(tmp_path: Path) -> None:
    class _EmptyGateway(LLMGateway):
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
            schema_id = response_schema.get("$id")
            if schema_id == "hyperpriors.single_chunk_analysis":
                return LLMResponse(
                    content_json={
                        "reasoning": "Weak evidence; low-confidence claims only.",
                        "exploit_claims": [
                            {
                                "target": "Tunable",
                                "option_label": None,
                                "advice": {"type": "PreferCategorical"},
                                "strength": "weak",
                                "confidence": 0.10,
                                "rationale": "weak",
                            }
                        ],
                        "explore_claims": [
                            {
                                "target": "OtherChoice",
                                "option_label": None,
                                "advice": {"type": "PreferCategorical"},
                                "strength": "weak",
                                "confidence": 0.10,
                                "novelty": "weak",
                                "rationale": "weak",
                            }
                        ],
                    },
                    finish_reason="stop",
                )
            return LLMResponse(
                content_json={
                    "actions": [],
                    "constraints": [],
                    "notes": None,
                },
                finish_reason="stop",
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_EmptyGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    base = dict(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
        audit_prompt_excerpt_chars=0,
    )

    config_no_text = HyperpriorsConfig(
        **base,
        audit_capture_llm_prompt_text=False,
    )
    state = _make_state(run_root=tmp_path / "no_text", config=config_no_text)
    gen = resolve_strategy(
        config_no_text,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    _ = gen.propose(state, GenerationState(number=0), 0)
    gen_dir = tmp_path / "no_text" / "artifacts" / "hyperpriors" / "gen_0000"
    assert not (gen_dir / "llm_system_prompt.analysis.txt").exists()
    assert not (gen_dir / "llm_user_prompt.analysis.txt").exists()
    assert not (gen_dir / "llm_system_prompt.actions.txt").exists()
    assert not (gen_dir / "llm_user_prompt.actions.txt").exists()

    config_with_text = HyperpriorsConfig(
        **base,
        audit_capture_llm_prompt_text=True,
    )
    state2 = _make_state(run_root=tmp_path / "with_text", config=config_with_text)
    gen2 = resolve_strategy(
        config_with_text,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    _ = gen2.propose(state2, GenerationState(number=0), 0)
    gen_dir2 = tmp_path / "with_text" / "artifacts" / "hyperpriors" / "gen_0000"
    assert (gen_dir2 / "llm_system_prompt.analysis.txt").exists()
    assert (gen_dir2 / "llm_user_prompt.analysis.txt").exists()
    assert not (gen_dir2 / "llm_system_prompt.actions.txt").exists()
    assert not (gen_dir2 / "llm_user_prompt.actions.txt").exists()


def test_llm_backend_executor_error_emits_error_report(tmp_path: Path) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=True,
        audit_prompt_excerpt_chars=0,
        audit_capture_llm_prompt_text=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _FailingGateway(LLMGateway):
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
            raise HyperpriorsTransportError(
                "test transport error", details={"retryable": False}
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_FailingGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    with pytest.raises(HyperpriorsTransportError, match="test transport error"):
        _ = gen.propose(state, gen_state, 0)

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    assert (gen_dir / "error_report.json").exists()
    error_payload = json.loads((gen_dir / "error_report.json").read_text())
    assert error_payload["backend"] == "llm"
    assert error_payload["stage"] == "gateway_call"
    assert (gen_dir / "llm_request.analysis.json").exists()


def test_hscn_v4_surface_is_grouped_categorical_only_and_deterministic() -> None:
    surface = ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-x",
        generation=0,
        created_at_utc="2026-02-28T00:00:00Z",
        strategy="single_chunk",
        chunks=(
            ChunkSpec(
                chunk_id="tier1.global",
                label="tier1",
                token_budget_hint=0,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id="tier1.global",
                target="A_mode",
                target_family="parameter",
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="off"),
                    OptionCatalogEntry(option_idx=1, label="on"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="test",
                    notes="fixture",
                ),
                bounds=CategoricalBounds(),
            ),
            CategoricalTarget(
                chunk_id="tier1.global",
                target="B_mode",
                target_family="parameter",
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="off"),
                    OptionCatalogEntry(option_idx=1, label="on"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="test",
                    notes="fixture",
                ),
                bounds=CategoricalBounds(),
            ),
            BooleanTarget(
                chunk_id="tier1.global",
                target="C_flag",
                kind="boolean",
                bounds=BooleanBounds(
                    p_true_min=0.0,
                    p_true_max=1.0,
                ),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=8,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=2,
            max_resample_retries=3,
        ),
    )

    rendered = _render_action_surface_lines(surface)
    assert rendered.startswith(
        "HSCN-v4|chunk=tier1.global|kind=categorical_only|targets=2|groups=2"
    )
    assert "ALG|A|1" in rendered
    assert 'TGT|"A_mode"|[["off",1.0],["on",1.0]]' in rendered
    assert "ALG|B|1" in rendered
    assert 'TGT|"B_mode"|[["off",1.0],["on",1.0]]' in rendered
    assert "C_flag" not in rendered
    assert "kind=boolean" not in rendered

    legacy_lines = [
        "- target=A_mode chunk_id=tier1.global kind=categorical n_options=2",
        "  - option_idx=0 label=off",
        "  - option_idx=1 label=on",
        "- target=B_mode chunk_id=tier1.global kind=categorical n_options=2",
        "  - option_idx=0 label=off",
        "  - option_idx=1 label=on",
        "- target=C_flag chunk_id=tier1.global kind=boolean",
    ]
    legacy_rendered = "\n".join(legacy_lines)
    assert len(rendered) < len(legacy_rendered)


def test_analysis_claim_resolution_requires_exact_target_handle_match() -> None:
    analysis_payload = {
        "exploit_claims": [
            {
                "target": "Algo-B",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "confidence": 0.80,
                "rationale": "strong exploit signal",
            }
        ],
        "explore_claims": [],
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "__ALGORITHM_GLOBAL__",
                "target_family": "algorithm_global",
                "option_catalog": [
                    {"option_idx": 0, "label": "AlgoA"},
                    {"option_idx": 1, "label": "AlgoB"},
                ],
            },
        ]
    }
    resolution = _resolve_analysis_claims(
        analysis_payload=analysis_payload,
        surface_index_payload=surface_payload,
    )
    assert len(resolution.exploit_claims) == 0
    assert resolution.unresolved_claims == (
        {
            "bucket": "exploit",
            "claim": {
                "target": "Algo-B",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "confidence": 0.80,
                "rationale": "strong exploit signal",
            },
            "reason": "single_chunk_algorithm_target_required",
        },
    )


def test_analysis_claim_resolution_enforces_claim_uniqueness_and_bucket_consistency() -> (
    None
):
    analysis_payload = {
        "exploit_claims": [
            {
                "target": "Tunable",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "confidence": 0.85,
                "rationale": "strong immediate signal",
            },
            {
                "target": "Tunable",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "strength": "moderate",
                "confidence": 0.83,
                "rationale": "duplicate exploit claim",
            },
        ],
        "explore_claims": [
            {
                "target": "Tunable",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "strength": "weak",
                "confidence": 0.45,
                "novelty": "underexplored branch",
                "rationale": "would reduce uncertainty",
            }
        ],
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "__ALGORITHM_GLOBAL__",
                "target_family": "algorithm_global",
                "option_catalog": [
                    {"option_idx": 0, "label": "Tunable"},
                    {"option_idx": 1, "label": "OtherChoice"},
                ],
            }
        ]
    }
    resolution = _resolve_analysis_claims(
        analysis_payload=analysis_payload,
        surface_index_payload=surface_payload,
    )
    assert len(resolution.exploit_claims) == 1
    assert len(resolution.explore_claims) == 0
    reasons = [item.get("reason") for item in resolution.unresolved_claims]
    assert "duplicate_claim_in_bucket" in reasons
    assert "conflicts_with_exploit_claim" in reasons


def test_label_resolution_rejects_ambiguous_option_label_with_explicit_reason() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "claim aligned",
                "source_claim_ref": "EXP-01",
            }
        ],
        "constraints": [],
        "notes": "claim aligned",
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "good"},
                    {"option_idx": 1, "label": "GOOD"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "supported"},
    )
    assert canonical["actions"] == []
    assert len(rejected) == 1
    assert rejected[0].reason == "ambiguous_option_label"
    assert rejected[0].details["target"] == "Tunable_mode"


def test_label_resolution_requires_target_family_for_categorical_surface() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "claim aligned",
                "source_claim_ref": "EXP-01",
            }
        ],
        "constraints": [],
        "notes": "claim aligned",
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    with pytest.raises(HyperpriorsConfigError, match="target_family"):
        _resolve_label_actions_to_canonical_envelope(
            run_id="run-1",
            generation=0,
            candidate_payload=candidate_payload,
            surface_payload=surface_payload,
            claim_ref_support_map={"EXP-01": "supported"},
        )


def test_label_resolution_rejects_missing_source_claim_ref() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "claim aligned",
            }
        ],
        "constraints": [],
        "notes": "claim aligned",
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "supported"},
    )
    assert canonical["actions"] == []
    assert len(rejected) == 1
    assert rejected[0].details["reason"] == "missing_source_claim_ref"


def test_label_resolution_rejects_unknown_source_claim_ref() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "claim aligned",
                "source_claim_ref": "EXP-99",
            }
        ],
        "constraints": [],
        "notes": "claim aligned",
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "supported"},
    )
    assert canonical["actions"] == []
    assert len(rejected) == 1
    assert rejected[0].details["reason"] == "unknown_source_claim_ref"


def test_label_resolution_rejects_derived_actions_without_notes() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "derived action",
                "source_claim_ref": None,
            }
        ],
        "constraints": [],
        "notes": None,
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "supported"},
    )
    assert canonical["actions"] == []
    assert len(rejected) == 1
    assert (
        rejected[0].details["reason"] == "derived_action_requires_notes_justification"
    )


def test_label_resolution_allows_contradicted_claim_actions_without_notes() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "retain contradicted claim",
                "source_claim_ref": "EXP-01",
            }
        ],
        "constraints": [],
        "notes": None,
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "contradicted"},
    )
    assert len(canonical["actions"]) == 1
    assert rejected == ()


def test_label_resolution_allows_contradicted_claim_actions_with_notes() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "PreferCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "retain contradicted claim",
                "source_claim_ref": "EXP-01",
            }
        ],
        "constraints": [],
        "notes": "Contradicted claim retained for explicit uncertainty probe.",
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "contradicted"},
    )
    assert len(canonical["actions"]) == 1
    assert rejected == ()


def test_label_resolution_allows_contradicted_avoid_actions_without_notes() -> None:
    candidate_payload = {
        "actions": [
            {
                "type": "AvoidCategorical",
                "target": "Tunable_mode",
                "option_label": "good",
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "retain contradicted avoid claim",
                "source_claim_ref": "EXP-01",
            }
        ],
        "constraints": [],
        "notes": None,
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "Tunable_mode",
                "target_family": "parameter",
                "option_catalog": [
                    {"option_idx": 0, "label": "bad"},
                    {"option_idx": 1, "label": "good"},
                ],
            }
        ]
    }
    canonical, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=0,
        candidate_payload=candidate_payload,
        surface_payload=surface_payload,
        claim_ref_support_map={"EXP-01": "contradicted"},
    )
    assert rejected == ()
    assert canonical["actions"] == [
        {
            "type": "AvoidCategorical",
            "chunk_id": "tier1.global",
            "target": "Tunable_mode",
            "option_idx": 1,
            "strength": "moderate",
            "confidence": 0.8,
            "rationale": "retain contradicted avoid claim",
        }
    ]


def test_single_chunk_llm_non_algorithm_target_is_rejected_with_explicit_reason(
    tmp_path: Path,
) -> None:
    config = HyperpriorsConfig(
        enabled=True,
        backend="llm",
        audit_enabled=True,
        audit_capture_llm_io=False,
    )
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)

    class _UnknownLabelGateway(LLMGateway):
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
            _ = request
            schema_id = response_schema.get("$id")
            if schema_id != "hyperpriors.single_chunk_analysis":
                raise AssertionError(f"Unexpected schema id: {schema_id!r}")
            return LLMResponse(
                content_json={
                    "reasoning": "Confident exploit claim but target is not an algorithm.",
                    "exploit_claims": [
                        {
                            "target": "Tunable_mode",
                            "option_label": None,
                            "advice": {"type": "PreferCategorical"},
                            "strength": "strong",
                            "confidence": 0.80,
                            "rationale": "strong",
                        }
                    ],
                    "explore_claims": [],
                },
                finish_reason="stop",
            )

    llm_executor = StructuredOutputExecutor(
        gateway=_UnknownLabelGateway(),
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=None,
        max_repair_attempts=0,
    )
    llm_runtime_config = HyperpriorsLLMRuntimeConfig(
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
        prompt_encodings=("hscn_v4", "json_v1"),
    )

    gen = resolve_strategy(
        config,
        llm_runtime_config=llm_runtime_config,
        llm_executor=llm_executor,
    )
    envelope, _ = _propose_and_apply(
        generator=gen,
        state=state,
        gen_state=gen_state,
        generation=0,
    )
    assert len(envelope.actions) == 0

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    compiled = json.loads((gen_dir / "compiled_action_candidates.json").read_text())
    assert compiled["actions"] == []
    analysis_claims = json.loads((gen_dir / "analysis_claims.json").read_text())
    assert analysis_claims["resolved_exploit_claims"] == []
    assert len(analysis_claims["unresolved_claims"]) == 1
    assert (
        analysis_claims["unresolved_claims"][0]["reason"]
        == "single_chunk_algorithm_target_required"
    )


def test_analysis_claim_resolution_rejects_missing_strength() -> None:
    analysis_payload = {
        "exploit_claims": [
            {
                "target": "Tunable",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "confidence": 0.8,
                "rationale": "Positive evidence dominates.",
            }
        ],
        "explore_claims": [],
    }
    surface_payload = {
        "targets": [
            {
                "kind": "categorical",
                "target": "__ALGORITHM_GLOBAL__",
                "target_family": "algorithm_global",
                "option_catalog": [
                    {"option_idx": 0, "label": "Tunable"},
                    {"option_idx": 1, "label": "OtherChoice"},
                ],
            }
        ]
    }

    resolution = _resolve_analysis_claims(
        analysis_payload=analysis_payload,
        surface_index_payload=surface_payload,
    )

    assert resolution.exploit_claims == ()
    assert resolution.unresolved_claims == (
        {
            "bucket": "exploit",
            "claim": {
                "target": "Tunable",
                "option_label": None,
                "advice": {"type": "PreferCategorical"},
                "confidence": 0.8,
                "rationale": "Positive evidence dominates.",
            },
            "reason": "invalid_strength",
        },
    )


def test_validation_rejects_invalid_references(tmp_path: Path) -> None:
    """Invalid action references are rejected with explicit reason codes."""

    config = HyperpriorsConfig(enabled=True, backend="noop", audit_enabled=True)
    state = _make_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)
    gen = resolve_strategy(config)

    invalid_envelope_payload = {
        "schema_version": "hyperpriors.action_envelope.tier1",
        "run_id": state.run_id,
        "generation": 0,
        "actions": [
            {
                "type": "PreferCategorical",
                "chunk_id": "tier1.global",
                "target": "DOES_NOT_EXIST",
                "option_idx": 0,
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "test invalid reference",
            }
        ],
        "constraints": [],
        "notes": "test invalid reference",
    }

    with patch(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk.backends"
        ".NoopProposer.propose",
        return_value=invalid_envelope_payload,
    ):
        envelope, applied = _propose_and_apply(
            generator=gen,
            state=state,
            gen_state=gen_state,
            generation=0,
        )

    assert (
        len(envelope.actions) == 1
    ), "Raw proposed envelope should preserve invalid action."
    assert (
        len(applied.validated_envelope.actions) == 0
    ), "Runtime validation must reject invalid actions."

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    report = json.loads((gen_dir / "validation_report.json").read_text())
    assert report["input_counts"]["actions"] == 1
    assert report["accepted_counts"]["actions"] == 0
    assert len(report["rejected_actions"]) == 1
    assert report["rejected_actions"][0]["reason"] == "unknown_target"


# ---------------------------------------------------------------------------
# Rules backend integration.
# ---------------------------------------------------------------------------


class HashingVectorizer(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class OrdinalEncoder(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class DictionaryLearning(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class VarianceThreshold(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class NMF(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class RulesBooleanAlg(AlgorithmBase):
    def __init__(self, *, shrink: BooleanValue() = True) -> None:
        self.shrink = bool(shrink)

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class RulesNumericAlg(AlgorithmBase):
    def __init__(self, *, rate: ContinuousValue(0.1, 10.0) = 1.0) -> None:
        self.rate = float(rate)

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class RulesCategoricalAlg(AlgorithmBase):
    def __init__(
        self,
        *,
        vec: CategoricalValue("HashingVectorizer", "TfidfVectorizer") = (
            "TfidfVectorizer"
        ),
    ) -> None:
        self.vec = str(vec)

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


_RULES_GRAPH_ALGORITHMS = [
    HashingVectorizer,
    OrdinalEncoder,
    DictionaryLearning,
    VarianceThreshold,
    NMF,
    RulesBooleanAlg,
    RulesNumericAlg,
    RulesCategoricalAlg,
]


_RULES_TABLE_ASSET = str(
    Path(__file__).resolve().parents[3]
    / "examples"
    / "experiments"
    / "assets"
    / "negative_guidance"
    / "rules_static_components.json"
)


def _make_rules_state(
    *,
    run_root: Path,
    config: HyperpriorsConfig,
    generations: tuple[Generation, ...] = (),
    algorithms: list[type[AlgorithmBase]] | None = None,
) -> SearchState:
    graph = build_prefix_graph(
        algorithms=list(_RULES_GRAPH_ALGORITHMS if algorithms is None else algorithms),
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    return SearchState(
        run_id="rules-run",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=config,
        hyperpriors_generator=None,
        artifacts_root=run_root / "artifacts",
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
        generations=generations,
        generation_telemetry_recorder=_discard_generation_telemetry_extension,
    )


def _rules_evidence(
    *,
    evaluation_id: str,
    generation: int,
    status: str,
    components: list[str],
    params: dict[str, object] | None = None,
    trace: SamplerTrace | None = None,
    error_message: str | None = None,
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="rules-run",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr="p",
        pipeline_json={
            "algorithms": [
                {"module": "test", "name": name, "params": dict(params or {})}
                for name in components
            ]
        },
        pipeline_hash=f"h-{evaluation_id}",
        source="base",
        sampler_trace=trace or {},
        status=status,  # type: ignore[arg-type]
        fitness=(0.5,) if status == "SUCCESS" else None,
        error_message=error_message,
    )


def _rules_summary_path(run_root: Path, generation: int) -> Path:
    return (
        run_root
        / "artifacts"
        / "hyperpriors"
        / f"gen_{generation:04d}"
        / "rules_summary.json"
    )


def _assert_rules_ledger_reconciles(actions: dict[str, object]) -> None:
    assert (
        actions["raw_candidate_count"]
        == actions["duplicate_dropped_count"] + actions["after_deduplication_count"]
    )
    assert (
        actions["after_deduplication_count"]
        == actions["conflict_dropped_count"] + actions["after_conflict_count"]
    )
    assert (
        actions["after_conflict_count"]
        == actions["composition_merged_count"] + actions["after_composition_count"]
    )
    assert (
        actions["after_composition_count"]
        == actions["budget_dropped_count"] + actions["submitted_count"]
    )
    assert (
        actions["submitted_count"]
        == actions["validation_rejected_count"] + actions["accepted_count"]
    )
    decisions = actions["decisions"]
    assert isinstance(decisions, list)
    dispositions: dict[str, int] = {}
    for row in decisions:
        dispositions[row["disposition"]] = dispositions.get(row["disposition"], 0) + 1
    assert dispositions.get("duplicate", 0) == actions["duplicate_dropped_count"]
    assert dispositions.get("conflict", 0) == actions["conflict_dropped_count"]
    assert (
        dispositions.get("composition_merged", 0) == actions["composition_merged_count"]
    )
    assert dispositions.get("budget_dropped", 0) == actions["budget_dropped_count"]
    assert (
        dispositions.get("validation_rejected", 0)
        == actions["validation_rejected_count"]
    )
    assert dispositions.get("accepted", 0) == actions["accepted_count"]


def test_rules_dispatch_delivers_full_failed_evidence_history(
    tmp_path: Path,
) -> None:
    """rules_online sees failures and successes from every prior generation."""

    gen0 = Generation(
        number=0,
        evidence=(
            _rules_evidence(
                evaluation_id="e0-f",
                generation=0,
                status="ERROR",
                components=["RulesBooleanAlg"],
            ),
            _rules_evidence(
                evaluation_id="e0-s",
                generation=0,
                status="SUCCESS",
                components=["RulesNumericAlg"],
            ),
        ),
    )
    gen1 = Generation(
        number=1,
        evidence=(
            _rules_evidence(
                evaluation_id="e1-f",
                generation=1,
                status="ERROR",
                components=["RulesBooleanAlg"],
            ),
        ),
    )
    config = HyperpriorsConfig(
        enabled=True,
        backend="rules_online",
        evidence_window_gens=2,
        audit_enabled=True,
    )
    state = _make_rules_state(
        run_root=tmp_path, config=config, generations=(gen0, gen1)
    )
    gen_state = GenerationState(number=2)
    generator = resolve_strategy(config)
    _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=2
    )

    summary = json.loads(_rules_summary_path(tmp_path, 2).read_text())
    assert summary["schema_version"] == "hyperpriors.rules_summary.v1"
    assert summary["backend"] == "rules_online"
    assert summary["evidence"]["generation_ids"] == [0, 1]
    assert summary["evidence"]["total"] == 3
    assert summary["evidence"]["failed"] == 2
    assert summary["evidence"]["successful"] == 1
    # f=2 for RulesBooleanAlg across generations 0 and 1: the online layer is
    # cumulative, which is only possible with full-history delivery.
    selected = summary["online_components"]["selected"]
    assert [row["component"] for row in selected] == ["RulesBooleanAlg"]
    assert selected[0]["failure_count"] == 2


def test_rules_prior_generations_only(tmp_path: Path) -> None:
    """The proposed generation's own evidence is never visible."""

    gen0 = Generation(
        number=0,
        evidence=(
            _rules_evidence(
                evaluation_id="e0-f",
                generation=0,
                status="ERROR",
                components=["RulesBooleanAlg"],
            ),
        ),
    )
    config = HyperpriorsConfig(enabled=True, backend="rules_online", audit_enabled=True)
    state = _make_rules_state(run_root=tmp_path, config=config, generations=(gen0,))
    gen_state = GenerationState(number=1)
    generator = resolve_strategy(config)
    _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=1
    )

    summary = json.loads(_rules_summary_path(tmp_path, 1).read_text())
    assert summary["evidence"]["generation_ids"] == [0]
    assert summary["evidence"]["total"] == 1


def test_rules_empty_evidence_static_rows_and_absent_components_skip(
    tmp_path: Path,
) -> None:
    """Generation 0: static table applies for rules; absent components skip."""

    config = HyperpriorsConfig(
        enabled=True,
        backend="rules",
        rules_table_path=_RULES_TABLE_ASSET,
        audit_enabled=True,
    )
    state = _make_rules_state(run_root=tmp_path, config=config, algorithms=[Tunable])
    gen_state = GenerationState(number=0)
    generator = resolve_strategy(config)
    envelope, _ = _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=0
    )

    # None of the supplied table's components exist in this search space: the
    # dataset-agnostic backend skips each with a typed audit reason.
    assert len(envelope.actions) == 0
    summary = json.loads(_rules_summary_path(tmp_path, 0).read_text())
    assert summary["static"]["enabled"] is True
    assert len(summary["static"]["selected"]) == 5
    assert summary["actions"]["raw_candidate_count"] == 0
    _assert_rules_ledger_reconciles(summary["actions"])


def test_rules_online_empty_evidence_no_actions(tmp_path: Path) -> None:
    config = HyperpriorsConfig(enabled=True, backend="rules_online", audit_enabled=True)
    state = _make_rules_state(run_root=tmp_path, config=config)
    gen_state = GenerationState(number=0)
    generator = resolve_strategy(config)
    envelope, _ = _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=0
    )

    assert len(envelope.actions) == 0
    summary = json.loads(_rules_summary_path(tmp_path, 0).read_text())
    assert summary["static"]["enabled"] is False
    assert summary["static"]["corpus_fingerprint"] is None
    assert summary["static"]["selected"] == []


def test_rules_online_never_loads_table_resource(tmp_path: Path) -> None:
    """rules_online must not read any static table file at all."""

    config = HyperpriorsConfig(enabled=True, backend="rules_online", audit_enabled=True)
    with patch(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk.generator."
        "load_rules_table_from_path",
        side_effect=AssertionError("rules_online read a static table"),
    ):
        generator = resolve_strategy(config)
        state = _make_rules_state(run_root=tmp_path, config=config)
        gen_state = GenerationState(number=0)
        envelope, _ = _propose_and_apply(
            generator=generator, state=state, gen_state=gen_state, generation=0
        )
    assert len(envelope.actions) == 0


def test_rules_requires_experiment_supplied_table() -> None:
    """backend='rules' has no default table: no path -> explicit wiring error."""

    with pytest.raises(ValueError, match="rules_table_path"):
        resolve_strategy(HyperpriorsConfig(enabled=True, backend="rules"))

    rules_config = HyperpriorsConfig(
        enabled=True, backend="rules", rules_table_path=_RULES_TABLE_ASSET
    )
    with patch(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk.generator."
        "load_rules_table_from_path",
        side_effect=AssertionError("expected experiment-supplied table load"),
    ):
        with pytest.raises(
            AssertionError, match="expected experiment-supplied table load"
        ):
            resolve_strategy(rules_config)


def test_heuristic_dispatch_unchanged_by_rules_wiring(tmp_path: Path) -> None:
    """The heuristic branch still receives the positive-only evidence view."""

    gen0 = Generation(
        number=0,
        evidence=(
            _rules_evidence(
                evaluation_id="e0-f",
                generation=0,
                status="ERROR",
                components=["RulesBooleanAlg"],
                trace={
                    "0000.method": "boolean",
                    "0000.handle": "RulesBooleanAlg_shrink",
                    "0000.value": False,
                },
            ),
        ),
    )
    config = HyperpriorsConfig(enabled=True, backend="heuristic", audit_enabled=True)
    state = _make_rules_state(run_root=tmp_path, config=config, generations=(gen0,))
    gen_state = GenerationState(number=1)
    generator = resolve_strategy(config)
    envelope, _ = _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=1
    )

    # Failures are invisible to the heuristic proposer; the rules wiring must
    # not have changed that, and no rules artifact may appear.
    assert len(envelope.actions) == 0
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    assert (gen_dir / "action_envelope.json").exists()
    assert not (gen_dir / "rules_summary.json").exists()


def test_rules_composed_effective_values(tmp_path: Path) -> None:
    """Static tiers, projection, and Boolean composition through the real
    apply path."""

    failures = tuple(
        _rules_evidence(
            evaluation_id=f"f{i}",
            generation=0,
            status="ERROR",
            components=["RulesBooleanAlg"],
            trace={
                "0000.method": "boolean",
                "0000.handle": "RulesBooleanAlg_shrink",
                "0000.value": False,
            },
        )
        for i in range(4)
    )
    success = _rules_evidence(
        evaluation_id="s0",
        generation=0,
        status="SUCCESS",
        components=["RulesBooleanAlg"],
        trace={
            "0000.method": "boolean",
            "0000.handle": "RulesBooleanAlg_shrink",
            "0000.value": False,
        },
    )
    gen0 = Generation(number=0, evidence=(*failures, success))
    config = HyperpriorsConfig(
        enabled=True,
        backend="rules",
        rules_table_path=_RULES_TABLE_ASSET,
        audit_enabled=True,
    )
    state = _make_rules_state(run_root=tmp_path, config=config, generations=(gen0,))
    gen_state = GenerationState(number=1)
    generator = resolve_strategy(config)
    _envelope, applied = _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=1
    )

    effective = applied.build_result.effective_model

    # The five static component weights are reduced by the granted tier's
    # odds multiplier through the real apply path.
    expected_divisors = {
        "HashingVectorizer": 6.0,
        "OrdinalEncoder": 6.0,
        "DictionaryLearning": 6.0,
        "VarianceThreshold": 3.0,
        "NMF": 3.0,
    }
    for component, divisor in expected_divisors.items():
        weight = effective.get_pipe_node_weight(component)
        assert weight is not None
        assert weight == pytest.approx(1.0 / divisor, rel=1e-12), component

    # L2: RulesBooleanAlg failed 4/5 exposures -> moderate avoid (odds 4).
    weight = effective.get_pipe_node_weight("RulesBooleanAlg")
    assert weight is not None
    assert weight == pytest.approx(1.0 / 3.0, rel=1e-12)

    # L3: the moderate Boolean prior (p=0.75, weight 1.0 -> blend 1/2) composes
    # with the Base p=0.5 through _compose_boolean.
    assert effective.get_boolean("RulesBooleanAlg_shrink") == pytest.approx(0.625)

    # Projection: the algorithm_global avoid score multiplies matching
    # parameter-target options, so the nested "HashingVectorizer" option of
    # RulesCategoricalAlg_vec is divided by 6 as well.
    surface_payload = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0001"
            / "action_surface_index.json"
        ).read_text()
    )
    vec_targets = [
        t
        for t in surface_payload["targets"]
        if t["target"] == "RulesCategoricalAlg_vec"
    ]
    assert len(vec_targets) == 1
    labels = [entry["label"] for entry in vec_targets[0]["option_catalog"]]
    weights = effective.get_categorical(
        "RulesCategoricalAlg_vec", n_options=len(labels)
    )
    assert weights is not None
    by_label = dict(zip(labels, weights, strict=True))
    assert by_label["HashingVectorizer"] == pytest.approx(1.0 / 6.0, rel=1e-12)
    assert by_label["TfidfVectorizer"] == pytest.approx(1.0, rel=1e-12)

    # At least five effective effects, and the realized count is recorded.
    effects = applied.build_result.diagnostics.effects
    assert len(effects) >= 5
    summary = json.loads(_rules_summary_path(tmp_path, 1).read_text())
    assert summary["actions"]["effective_effect_count"] == len(effects)
    assert summary["actions"]["accepted_count"] == 7
    _assert_rules_ledger_reconciles(summary["actions"])

    boolean_effects = [
        effect for effect in effects if effect.effect_kind == "boolean_prior_shift"
    ]
    assert len(boolean_effects) == 1
    assert boolean_effects[0].effective_probability == pytest.approx(0.625)


def test_rules_summary_reconciles_with_validation_artifacts(
    tmp_path: Path,
) -> None:
    gen0 = Generation(
        number=0,
        evidence=(
            _rules_evidence(
                evaluation_id="e0-f1",
                generation=0,
                status="ERROR",
                components=["RulesBooleanAlg"],
            ),
            _rules_evidence(
                evaluation_id="e0-f2",
                generation=0,
                status="ERROR",
                components=["RulesBooleanAlg"],
            ),
        ),
    )
    config = HyperpriorsConfig(
        enabled=True,
        backend="rules",
        rules_table_path=_RULES_TABLE_ASSET,
        audit_enabled=True,
    )
    state = _make_rules_state(run_root=tmp_path, config=config, generations=(gen0,))
    gen_state = GenerationState(number=1)
    generator = resolve_strategy(config)
    _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=1
    )

    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    summary = json.loads((gen_dir / "rules_summary.json").read_text())
    _assert_rules_ledger_reconciles(summary["actions"])

    envelope_payload = json.loads((gen_dir / "action_envelope.json").read_text())
    canonical = json.dumps(
        envelope_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    assert summary["envelope_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert summary["actions"]["submitted_count"] == len(envelope_payload["actions"])

    validation_report = json.loads((gen_dir / "validation_report.json").read_text())
    assert summary["actions"]["accepted_count"] == len(
        validation_report["accepted_actions"]
    )
    effects_payload = json.loads(
        (gen_dir / "effective_policy_effects.json").read_text()
    )
    assert summary["actions"]["effective_effect_count"] == len(
        effects_payload["effects"]
    )


def test_rules_clamp_merge_and_validator_safety_net(tmp_path: Path) -> None:
    """The proposer owns clamp merging; the validator registry is a net."""

    gen0 = Generation(
        number=0,
        evidence=(
            _rules_evidence(
                evaluation_id="c1",
                generation=0,
                status="ERROR",
                components=["RulesNumericAlg"],
                params={"rate": 0.2},
                error_message="rate must be at least 0.5",
            ),
            _rules_evidence(
                evaluation_id="c2",
                generation=0,
                status="ERROR",
                components=["RulesNumericAlg"],
                params={"rate": 5.0},
                error_message="rate must be at most 2.0",
            ),
        ),
    )
    config = HyperpriorsConfig(enabled=True, backend="rules_online", audit_enabled=True)
    state = _make_rules_state(run_root=tmp_path, config=config, generations=(gen0,))
    gen_state = GenerationState(number=1)
    generator = resolve_strategy(config)
    envelope, applied = _propose_and_apply(
        generator=generator, state=state, gen_state=gen_state, generation=1
    )

    clamp_actions = [
        action for action in envelope.actions if action.type == "ClampNumeric"
    ]
    assert len(clamp_actions) == 1
    assert clamp_actions[0].target == "RulesNumericAlg_rate"
    assert (clamp_actions[0].min, clamp_actions[0].max) == (0.5, 2.0)

    summary = json.loads(_rules_summary_path(tmp_path, 1).read_text())
    assert summary["actions"]["composition_merged_count"] == 1
    _assert_rules_ledger_reconciles(summary["actions"])

    # Validator safety net: had the two clamps reached validation unmerged,
    # the clamp_intersections registry accepts both because the intersection
    # is non-empty, and application composes the identical [0.5, 2.0] clamp.
    unmerged_payload = {
        "schema_version": "hyperpriors.action_envelope.tier1",
        "run_id": "rules-run",
        "generation": 1,
        "actions": [
            {
                "type": "ClampNumeric",
                "chunk_id": clamp_actions[0].chunk_id,
                "target": "RulesNumericAlg_rate",
                "min": 0.5,
                "max": 10.0,
                "confidence": 1.0,
                "rationale": "unmerged clamp one",
            },
            {
                "type": "ClampNumeric",
                "chunk_id": clamp_actions[0].chunk_id,
                "target": "RulesNumericAlg_rate",
                "min": 0.1,
                "max": 2.0,
                "confidence": 1.0,
                "rationale": "unmerged clamp two",
            },
        ],
        "constraints": [],
        "notes": None,
    }
    unmerged_envelope = load_action_envelope_payload(unmerged_payload)
    surface_payload = json.loads(
        (
            tmp_path
            / "artifacts"
            / "hyperpriors"
            / "gen_0001"
            / "action_surface_index.json"
        ).read_text()
    )
    surface = load_action_surface_index_payload(surface_payload)
    result = validate_action_envelope_against_surface(
        envelope=unmerged_envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True),
        base_model=state.base_model,
    )
    assert len(result.accepted_actions) == 2
    assert len(result.rejected_actions) == 0

    applied_unmerged = apply_actions_to_effective_model(
        base_model=state.base_model,
        surface=surface,
        accepted_actions=result.accepted_actions,
    )
    clamp = applied_unmerged.effective_model.get_numeric_clamp("RulesNumericAlg_rate")
    assert clamp is not None
    assert (clamp[0], clamp[1]) == (0.5, 2.0)
