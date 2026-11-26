from __future__ import annotations

import json
import os

import pytest

from hypergoal.config.resolver import resolve_config
from hypergoal.optimization.hyperpriors.llm.config import (
    HyperpriorsLLMRuntimeConfig,
    resolve_hyperpriors_llm_runtime_config,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsConfigError,
)
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.llm.providers.openai_compatible import (
    OpenAICompatibleAdapter,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.llm.types import CapabilityProfile
from hypergoal.optimization.hyperpriors.prompts import build_prompted_llm_request
from hypergoal.optimization.hyperpriors.prompts.hierarchical.contracts import (
    render_hierarchical_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.prompts.single_chunk.contracts import (
    render_single_chunk_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.compiler import (
    compile_tier1_action_candidates_from_resolved_claims,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends import (
    LLMProposer,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    load_action_surface_index_payload,
)


def _resolve_llm_or_skip() -> (
    tuple[HyperpriorsLLMRuntimeConfig, StructuredOutputExecutor]
):
    resolved = resolve_config()

    endpoint_url = resolved.entries["llm.endpoint_url"].value
    model = resolved.entries["llm.model"].value
    provider_profile = resolved.entries["llm.provider_profile"].value
    if (
        not isinstance(endpoint_url, str)
        or not isinstance(model, str)
        or not isinstance(provider_profile, str)
    ):
        pytest.skip(
            "Missing config: llm.endpoint_url and/or llm.model and/or llm.provider_profile. "
            "Fix: set them via `.hypergoal/config.json` or `hypergoal config set ...`."
        )

    runtime = resolve_hyperpriors_llm_runtime_config(resolved=resolved)
    requires_api_key = os.environ.get("HYPERGOAL_LLM_REQUIRES_API_KEY", "0") == "1"
    if requires_api_key and runtime.api_key is None:
        pytest.skip(
            "Endpoint requires API key but none is configured. "
            "Fix: set `llm.api_key_envs` or `llm.api_key_keyring`."
        )

    gateway = OpenAICompatibleAdapter(
        runtime_config=runtime,
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
            requires_api_key=requires_api_key,
            backend_name="openai_compatible",
        ),
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=runtime.require_structured_outputs,
        require_json_schema=runtime.require_json_schema,
        max_prompt_chars=None,
        max_repair_attempts=1,
    )
    return runtime, executor


def _resolve_fireworks_llm_or_skip() -> (
    tuple[HyperpriorsLLMRuntimeConfig, StructuredOutputExecutor]
):
    resolved = resolve_config()
    provider_profile = resolved.entries["llm.provider_profile"].value
    if provider_profile != "fireworks":
        pytest.skip(
            "Fireworks smoke tests require llm.provider_profile=fireworks in the active config."
        )

    try:
        runtime = resolve_hyperpriors_llm_runtime_config(resolved=resolved)
    except HyperpriorsConfigError as exc:
        pytest.skip(f"Fireworks smoke tests require configured credentials: {exc}")
    if runtime.api_key is None:
        pytest.skip("Fireworks smoke tests require configured API credentials.")

    gateway = OpenAICompatibleAdapter(
        runtime_config=runtime,
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
            requires_api_key=True,
            backend_name="openai_compatible",
        ),
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=runtime.require_structured_outputs,
        require_json_schema=runtime.require_json_schema,
        max_prompt_chars=None,
        max_repair_attempts=1,
    )
    return runtime, executor


@pytest.mark.skipif(
    os.environ.get("HYPERGOAL_LLM_SMOKE", "0") != "1",
    reason="Set HYPERGOAL_LLM_SMOKE=1 to enable real-LLM smoke tests.",
)
def test_llm_can_generate_single_chunk_analysis_and_compile_candidates_smoke() -> None:
    pytest.importorskip("openai")
    pytest.importorskip("jsonschema")
    runtime, executor = _resolve_llm_or_skip()

    surface_payload = _tier1_surface_index(run_id="smoke", generation=0)
    surface = load_action_surface_index_payload(surface_payload)
    response_schema = load_schema("single_chunk_analysis.schema.json")

    prompt_vars = _single_chunk_analysis_prompt_vars(
        surface_payload=surface_payload,
        dataset_description="HyperGOAL LLM smoke test (analysis).",
    )
    request = build_prompted_llm_request(
        strategy="single_chunk",
        version="analysis",
        variables=prompt_vars,
        run_id="smoke",
        generation=0,
        model=runtime.model,
        max_output_tokens=900,
        temperature=0.0,
        seed=0,
        timeout_s=30.0,
    )
    result = executor.generate(request=request, response_schema=response_schema)

    analysis_payload = result.response.content_json
    proposer = LLMProposer(runtime_config=runtime, executor=executor)
    proposer.annotate_analysis_payload_with_resolved_claims(
        surface_index=surface,
        surface_index_payload=surface_payload,
        analysis_payload=analysis_payload,
        evidence=(),
        evidence_window_gens=0,
    )
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="smoke",
        generation=0,
        surface_payload=surface_payload,
        resolved_exploit_claims=(
            analysis_payload.get("resolved_exploit_claims", [])
            if isinstance(analysis_payload.get("resolved_exploit_claims"), list)
            else []
        ),
        resolved_explore_claims=(
            analysis_payload.get("resolved_explore_claims", [])
            if isinstance(analysis_payload.get("resolved_explore_claims"), list)
            else []
        ),
    )
    validate_payload_against_schema(
        payload=compiled,
        schema=load_schema("action_candidates.tier1.schema.json"),
    )


def test_fireworks_can_generate_hierarchical_algorithm_assessment_smoke() -> None:
    pytest.importorskip("openai")
    pytest.importorskip("jsonschema")
    runtime, executor = _resolve_fireworks_llm_or_skip()

    response_schema = load_schema("hierarchical_algorithm_assessment.schema.json")
    request = build_prompted_llm_request(
        strategy="hierarchical",
        version="algorithm_assessment",
        variables=_hierarchical_algorithm_assessment_prompt_vars(),
        run_id="fireworks-stage2",
        generation=0,
        model=runtime.model,
        max_output_tokens=900,
        temperature=0.0,
        seed=0,
        timeout_s=30.0,
    )
    result = executor.generate(request=request, response_schema=response_schema)

    payload = result.response.content_json
    assessments = payload.get("algorithm_assessments", [])
    assert isinstance(assessments, list)
    for assessment in assessments:
        assert isinstance(assessment, dict)
        if assessment.get("verdict") == "neutral":
            assert assessment.get("strength") is None
        else:
            assert assessment.get("strength") in {"weak", "moderate", "strong"}


def test_fireworks_can_generate_hierarchical_parameter_refinement_smoke() -> None:
    pytest.importorskip("openai")
    pytest.importorskip("jsonschema")
    runtime, executor = _resolve_fireworks_llm_or_skip()

    response_schema = load_schema("hierarchical_parameter_refinement.schema.json")
    request = build_prompted_llm_request(
        strategy="hierarchical",
        version="parameter_refinement",
        variables=_hierarchical_parameter_refinement_prompt_vars(),
        run_id="fireworks-stage3",
        generation=0,
        model=runtime.model,
        max_output_tokens=1500,
        temperature=0.0,
        seed=0,
        timeout_s=30.0,
    )
    result = executor.generate(request=request, response_schema=response_schema)

    payload = result.response.content_json
    assert list(payload.keys())[0] == "reasoning"
    for family in (
        "categorical_actions",
        "numeric_prior_actions",
        "numeric_clamps",
        "boolean_prior_actions",
    ):
        assert isinstance(payload.get(family), list)


def _tier1_surface_index(*, run_id: str, generation: int) -> dict[str, object]:
    return {
        "schema_version": "hyperpriors.action_surface_index",
        "run_id": run_id,
        "generation": generation,
        "created_at_utc": "2026-02-23T00:00:00Z",
        "strategy": "single_chunk",
        "chunks": [
            {
                "chunk_id": "tier1.global",
                "label": "tier1",
                "token_budget_hint": 0,
                "complexity_weight": 1.0,
            }
        ],
        "targets": [
            {
                "chunk_id": "tier1.global",
                "target": "ChoiceA",
                "target_family": "parameter",
                "kind": "categorical",
                "n_options": 2,
                "option_catalog": [
                    {"option_idx": 0, "label": "AlgA"},
                    {"option_idx": 1, "label": "AlgB"},
                ],
                "ordering": {
                    "catalog_ordering": "test",
                    "notes": "smoke",
                },
                "bounds": {},
            }
        ],
        "budgets": {
            "max_actions": 4,
            "strength_levels": ["weak", "moderate", "strong"],
            "max_constraints": 2,
            "max_resample_retries": 3,
        },
    }


def _single_chunk_analysis_prompt_vars(
    *,
    surface_payload: dict[str, object],
    dataset_description: str,
) -> dict[str, object]:
    budgets_value = surface_payload.get("budgets")
    budgets = budgets_value if isinstance(budgets_value, dict) else {}
    max_actions = budgets.get("max_actions", 4)
    strength_levels = budgets.get("strength_levels", ["weak", "moderate", "strong"])
    return {
        "response_schema_name": "hyperpriors.single_chunk_analysis",
        "analysis_claims_per_block": "4",
        "generation_number": "0",
        "problem_family": "classification",
        "input_type_names": "Text",
        "output_type_name": "Label",
        "task_type": "unknown",
        "task_modality": "unknown",
        "label_space": "unknown",
        "objective_names": "accuracy",
        "objective_directions": "maximize",
        "dataset_num_rows": "unknown",
        "dataset_description": dataset_description,
        "coarse_search_state_text": "- total evaluations: 0",
        "prior_memories_text": "No prior continuity records.",
        "algorithm_local_cards_text": (
            "=== Algorithm: ChoiceA ===\n"
            "Algorithm target handle: ChoiceA\n"
            "Sampling state:\n"
            "- node weight: 1.000\n"
            "- current sampling probability: 1.000\n"
            "Aggregate outcomes:\n"
            "- evaluations: 0\n"
            "- successes: 0\n"
            "- failures: 0"
        ),
        "budgets_format": "json_v1",
        "budgets_encoded": "JSON-v1|kind=budgets\n"
        + json.dumps(
            {"max_actions": max_actions, "strength_levels": strength_levels},
            sort_keys=True,
        ),
        "evidence_format": "json_v1",
        "evidence_encoded": 'JSON-v1|kind=evidence\n{"items":[]}',
        "evidence_pattern_summary": (
            "No repeated bindable evidence patterns were found in this generation."
        ),
        "compute_environment_text": (
            "- System RAM: 32 GB (per-pipeline limit: 8 GB)\n"
            "- GPUs: none\n"
            "- Evaluation timeout: 300s\n"
            "- CPU cores: 8"
        ),
        **render_single_chunk_prompt_contract_sections(stage="analysis"),
    }


def _hierarchical_prompt_base_vars() -> dict[str, object]:
    return {
        "problem_family": "classification",
        "input_type_names": "Seq[Document]",
        "output_type_name": "VectorCategorical",
        "objective_names": "accuracy",
        "objective_directions": "maximize",
        "dataset_num_rows": "25000",
        "dataset_description": "IMDb sentiment classification dataset.",
        "compute_environment_text": (
            "- System RAM: 32 GB (per-pipeline limit: 8 GB)\n"
            "- GPUs: none\n"
            "- Evaluation timeout: 300s\n"
            "- CPU cores: 8"
        ),
        "search_budget_text": (
            "- Generations: 0 of 100 completed\n- Wall-clock: 0.0 min elapsed"
        ),
    }


def _hierarchical_algorithm_assessment_prompt_vars() -> dict[str, object]:
    return {
        **_hierarchical_prompt_base_vars(),
        "generation_number": "0",
        "cluster_id": "cluster_classifier",
        "algorithm_quota_text": "- allow at most 2 algorithm-level actions downstream",
        "prior_memories_text": "No prior continuity records.",
        "cluster_assessment_summary_text": "Focus the classifier cluster.",
        "algorithm_cards_text": (
            "=== Algorithm: LogisticRegression ===\n"
            "Sampling now: in 1 of 2 evaluations in gen 0 (share 0.50)\n"
            "Visible Stage-3 parameters:\n"
            "- categorical: penalty\n"
            "- numeric: C\n"
            "- boolean: fit_intercept\n"
            "Recent trajectory:\n"
            "- gen 0: evals=1, success=1.00, mean=0.880, best=0.880\n"
            "Raw deltas:\n"
            "- mean fitness: —\n"
            "- best fitness: —\n"
            "- success rate: —\n"
            "Aggregate counts:\n"
            "- evaluations: 1\n"
            "- successes: 1\n"
            "- failures: 0\n"
            "Failure pattern:\n"
            "- none observed\n"
            "Representative outcomes:\n"
            "- gen 0: success, fitness=0.880, pipeline=LogisticRegression(C=1.0, penalty='l2')\n\n"
            "=== Algorithm: LinearSVC ===\n"
            "Sampling now: in 1 of 2 evaluations in gen 0 (share 0.50)\n"
            "Visible Stage-3 parameters:\n"
            "- numeric: C\n"
            "Recent trajectory:\n"
            "- gen 0: evals=1, success=0.00, mean=—, best=—\n"
            "Raw deltas:\n"
            "- mean fitness: —\n"
            "- best fitness: —\n"
            "- success rate: —\n"
            "Aggregate counts:\n"
            "- evaluations: 1\n"
            "- successes: 0\n"
            "- failures: 1\n"
            "Failure pattern:\n"
            "- TIMEOUT: 1\n"
            "Representative outcomes:\n"
            "- gen 0: failure (TIMEOUT), pipeline=LinearSVC(C=10.0)"
        ),
        **render_hierarchical_prompt_contract_sections(stage="algorithm_assessment"),
    }


def _hierarchical_parameter_refinement_prompt_vars() -> dict[str, object]:
    return {
        **_hierarchical_prompt_base_vars(),
        "generation_number": "0",
        "parameter_quota_text": "- allow at most 4 parameter-level actions downstream",
        "prior_memories_text": "No prior continuity records.",
        "cluster_rationale_text": "Focus the classifier cluster.",
        "algorithm_assessment_summary_text": "Promote LogisticRegression and avoid LinearSVC.",
        "parameter_cards_text": (
            "=== Eligible algorithm: LogisticRegression ===\n"
            "Stage-2 verdict: explore\n"
            "Recent trajectory:\n"
            "  - gen 0: evals=1, success=1.00, mean=0.880, best=0.880\n"
            "Raw deltas:\n"
            "  - mean fitness: —\n"
            "  - best fitness: —\n"
            "  - success rate: —\n"
            "Observed parameter patterns:\n"
            "Categorical targets:\n"
            "- LogisticRegression_penalty\n"
            "  observed labels: l2 (1)\n"
            "Numeric targets:\n"
            "- LogisticRegression_C\n"
            "  observed: count=1, mean=1.00, range=[1.00, 1.00]\n"
            "Boolean targets:\n"
            "- LogisticRegression_fit_intercept\n"
            "  observed: true (1)\n"
            "Representative outcomes:\n"
            "  - gen 0: success, fitness=0.880, pipeline=LogisticRegression(C=1.0, penalty='l2')\n"
            "Prior realized effects for this algorithm:\n"
            "  No prior generation effects available."
        ),
        **render_hierarchical_prompt_contract_sections(stage="parameter_refinement"),
    }
