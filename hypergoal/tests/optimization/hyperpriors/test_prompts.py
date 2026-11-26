from __future__ import annotations

from importlib import resources
import pytest

from hypergoal.optimization.hyperpriors.llm.types import LLMRequest
from hypergoal.optimization.hyperpriors.prompts import (
    HyperpriorsPromptBundleNotFoundError,
    HyperpriorsPromptMissingVariableError,
    HyperpriorsPromptTemplateError,
    HyperpriorsPromptUnknownVariableError,
    LoadedPromptBundle,
    PromptManifest,
    PromptResponseContract,
    build_prompted_llm_request,
    load_prompt_bundle,
    render_prompt_bundle,
)
from hypergoal.optimization.hyperpriors.prompts.renderer import (
    render_loaded_prompt_bundle,
)
from hypergoal.optimization.hyperpriors.prompts.hierarchical.contracts import (
    render_hierarchical_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.prompts.shared import (
    load_runtime_action_ontology,
)
from hypergoal.optimization.hyperpriors.prompts.single_chunk.contracts import (
    render_single_chunk_prompt_contract_sections,
)
from hypergoal.tests.optimization.hyperpriors.prompt_test_data import (
    build_single_chunk_analysis_variables,
)


def test_load_prompt_bundle_single_chunk_analysis() -> None:
    analysis_bundle = load_prompt_bundle(strategy="single_chunk", version="analysis")

    assert analysis_bundle.manifest.prompt_id == "hyperpriors.single_chunk"
    assert analysis_bundle.manifest.version == "analysis"
    assert "analysis_encoded" not in analysis_bundle.manifest.required_vars
    assert analysis_bundle.manifest.compatible_encoders(
        artifact_kind="action_surface"
    ) == ("hscn_v4", "toons")
    assert analysis_bundle.manifest.shared_system_fragments == (
        "single_chunk_pge_mechanics",
    )
    assert analysis_bundle.manifest.response_contract.schema_id == (
        "hyperpriors.single_chunk_analysis"
    )


def test_load_prompt_bundle_single_chunk_actions_is_removed() -> None:
    with pytest.raises(HyperpriorsPromptBundleNotFoundError):
        load_prompt_bundle(strategy="single_chunk", version="actions")


@pytest.mark.parametrize(
    "version",
    (
        "cluster_focus",
        "algorithm_actions",
        "categorical_actions",
        "numeric_boolean_refinement",
    ),
)
def test_load_prompt_bundle_hierarchical_retired_versions_are_removed(
    version: str,
) -> None:
    with pytest.raises(HyperpriorsPromptBundleNotFoundError):
        load_prompt_bundle(strategy="hierarchical", version=version)


@pytest.mark.parametrize(
    ("version", "schema_id"),
    (
        ("cluster_assessment", "hyperpriors.hierarchical_cluster_assessment"),
        ("algorithm_assessment", "hyperpriors.hierarchical_algorithm_assessment"),
        ("parameter_refinement", "hyperpriors.hierarchical_parameter_refinement"),
        ("generation_memory", "hyperpriors.hierarchical_generation_memory"),
    ),
)
def test_hierarchical_prompt_bundles_use_new_stage_names(
    version: str, schema_id: str
) -> None:
    bundle = load_prompt_bundle(strategy="hierarchical", version=version)

    assert bundle.manifest.prompt_id == "hyperpriors.hierarchical"
    assert bundle.manifest.strategy == "hierarchical"
    assert bundle.manifest.version == version
    assert bundle.manifest.shared_system_fragments == ("hierarchical_pge_mechanics",)
    assert bundle.manifest.response_contract.schema_id == schema_id
    assert "response_schema_name" not in bundle.manifest.required_vars
    if version != "generation_memory":
        assert "hierarchical_contract_output_rules" in bundle.manifest.required_vars


# Frozen, byte-identical objective sentence injected into Stage 1/2/3 system
# prompts. Declared as a module-level constant so the assertion cannot drift
# from the wording in the templates.
_HIERARCHICAL_OBJECTIVE_SENTENCE = (
    "Your goal is to advance the objective(s) declared in the Task section "
    "of the user prompt (per their stated optimization direction), within "
    "the finite search budget shown below. Each intervention you propose "
    "shapes how the remaining budget is spent."
)


@pytest.mark.parametrize(
    "version",
    ("cluster_assessment", "algorithm_assessment", "parameter_refinement"),
)
def test_hierarchical_stage_system_prompts_include_objective_sentence(
    version: str,
) -> None:
    """The frozen objective sentence must appear verbatim in each stage."""
    bundle = load_prompt_bundle(strategy="hierarchical", version=version)

    assert bundle.system_template.count(_HIERARCHICAL_OBJECTIVE_SENTENCE) == 1


@pytest.mark.parametrize(
    "version",
    ("cluster_assessment", "algorithm_assessment", "parameter_refinement"),
)
def test_hierarchical_stage_system_prompts_include_search_budget_block(
    version: str,
) -> None:
    """Search budget heading + variable placeholder live in each stage."""
    bundle = load_prompt_bundle(strategy="hierarchical", version=version)

    assert "Search budget (for budget-aware reasoning):" in bundle.system_template
    assert "{{search_budget_text}}" in bundle.system_template
    assert "search_budget_text" in bundle.manifest.required_vars


@pytest.mark.parametrize(
    ("version", "stage_identity", "next_section"),
    (
        (
            "cluster_assessment",
            "You are in Stage 1 of 4",
            "Compute environment (for resource-aware reasoning):",
        ),
        (
            "algorithm_assessment",
            "You are in Stage 2 of 4",
            "Compute environment (for resource-aware reasoning):",
        ),
        (
            "parameter_refinement",
            "Stage 3 of 4 (Parameter Refinement)",
            "Runtime ownership boundary:",
        ),
        (
            "generation_memory",
            "You are in Stage 4 of 4",
            "You run after hierarchical action compilation succeeds.",
        ),
    ),
)
def test_hierarchical_prompt_bundles_insert_shared_pge_mechanics_after_stage_identity(
    version: str,
    stage_identity: str,
    next_section: str,
) -> None:
    bundle = load_prompt_bundle(strategy="hierarchical", version=version)

    assert (
        bundle.system_template.count("How hyperpriors interact with the search:") == 1
    )
    assert "Failed evaluations are never selected" in bundle.system_template
    assert "base saturation" not in bundle.system_template
    stage_identity_index = bundle.system_template.index(stage_identity)
    mechanics_index = bundle.system_template.index(
        "How hyperpriors interact with the search:"
    )
    next_section_index = bundle.system_template.index(next_section)
    assert stage_identity_index < mechanics_index < next_section_index


@pytest.mark.parametrize(
    ("strategy", "version", "system_path"),
    (
        (
            "single_chunk",
            "analysis",
            "single_chunk/analysis/system.txt",
        ),
        (
            "hierarchical",
            "cluster_assessment",
            "hierarchical/cluster_assessment/system.txt",
        ),
        (
            "hierarchical",
            "algorithm_assessment",
            "hierarchical/algorithm_assessment/system.txt",
        ),
        (
            "hierarchical",
            "parameter_refinement",
            "hierarchical/parameter_refinement/system.txt",
        ),
        (
            "hierarchical",
            "generation_memory",
            "hierarchical/generation_memory/system.txt",
        ),
    ),
)
def test_shared_system_fragments_use_explicit_placeholder_in_system_templates(
    strategy: str,
    version: str,
    system_path: str,
) -> None:
    raw_system = (
        resources.files("hypergoal.optimization.hyperpriors.prompts")
        .joinpath(system_path)
        .read_text(encoding="utf-8")
    )
    bundle = load_prompt_bundle(strategy=strategy, version=version)

    assert "{{shared_system_fragments}}" in raw_system
    assert "{{shared_system_fragments}}" not in bundle.system_template


def test_hierarchical_generation_memory_schema_exists() -> None:
    bundle = load_prompt_bundle(strategy="hierarchical", version="generation_memory")

    assert bundle.manifest.response_contract.schema_filename == (
        "hierarchical_generation_memory.schema.json"
    )


def test_single_chunk_prompt_bundle_inserts_shared_pge_mechanics_after_stage_identity() -> (
    None
):
    bundle = load_prompt_bundle(strategy="single_chunk", version="analysis")

    assert (
        bundle.system_template.count("How hyperpriors interact with the search:") == 1
    )
    stage_identity_index = bundle.system_template.index(
        "You are in Stage 1 of 1 (Single-Chunk Analysis)."
    )
    mechanics_index = bundle.system_template.index(
        "How hyperpriors interact with the search:"
    )
    next_section_index = bundle.system_template.index(
        "Return exactly one JSON object that validates against schema"
    )
    assert stage_identity_index < mechanics_index < next_section_index


def test_load_prompt_bundle_rejects_unknown_strategy_or_version() -> None:
    with pytest.raises(HyperpriorsPromptBundleNotFoundError):
        load_prompt_bundle(strategy="not_real", version="v1")

    with pytest.raises(HyperpriorsPromptBundleNotFoundError):
        load_prompt_bundle(strategy="single_chunk", version="v999")


def test_render_prompt_bundle_is_deterministic_and_hashes_stable() -> None:
    variables = _single_chunk_analysis_variables()

    rendered_one = render_prompt_bundle(
        strategy="single_chunk",
        version="analysis",
        variables=variables,
    )
    rendered_two = render_prompt_bundle(
        strategy="single_chunk",
        version="analysis",
        variables=variables,
    )

    assert rendered_one.prompt_id == "hyperpriors.single_chunk"
    assert rendered_one.prompt_version == "analysis"
    assert rendered_one.system_prompt == rendered_two.system_prompt
    assert rendered_one.user_prompt == rendered_two.user_prompt
    assert rendered_one.system_prompt_sha256 == rendered_two.system_prompt_sha256
    assert rendered_one.user_prompt_sha256 == rendered_two.user_prompt_sha256
    assert "Generation: 6" in rendered_one.user_prompt
    assert "Task Context:" in rendered_one.user_prompt
    assert "- problem_family=classification" in rendered_one.user_prompt
    assert "Coarse search state:" in rendered_one.user_prompt
    assert (
        "Prior continuity records (historical context only; current evidence takes precedence):"
        in rendered_one.user_prompt
    )
    assert "Algorithm-local cards:" in rendered_one.user_prompt
    assert "Nested parameter cards:" not in rendered_one.user_prompt
    assert "Tunable_mode" not in rendered_one.user_prompt
    assert "Evidence Pattern Summary:" in rendered_one.user_prompt
    assert "Positive patterns:" in rendered_one.user_prompt
    assert "Action Surface Encoding:" not in rendered_one.user_prompt
    assert (
        "HSCN-v4|chunk=tier1.global|kind=categorical_only|"
        not in rendered_one.user_prompt
    )
    assert "Task:" in rendered_one.system_prompt
    assert "How hyperpriors interact with the search:" in rendered_one.system_prompt
    assert (
        "Single-chunk hyperpriors are one-generation nudges"
        in rendered_one.system_prompt
    )
    assert "performance-negative" in rendered_one.system_prompt
    assert "__ALGORITHM_GLOBAL__" not in rendered_one.system_prompt
    assert "<PrevAlgorithmName>" not in rendered_one.system_prompt
    assert "<PrevAlgorithmName>" not in rendered_one.user_prompt


def test_render_prompt_bundle_rejects_missing_required_runtime_vars() -> None:
    variables = _single_chunk_analysis_variables()
    variables.pop("analysis_claims_per_block")

    with pytest.raises(HyperpriorsPromptMissingVariableError) as exc:
        render_prompt_bundle(
            strategy="single_chunk",
            version="analysis",
            variables=variables,
        )

    assert "missing_required_vars" in exc.value.details


def test_render_prompt_bundle_rejects_undeclared_runtime_vars() -> None:
    variables = _single_chunk_analysis_variables()
    variables["unexpected_flag"] = True

    with pytest.raises(HyperpriorsPromptUnknownVariableError) as exc:
        render_prompt_bundle(
            strategy="single_chunk",
            version="analysis",
            variables=variables,
        )

    assert "unknown_runtime_vars" in exc.value.details


def test_render_prompt_bundle_allows_unconsumed_optional_vars() -> None:
    variables = _single_chunk_analysis_variables()
    variables["operator_notes"] = "keep deterministic"

    rendered = render_prompt_bundle(
        strategy="single_chunk",
        version="analysis",
        variables=variables,
    )

    assert "operator_notes" not in rendered.user_prompt


def test_render_loaded_prompt_bundle_rejects_malformed_placeholder_tokens() -> None:
    bundle = LoadedPromptBundle(
        manifest=PromptManifest(
            prompt_id="hyperpriors.single_chunk",
            strategy="single_chunk",
            version="analysis",
            required_vars=("run_id",),
            optional_vars=(),
            artifact_encoder_compatibility={},
            response_contract=_test_response_contract(),
        ),
        system_template="Run ID: {{run_id",
        user_template="ok",
    )

    with pytest.raises(HyperpriorsPromptTemplateError, match="unmatched"):
        render_loaded_prompt_bundle(
            bundle=bundle,
            variables={"run_id": "run-1"},
        )


def test_render_loaded_prompt_bundle_rejects_undeclared_placeholders() -> None:
    bundle = LoadedPromptBundle(
        manifest=PromptManifest(
            prompt_id="hyperpriors.single_chunk",
            strategy="single_chunk",
            version="analysis",
            required_vars=("run_id",),
            optional_vars=(),
            artifact_encoder_compatibility={},
            response_contract=_test_response_contract(),
        ),
        system_template="Run ID: {{run_id}}",
        user_template="Unknown: {{unknown_key}}",
    )

    with pytest.raises(HyperpriorsPromptTemplateError) as exc:
        render_loaded_prompt_bundle(
            bundle=bundle,
            variables={"run_id": "run-1"},
        )

    assert "undeclared_placeholders" in exc.value.details


def test_render_loaded_prompt_bundle_rejects_required_vars_not_referenced() -> None:
    bundle = LoadedPromptBundle(
        manifest=PromptManifest(
            prompt_id="hyperpriors.single_chunk",
            strategy="single_chunk",
            version="analysis",
            required_vars=("run_id",),
            optional_vars=(),
            artifact_encoder_compatibility={},
            response_contract=_test_response_contract(),
        ),
        system_template="No placeholders here.",
        user_template="Still no placeholders.",
    )

    with pytest.raises(HyperpriorsPromptTemplateError) as exc:
        render_loaded_prompt_bundle(
            bundle=bundle,
            variables={"run_id": "run-1"},
        )

    assert "missing_required_placeholders" in exc.value.details


def test_build_prompted_llm_request_sets_prompt_identity() -> None:
    request = build_prompted_llm_request(
        strategy="single_chunk",
        version="analysis",
        variables=_single_chunk_analysis_variables(),
        run_id="run-123",
        generation=4,
        model="local-model",
        max_output_tokens=256,
        temperature=0.0,
        seed=9,
        timeout_s=10.0,
        metadata={"route": "tier1"},
    )

    assert isinstance(request, LLMRequest)
    assert request.prompt_id == "hyperpriors.single_chunk"
    assert request.prompt_version == "analysis"
    assert request.metadata == {"route": "tier1"}
    assert request.run_id == "run-123"


def test_build_prompted_llm_request_sets_prompt_identity_for_single_chunk_analysis() -> (
    None
):
    analysis_request = build_prompted_llm_request(
        strategy="single_chunk",
        version="analysis",
        variables=_single_chunk_analysis_variables(),
        run_id="run-123",
        generation=4,
        model="local-model",
        max_output_tokens=256,
        temperature=0.0,
        seed=9,
        timeout_s=10.0,
    )

    assert analysis_request.prompt_version == "analysis"
    assert "Algorithm-local cards:" in analysis_request.user_prompt
    assert "Action Surface Encoding:" not in analysis_request.user_prompt


def test_build_prompted_llm_request_sets_prompt_identity_for_hierarchical_cluster_assessment() -> (
    None
):
    request = build_prompted_llm_request(
        strategy="hierarchical",
        version="cluster_assessment",
        variables=_hierarchical_cluster_assessment_variables(),
        run_id="run-456",
        generation=2,
        model="local-model",
        max_output_tokens=512,
        temperature=0.0,
        seed=13,
        timeout_s=10.0,
    )

    assert request.prompt_id == "hyperpriors.hierarchical"
    assert request.prompt_version == "cluster_assessment"
    assert "cluster_inventory_json" not in request.system_prompt
    assert "validates against schema" not in request.system_prompt
    assert "cluster assessment" in request.system_prompt.lower()
    assert "Stage contract:" in request.system_prompt
    assert '"focused_clusters"' in request.system_prompt
    assert "Cluster cards" in request.user_prompt
    assert "=== Cluster:" in request.user_prompt
    assert "seq_of_document_to_matrix_continuous_dense" in request.user_prompt


def _single_chunk_analysis_variables() -> dict[str, object]:
    return build_single_chunk_analysis_variables()


def _hierarchical_cluster_assessment_variables() -> dict[str, object]:
    return {
        "generation_number": "2",
        "problem_family": "classification",
        "input_type_names": "Seq[Document]",
        "output_type_name": "VectorCategorical",
        "objective_names": "accuracy",
        "objective_directions": "maximize",
        "dataset_num_rows": "25000",
        "dataset_description": "IMDb sentiment classification dataset.",
        "budgets_text": (
            "- focus at most 2 clusters\n"
            "- allow at most 8 algorithm-level actions downstream\n"
            "- allow at most 16 parameter-level actions downstream"
        ),
        "prior_memories_text": "Past decision records:\n- Focused text pipelines in generation 1.",
        "cluster_cards_text": (
            "=== Cluster: seq_of_document_to_matrix_continuous_dense ===\n"
            "Flow: Seq[Document] -> MatrixContinuousDense\n"
            "Algorithms: 2 (CountVectorizer, TfidfVectorizer)\n"
            "Depth: from_root=1, to_end=1\n"
            "Pipeline-conditioned evidence: 0 evaluations | 0 successes | 0 failures | attribution=pipeline_conditioned\n"
            "Aggregate fitness: best=\u2014 | mean=\u2014\n"
            "Recent trajectory:\n"
            "- none\n"
            "Raw deltas:\n"
            "- mean fitness: \u2014\n"
            "- best fitness: \u2014\n"
            "- success rate: \u2014"
        ),
        "coarse_search_state_text": "- total evaluations: 0",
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


def _test_response_contract() -> PromptResponseContract:
    return PromptResponseContract(
        schema_filename="single_chunk_analysis.schema.json",
        schema_id="hyperpriors.single_chunk_analysis",
        json_only=True,
        allowed_top_level_keys=("exploit_claims", "explore_claims"),
        field_descriptions={
            "exploit_claims": "exploit text",
            "explore_claims": "explore text",
        },
        forbidden_keys=(),
        line_grammar=(),
        task_instructions=("Do task",),
        expected_json_output={
            "exploit_claims": "x",
            "explore_claims": "y",
        },
    )


def test_single_chunk_prompt_contract_renderer_uses_runtime_ontology() -> None:
    sections = render_single_chunk_prompt_contract_sections(stage="actions")
    ontology = load_runtime_action_ontology()
    actions = ontology["actions"]
    assert isinstance(actions, dict)
    for action_type in ("PreferCategorical", "AvoidCategorical"):
        assert action_type in sections["action_semantics"]
        assert action_type in actions


def test_hierarchical_prompt_contract_renderer_uses_runtime_ontology() -> None:
    sections = render_hierarchical_prompt_contract_sections(
        stage="parameter_refinement"
    )
    ontology = load_runtime_action_ontology()
    actions = ontology["actions"]
    assert isinstance(actions, dict)
    for action_type in ("SetNumericPrior", "ClampNumeric", "SetBooleanPrior"):
        assert action_type in sections["hierarchical_contract_action_semantics"]
        assert action_type in actions
