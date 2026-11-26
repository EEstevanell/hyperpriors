from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path

from hypergoal.optimization.hyperpriors.llm.schema_validation import load_schema
from hypergoal.optimization.hyperpriors.prompts.hierarchical.contracts import (
    render_hierarchical_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.prompts.shared import (
    load_runtime_action_ontology,
)
from hypergoal.optimization.hyperpriors.prompts.single_chunk.contracts import (
    render_single_chunk_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.prompts import (
    load_prompt_bundle,
    render_prompt_bundle,
)

_PROMPT_BUNDLES: tuple[tuple[str, str], ...] = (
    ("single_chunk", "analysis"),
    ("hierarchical", "cluster_assessment"),
    ("hierarchical", "algorithm_assessment"),
    ("hierarchical", "parameter_refinement"),
    ("hierarchical", "generation_memory"),
)


def test_prompt_manifests_define_valid_response_contracts() -> None:
    for strategy, version in _PROMPT_BUNDLES:
        bundle = load_prompt_bundle(strategy=strategy, version=version)
        contract = bundle.manifest.response_contract
        assert contract.schema_filename
        assert contract.schema_id
        assert contract.json_only is True
        assert len(contract.allowed_top_level_keys) > 0
        assert (
            tuple(contract.field_descriptions.keys()) == contract.allowed_top_level_keys
        )
        assert (
            tuple(contract.expected_json_output.keys())
            == contract.allowed_top_level_keys
        )
        assert len(contract.task_instructions) > 0


def test_hierarchical_prompt_manifests_keep_reasoning_as_first_top_level_key() -> None:
    for version in (
        "cluster_assessment",
        "algorithm_assessment",
        "parameter_refinement",
        "generation_memory",
    ):
        bundle = load_prompt_bundle(strategy="hierarchical", version=version)
        contract = bundle.manifest.response_contract
        assert contract.allowed_top_level_keys[0] == "reasoning"
        assert next(iter(contract.field_descriptions.keys())) == "reasoning"
        assert next(iter(contract.expected_json_output.keys())) == "reasoning"
        assert len(contract.task_instructions) > 0


def test_prompt_output_schemas_include_required_descriptions() -> None:
    for strategy, version in _PROMPT_BUNDLES:
        bundle = load_prompt_bundle(strategy=strategy, version=version)
        contract = bundle.manifest.response_contract
        schema = load_schema(contract.schema_filename)

        root_description = schema.get("description")
        assert isinstance(root_description, str) and root_description.strip()

        properties = schema.get("properties")
        assert isinstance(properties, dict)
        for key in contract.allowed_top_level_keys:
            node = properties.get(key)
            assert isinstance(node, dict), f"missing schema property: {key}"
            desc = node.get("description")
            assert (
                isinstance(desc, str) and desc.strip()
            ), f"missing description for top-level property: {key}"

        for path, node in _iter_property_nodes(schema=schema):
            if not path.startswith("$defs."):
                continue
            description = node.get("description")
            assert (
                isinstance(description, str) and description.strip()
            ), f"missing description for nested property: {path}"


def test_rendered_prompts_include_contract_task_and_expected_output() -> None:
    analysis_prompt = render_prompt_bundle(
        strategy="single_chunk",
        version="analysis",
        variables={
            "response_schema_name": "hyperpriors.single_chunk_analysis",
            "analysis_claims_per_block": "4",
            "generation_number": "0",
            "problem_family": "classification",
            "input_type_names": "Text",
            "output_type_name": "Label",
            "objective_names": "accuracy",
            "objective_directions": "maximize",
            "dataset_num_rows": "1000",
            "dataset_description": "Binary sentiment classification dataset.",
            "coarse_search_state_text": "- total evaluations: 0",
            "prior_memories_text": "No prior continuity records.",
            "algorithm_local_cards_text": (
                "=== Algorithm: CountVectorizer ===\n"
                "Algorithm target handle: CountVectorizer\n"
                "Aggregate outcomes:\n"
                "- evaluations: 0\n"
                "- successes: 0\n"
                "- failures: 0"
            ),
            "budgets_format": "json_v1",
            "budgets_encoded": "JSON-v1|kind=budgets\n{}",
            "evidence_format": "json_v1",
            "evidence_encoded": 'JSON-v1|kind=evidence\n{"items":[]}',
            "evidence_pattern_summary": "No repeated bindable evidence patterns were found in this generation.",
            "compute_environment_text": (
                "- System RAM: 32 GB (per-pipeline limit: 8 GB)\n"
                "- GPUs: none\n"
                "- Evaluation timeout: 300s\n"
                "- CPU cores: 8"
            ),
            **render_single_chunk_prompt_contract_sections(stage="analysis"),
        },
    )
    assert "Task:" in analysis_prompt.system_prompt
    assert "Surface Legend:" in analysis_prompt.system_prompt
    assert "Evidence interpretation:" in analysis_prompt.system_prompt
    assert "You are an AutoML hyperparameter hypothesis analyst." in (
        analysis_prompt.system_prompt
    )
    assert "HyperGOAL is an AutoML system" in analysis_prompt.system_prompt
    assert "Hyperpriors are one-generation probability biases" in (
        analysis_prompt.system_prompt
    )
    assert "provided compact algorithm cards" in analysis_prompt.system_prompt
    assert "Keep rationales concise and specific." in analysis_prompt.system_prompt
    assert (
        "Algorithm-choice claim: `target` is the exact algorithm handle shown in one algorithm card and `option_label` is null."
        in analysis_prompt.system_prompt
    )
    assert "Allowed top-level keys:" in analysis_prompt.system_prompt
    assert "`exploit_claims` and `explore_claims` must be arrays of objects." in (
        analysis_prompt.system_prompt
    )
    assert "<PrevAlgorithmName>" not in analysis_prompt.system_prompt
    assert "<PrevAlgorithmName>" not in analysis_prompt.user_prompt
    assert "CountVectorizer.stop_words -> english" not in analysis_prompt.system_prompt
    assert (
        "You are Hyperpriors Single-Chunk analysis runtime."
        not in analysis_prompt.system_prompt
    )
    assert "Task Context:" in analysis_prompt.user_prompt
    assert "Task:" in analysis_prompt.user_prompt
    assert "Generation: 0" in analysis_prompt.user_prompt
    assert (
        "Prior continuity records (historical context only; current evidence takes precedence):"
        in analysis_prompt.user_prompt
    )
    assert "Algorithm-local cards:" in analysis_prompt.user_prompt
    assert "Nested parameter cards:" not in analysis_prompt.user_prompt
    assert "Evidence Pattern Summary:" in analysis_prompt.user_prompt
    assert "Emit analysis claims only (no actions)." in analysis_prompt.user_prompt
    assert "Artifacts:" in analysis_prompt.user_prompt

    cluster_assessment_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="cluster_assessment",
        variables={
            "generation_number": "0",
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "accuracy",
            "objective_directions": "maximize",
            "dataset_num_rows": "1000",
            "dataset_description": "Binary sentiment classification dataset.",
            "budgets_text": "- focus at most 2 clusters",
            "prior_memories_text": "Past decision records:\n- None.",
            "cluster_cards_text": (
                "=== Cluster: seq_of_document_to_matrix_continuous_dense ===\n"
                "Flow: Seq[Document] -> MatrixContinuousDense\n"
                "Algorithms: 2 (CountVectorizer, TfidfVectorizer)\n"
                "Depth: from_root=1, to_end=2\n"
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
        },
    )
    assert "cluster assessment" in cluster_assessment_prompt.system_prompt.lower()
    assert "Stage contract:" in cluster_assessment_prompt.system_prompt
    assert "Output rules:" in cluster_assessment_prompt.system_prompt
    assert "Binding rules:" in cluster_assessment_prompt.system_prompt
    assert "Expected JSON shape:" in cluster_assessment_prompt.system_prompt
    assert "focused_clusters" in cluster_assessment_prompt.system_prompt
    assert "excluded_clusters" in cluster_assessment_prompt.system_prompt
    assert "copy it verbatim from the `=== Cluster: ... ===` header" in (
        cluster_assessment_prompt.system_prompt
    )
    assert "past hyperprior decisions" in cluster_assessment_prompt.user_prompt
    assert "Cluster cards" in cluster_assessment_prompt.user_prompt
    assert "=== Cluster:" in cluster_assessment_prompt.user_prompt
    assert (
        "seq_of_document_to_matrix_continuous_dense"
        in cluster_assessment_prompt.user_prompt
    )
    assert "cluster_inventory_json" not in cluster_assessment_prompt.system_prompt
    assert "validates against schema" not in cluster_assessment_prompt.system_prompt


def test_hierarchical_prompts_include_mechanism_teaching_and_new_contract_keys() -> (
    None
):
    cluster_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="cluster_assessment",
        variables={
            "generation_number": "2",
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "f1_macro",
            "objective_directions": "maximize",
            "dataset_num_rows": "5000",
            "dataset_description": "Text classification dataset.",
            "budgets_text": "- focus at most 2 clusters",
            "prior_memories_text": "No prior continuity records.",
            "cluster_cards_text": "=== Cluster: seq_of_document_to_matrix_continuous_dense ===",
            "coarse_search_state_text": (
                "- best fitness: 0.812 (found in gen 1)\n"
                "- consecutive generations without best-so-far improvement: 1\n"
                "- evaluations since last improvement: 12\n"
                "- algorithm coverage: 2 of 10 active algorithms evaluated (20.0%)"
            ),
            "compute_environment_text": "- GPUs: none",
            "search_budget_text": (
                "- Generations: 0 of 100 completed\n- Wall-clock: 0.0 min elapsed"
            ),
            **render_hierarchical_prompt_contract_sections(stage="cluster_assessment"),
        },
    )
    algorithm_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="algorithm_assessment",
        variables={
            "generation_number": "2",
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "f1_macro",
            "objective_directions": "maximize",
            "dataset_num_rows": "5000",
            "dataset_description": "Text classification dataset.",
            "compute_environment_text": "- GPUs: none",
            "search_budget_text": (
                "- Generations: 0 of 100 completed\n- Wall-clock: 0.0 min elapsed"
            ),
            "cluster_id": "seq_of_document_to_matrix_continuous_dense",
            "algorithm_quota_text": "You may assign at most 2 non-neutral verdicts in this cluster.",
            "prior_memories_text": "No prior continuity records.",
            "cluster_assessment_summary_text": "Focus text feature extractors.",
            "algorithm_cards_text": "=== Algorithm: CountVectorizer ===",
            **render_hierarchical_prompt_contract_sections(
                stage="algorithm_assessment"
            ),
        },
    )
    parameter_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="parameter_refinement",
        variables={
            "generation_number": "2",
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "f1_macro",
            "objective_directions": "maximize",
            "dataset_num_rows": "5000",
            "dataset_description": "Text classification dataset.",
            "compute_environment_text": "- GPUs: none",
            "search_budget_text": (
                "- Generations: 0 of 100 completed\n- Wall-clock: 0.0 min elapsed"
            ),
            "parameter_quota_text": "You may emit at most 2 parameter actions for this cluster.",
            "prior_memories_text": "No prior continuity records.",
            "cluster_rationale_text": "Focus classifier repair.",
            "algorithm_assessment_summary_text": "Explore LogisticRegression.",
            "parameter_cards_text": "=== Parameter target: LogisticRegression_C ===",
            **render_hierarchical_prompt_contract_sections(
                stage="parameter_refinement"
            ),
        },
    )
    memory_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="generation_memory",
        variables={
            "generation_number": "2",
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "f1_macro",
            "objective_directions": "maximize",
            "prior_memories_text": "No prior continuity records.",
            "cluster_assessment_summary_text": "Focused classifier cluster.",
            "algorithm_assessment_summary_text": "Explored two algorithms.",
            "parameter_refinement_summary_text": "No parameter interventions.",
            "cluster_trajectory_digest_text": "cluster digest",
            "algorithm_trajectory_digest_text": "algorithm digest",
            "algorithm_coverage_text": "Algorithm coverage in focused clusters:\n- Evaluated: 2 of 8",
            "prior_realized_effects_text": "Prior generation (gen 1) parameter-level effects (1):\n- LogisticRegression_C: moderate numeric prior, requested mean 1, dev 0.5 → sampling mean 2→1.5, dev 1→0.75",
            "algorithm_effect_history_text": "Algorithm odds requests in gens 0–1, most recently requested first (1 algorithm):\n- LogisticRegression: gen 1: 12 of 20 evals | requested odds ×3 (moderate)",
            "parameter_effect_history_text": "Parameter-level effects in gens 0–1, newest first (1):\n- gen 1 LogisticRegression_C: moderate numeric prior",
            "generation_outcome_deltas_text": "Generation-over-generation outcome deltas:\n- best-so-far delta vs previous completed generation: +0.010 (0.800→0.810)",
            **render_hierarchical_prompt_contract_sections(stage="generation_memory"),
        },
    )

    for prompt in (cluster_prompt, algorithm_prompt, parameter_prompt, memory_prompt):
        assert "How hyperpriors interact with the search:" in prompt.system_prompt
        assert "Probabilistic Grammatical Evolution (PGE)" in prompt.system_prompt
        assert "Failed evaluations are never selected" in prompt.system_prompt

    assert "exploratory_clusters" in cluster_prompt.system_prompt
    assert (
        "Each exploratory cluster then takes 2 algorithm actions and no parameter actions"
        in cluster_prompt.system_prompt
    )
    assert (
        "Exploratory list order is semantically binding" in cluster_prompt.system_prompt
    )
    assert "numeric_diversify_actions" in parameter_prompt.system_prompt
    assert "Algorithm coverage in focused clusters:" in memory_prompt.user_prompt


def test_single_chunk_system_prompts_include_pinned_contract_sections() -> None:
    analysis_prompt = render_prompt_bundle(
        strategy="single_chunk",
        version="analysis",
        variables={
            "response_schema_name": "hyperpriors.single_chunk_analysis",
            "analysis_claims_per_block": "4",
            "generation_number": "0",
            "problem_family": "classification",
            "input_type_names": "Text",
            "output_type_name": "Label",
            "objective_names": "accuracy",
            "objective_directions": "maximize",
            "dataset_num_rows": "1000",
            "dataset_description": "Binary sentiment classification dataset.",
            "coarse_search_state_text": "- total evaluations: 0",
            "prior_memories_text": "No prior continuity records.",
            "algorithm_local_cards_text": "No visible algorithms in the current action surface.",
            "budgets_format": "json_v1",
            "budgets_encoded": "JSON-v1|kind=budgets\n{}",
            "evidence_format": "json_v1",
            "evidence_encoded": 'JSON-v1|kind=evidence\n{"items":[]}',
            "evidence_pattern_summary": "No repeated bindable evidence patterns were found in this generation.",
            "compute_environment_text": (
                "- System RAM: 32 GB (per-pipeline limit: 8 GB)\n"
                "- GPUs: none\n"
                "- Evaluation timeout: 300s\n"
                "- CPU cores: 8"
            ),
            **render_single_chunk_prompt_contract_sections(stage="analysis"),
        },
    )
    for prompt in (analysis_prompt.system_prompt,):
        assert "Surface Legend:" in prompt
        assert "Evidence interpretation:" in prompt


def test_hierarchical_stage_prompts_explain_stage_semantics_without_schema_names() -> (
    None
):
    algorithm_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="algorithm_assessment",
        variables={
            **_hierarchical_base_variables(),
            "generation_number": "3",
            "cluster_id": "seq_of_document_to_matrix_continuous_dense",
            "algorithm_quota_text": (
                "You may assign at most 4 non-neutral verdicts in this cluster."
            ),
            "prior_memories_text": "Past decision records:\n- None.",
            "cluster_assessment_summary_text": "Focused this cluster because the evidence remains promising.",
            "algorithm_cards_text": (
                "=== Algorithm: LogisticRegression ===\n"
                "Sampling now: in 2 of 20 evaluations in gen 3 (share 0.10)\n"
                "Visible Stage-3 parameters:\n"
                "- categorical: penalty\n"
                "- numeric: C\n"
                "- boolean: use_idf\n"
                "Recent trajectory:\n"
                "- gen 3: evals=2, success=0.50, mean=0.810, best=0.860\n"
                "Raw deltas:\n"
                "- mean fitness: —\n"
                "- best fitness: —\n"
                "- success rate: —\n"
                "Aggregate counts:\n"
                "- evaluations: 2\n"
                "- successes: 1\n"
                "- failures: 1\n"
                "Failure pattern:\n"
                "- TIMEOUT: 1\n"
                "Representative outcomes:\n"
                "- gen 3: success, fitness=0.860, pipeline=LogisticRegression(C=1.0, penalty='l2')"
            ),
        },
    )
    assert "__ALGORITHM_GLOBAL__" not in algorithm_prompt.system_prompt
    assert "emit verdicts only" in algorithm_prompt.system_prompt.lower()
    assert "exploit" in algorithm_prompt.system_prompt
    assert "avoid" in algorithm_prompt.system_prompt
    assert "kept in the order avoid, exploit, rescue, explore" in algorithm_prompt.system_prompt
    assert "Stage contract:" in algorithm_prompt.system_prompt
    assert "Action semantics:" not in algorithm_prompt.system_prompt
    assert "validates against schema" not in algorithm_prompt.system_prompt
    assert "canonical parameter handles" in algorithm_prompt.system_prompt
    assert "Algorithm cards" in algorithm_prompt.user_prompt
    assert "=== Algorithm: LogisticRegression ===" in algorithm_prompt.user_prompt
    assert "Visible Stage-3 parameters:" in algorithm_prompt.user_prompt
    assert "- categorical: penalty" in algorithm_prompt.user_prompt
    assert "Algorithm evidence summaries" not in algorithm_prompt.user_prompt
    assert "machine-readable" not in algorithm_prompt.user_prompt

    parameter_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="parameter_refinement",
        variables={
            **_hierarchical_base_variables(),
            "generation_number": "3",
            "parameter_quota_text": (
                "You may emit at most 4 parameter actions for this cluster."
            ),
            "prior_memories_text": "Past decision records:\n- None.",
            "cluster_rationale_text": "Prioritized because failures appear repairable.",
            "algorithm_assessment_summary_text": "Focused Stage 2 summary.",
            "parameter_cards_text": (
                "=== Eligible algorithm: LogisticRegression ===\n"
                "Stage-2 verdict: explore\n"
                "Recent trajectory:\n"
                "  - gen 2: evals=1, success=0.00, mean=\u2014, best=\u2014\n"
                "  - gen 3: evals=1, success=1.00, mean=0.880, best=0.880\n"
                "Raw deltas:\n"
                "  - mean fitness: \u2014\n"
                "  - best fitness: \u2014\n"
                "  - success rate: +1.00\n"
                "Observed parameter patterns:\n"
                "Categorical targets:\n"
                "- LogisticRegression_penalty\n"
                "  observed labels: l2 (1)\n"
                "  - l1: 0.33\n"
                "  - l2: 0.33\n"
                "  - elasticnet: 0.33\n"
                "  recent values: none\n"
                "Numeric targets:\n"
                "- LogisticRegression_C\n"
                "  observed: count=1, mean=1.50, range=[1.50, 1.50]\n"
                "  current prior: none\n"
                "  recent values: none\n"
                "  legal mean range: [0.1, 10]\n"
                "  legal dev range: [0.01, 5]\n"
                "  legal clamp range: [0.1, 10]\n"
                "Representative outcomes:\n"
                "  - gen 3: success, fitness=0.880, pipeline=TfidfVectorizer(norm='l2') -> LogisticRegression(C=1.5, penalty='l2')\n"
                "Prior realized effects for this algorithm:\n"
                "  No prior generation effects available."
            ),
            "compute_environment_text": (
                "- System RAM: 32 GB (per-pipeline limit: 8 GB)\n"
                "- GPUs: none\n"
                "- Evaluation timeout: 300s\n"
                "- CPU cores: 8"
            ),
            "search_budget_text": (
                "- Generations: 0 of 100 completed\n- Wall-clock: 0.0 min elapsed"
            ),
        },
    )
    assert "SetNumericPrior" in parameter_prompt.system_prompt
    assert "ClampNumeric" in parameter_prompt.system_prompt
    assert "SetBooleanPrior" in parameter_prompt.system_prompt
    assert '"target": "ExampleAlgorithm_example_choice"' in parameter_prompt.system_prompt
    assert "LogisticRegression" not in parameter_prompt.system_prompt
    assert (
        "All numeric and boolean values must respect the target-local legal bounds"
        in parameter_prompt.system_prompt
    )
    assert "validates against schema" not in parameter_prompt.system_prompt
    assert "Generation: 3" in parameter_prompt.user_prompt
    assert "Algorithm assessment summary" in parameter_prompt.user_prompt
    assert "Parameter evidence:" not in parameter_prompt.user_prompt
    assert "Eligible algorithm parameter cards" in parameter_prompt.user_prompt
    assert "algorithm_stage_summary_json" not in parameter_prompt.user_prompt
    assert "Evidence items" not in parameter_prompt.user_prompt
    assert "Stage-2 verdict: explore" in parameter_prompt.user_prompt
    assert "Recent trajectory:" in parameter_prompt.user_prompt
    assert "Representative outcomes:" in parameter_prompt.user_prompt
    assert "  - l1: 0.33" in parameter_prompt.user_prompt

    memory_prompt = render_prompt_bundle(
        strategy="hierarchical",
        version="generation_memory",
        variables={
            "generation_number": "3",
            "problem_family": "classification",
            "input_type_names": "Seq[Document]",
            "output_type_name": "VectorCategorical",
            "objective_names": "accuracy",
            "objective_directions": "maximize",
            "prior_memories_text": "Past decision records:\n- Earlier course.",
            "cluster_assessment_summary_text": "Stage 1 summary.",
            "algorithm_assessment_summary_text": "Stage 2 summary.",
            "parameter_refinement_summary_text": "Stage 3 summary.",
            "cluster_trajectory_digest_text": "cluster_a: g2: evals=2, success=0.50, mean=0.810, best=0.860 | deltas: mean=+0.010, best=+0.020, success=+0.10",
            "algorithm_trajectory_digest_text": "Cluster cluster_a:\n  LogisticRegression: g2: evals=2, success=0.50, mean=0.810, best=0.860 | deltas: mean=+0.010, best=+0.020, success=+0.10",
            "algorithm_coverage_text": "Algorithm coverage in focused clusters:\ncluster_a:\n  Evaluated: 1 of 3 (33%) — LogisticRegression\n  Untested (2): LinearSVC, TfidfVectorizer",
            "prior_realized_effects_text": "Prior generation (gen 2) parameter-level effects (1):\n- LogisticRegression_C: moderate numeric prior, requested mean 1, dev 0.5 → sampling mean 2→1.5, dev 1→0.75",
            "algorithm_effect_history_text": "Algorithm odds requests in gens 0–2, most recently requested first (1 algorithm):\n- LogisticRegression: gen 2: 12 of 20 evals | requested odds ×3 (moderate)",
            "parameter_effect_history_text": "Parameter-level effects in gens 0–2, newest first (1):\n- gen 2 LogisticRegression_C: moderate numeric prior",
            "generation_outcome_deltas_text": "Generation-over-generation outcome deltas:\n- best-so-far delta vs previous completed generation: +0.010 (0.800→0.810)",
            **render_hierarchical_prompt_contract_sections(stage="generation_memory"),
        },
    )
    assert "Probabilistic Grammatical Evolution" in memory_prompt.system_prompt
    assert "Focused-cluster trajectory digest:" in memory_prompt.user_prompt
    assert "Focused-algorithm trajectory digest:" in memory_prompt.user_prompt
    assert "Algorithm coverage:" in memory_prompt.user_prompt
    assert "Prior realized effects:" in memory_prompt.user_prompt
    assert "Recent algorithm-level effect history:" in memory_prompt.user_prompt
    assert "Generation outcome deltas:" in memory_prompt.user_prompt
    assert (
        "These are records of past decisions, not instructions for the current generation."
        not in memory_prompt.user_prompt
    )


def test_single_chunk_prompt_contract_renderer_matches_stage_allowlist() -> None:
    sections = render_single_chunk_prompt_contract_sections(stage="actions")
    contract_path = (
        Path(__file__).resolve().parents[3]
        / "optimization"
        / "hyperpriors"
        / "prompts"
        / "single_chunk"
        / "analysis"
        / "prompt_contract.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    allowed = contract["stage_allowlists"]["actions"]
    assert isinstance(allowed, list)
    for action_type in allowed:
        assert action_type in sections["action_semantics"]
        assert action_type in sections["allowed_actions_exhaustive"]


def test_runtime_action_ontology_defines_canonical_action_union() -> None:
    ontology = load_runtime_action_ontology()
    actions = ontology["actions"]
    assert isinstance(actions, dict)
    assert set(actions) == {
        "PreferCategorical",
        "AvoidCategorical",
        "SetNumericPrior",
        "ClampNumeric",
        "DiversifyNumericPrior",
        "SetBooleanPrior",
    }


def test_hierarchical_prompt_contract_renderers_match_stage_contracts() -> None:
    algorithm_sections = render_hierarchical_prompt_contract_sections(
        stage="algorithm_assessment"
    )
    assert "hierarchical_contract_action_semantics" not in algorithm_sections
    assert "verdict" in algorithm_sections["hierarchical_contract_output_rules"]

    cluster_sections = render_hierarchical_prompt_contract_sections(
        stage="cluster_assessment"
    )
    assert "hierarchical_contract_action_semantics" not in cluster_sections
    assert "focused_clusters" in cluster_sections["hierarchical_contract_output_rules"]


def _iter_property_nodes(
    *, schema: dict[str, object]
) -> Iterable[tuple[str, dict[str, object]]]:
    stack: list[tuple[str, object]] = [("$", schema)]
    while stack:
        prefix, node = stack.pop()
        if not isinstance(node, dict):
            continue
        properties = node.get("properties")
        if isinstance(properties, dict):
            for key, item in properties.items():
                path = (
                    f"{prefix}.properties.{key}"
                    if prefix != "$"
                    else f"properties.{key}"
                )
                if isinstance(item, dict):
                    yield path.replace("properties.", "", 1), item
                stack.append((path, item))
        defs = node.get("$defs")
        if isinstance(defs, dict):
            for key, item in defs.items():
                stack.append((f"$defs.{key}", item))


def _hierarchical_base_variables() -> dict[str, object]:
    return {
        "problem_family": "classification",
        "input_type_names": "Seq[Document]",
        "output_type_name": "VectorCategorical",
        "objective_names": "accuracy",
        "objective_directions": "maximize",
        "dataset_num_rows": "1000",
        "dataset_description": "Binary sentiment classification dataset.",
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
