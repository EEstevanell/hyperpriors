from __future__ import annotations

from hypergoal.optimization.hyperpriors.prompts.single_chunk.contracts import (
    render_single_chunk_prompt_contract_sections,
)


def build_single_chunk_analysis_variables() -> dict[str, object]:
    return {
        "response_schema_name": "hyperpriors.single_chunk_analysis",
        "analysis_claims_per_block": "4",
        "generation_number": "6",
        "evidence_pattern_summary": (
            "Positive patterns: Tunable (2 positive)\n"
            "Performance-negative patterns: none\n"
            "Feasibility-negative patterns: none\n"
            "Runtime-negative patterns: none\n"
            "Mixed patterns: none"
        ),
        "problem_family": "classification",
        "input_type_names": "Text",
        "output_type_name": "Label",
        "objective_names": "accuracy",
        "objective_directions": "maximize",
        "dataset_num_rows": "25000",
        "dataset_description": "IMDb sentiment classification dataset.",
        "coarse_search_state_text": (
            "- total evaluations: 12\n"
            "- total successes: 9\n"
            "- total failures: 3\n"
            "- best_fitness: 0.820\n"
            "- mean_fitness: 0.740\n"
            "- generations_elapsed: 6\n"
            "- active_algorithm_count: 1"
        ),
        "prior_memories_text": (
            "Showing decision gens 4–5 of 6:\n"
            "- [decision gen 4 | observed gen 3 best_f1=0.801] Favored Tunable strongly.\n"
            "- [decision gen 5 | observed gen 4 best_f1=0.820] Reopened minor exploration on OtherChoice."
        ),
        "algorithm_local_cards_text": (
            "=== Algorithm: Tunable ===\n"
            "Algorithm target handle: Tunable\n"
            "Sampling state:\n"
            "- node weight: 1.000\n"
            "- current sampling probability: 1.000\n"
            "Aggregate outcomes:\n"
            "- evaluations: 12\n"
            "- successes: 9\n"
            "- failures: 3\n"
            "Dominant failure modes:\n"
            "- none\n"
            "Recent trajectory:\n"
            "- improving: 3 recent positives, 0 recent negatives\n"
            "Prior realized effects:\n"
            "- Gen 5: increased Tunable sampling slightly and yielded a better best score"
        ),
        "budgets_format": "json_v1",
        "budgets_encoded": (
            'JSON-v1|kind=budgets\n{"max_actions":8,'
            '"strength_levels":["weak","moderate","strong"]}'
        ),
        "evidence_format": "json_v1",
        "evidence_encoded": (
            'JSON-v1|kind=evidence\n{"items":[{"binds":["ALG|Tunable"],'
            '"fitness0":0.82,'
            '"generation":6,"pipeline_repr":"Tunable(mode=good)",'
            '"polarity":"positive","source":"hyperpriors_effective",'
            '"status":"SUCCESS"}],"n_items":1,'
            '"schema_version":"hyperpriors.evidence_packet.v1"}'
        ),
        "compute_environment_text": (
            "- System RAM: 32 GB (per-pipeline limit: 8 GB)\n"
            "- GPUs: none\n"
            "- Evaluation timeout: 300s\n"
            "- CPU cores: 8"
        ),
        **render_single_chunk_prompt_contract_sections(stage="analysis"),
    }
