"""Simple text-classification search with sklearn + nltk contribs.

Run:
  `python -m hypergoal.examples.movie_reviews_search_sklearn_nltk`

This example intentionally uses locked runtime bounds so it stays predictable and bounded.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from hypergoal.api import (
    AutoML,
    RunConfig,
    RunEvaluationConfig,
    RunHyperpriorsConfig,
    RunIOConfig,
    RunLLMConfig,
    RunLoggingConfig,
    RunSearchConfig,
    SearchSpace,
)
from hypergoal.observability import ModelProbabilitiesArtifactObserver
from hypergoal.types import Document, Seq, VectorCategorical

from .example_utils import extract_search_status, select_best_result
from .movie_reviews_data import (
    configure_example_runtime,  # noqa: E402
    load_movie_reviews,
    write_json,
)
from .run_cli import parse_example_run_id

# Locked bounds for a predictable, tutorial-shaped run.
SEED = 42
RUN_ID = "movie-reviews-search-sklearn-nltk"

MAX_EXAMPLES = 400
SEARCH_TIMEOUT_S = 3600.0
EVALUATION_TIMEOUT_S = 900.0
MAX_GENERATIONS: int | None = None
POPULATION_SIZE = 20
MODEL_PROBABILITIES_ARTIFACTS_DIRNAME = "model_probabilities_raw"
UNBOUNDED_MAX_GENERATIONS_SENTINEL = 2_147_483_647

EVALUATION_MODE = "cv"
N_FOLDS = 2
OBJECTIVES = ["f1_macro"]
OBSERVABLES = ["accuracy"]

CONSOLE_LOG_LEVEL = "INFO"
OBSERVABILITY = {
    "telemetry": {"mode": "basic"},
    "model_updates": {
        "capture_level": "full",
        "summary_level": "detailed",
        "export_to_telemetry": True,
    },
}


def run_example(
    *,
    example_name: str = "movie_reviews_search_sklearn_nltk",
    run_id: str = RUN_ID,
    max_examples: int = MAX_EXAMPLES,
    max_generations: int | None = MAX_GENERATIONS,
    population_size: int = POPULATION_SIZE,
    search_timeout_s: float = SEARCH_TIMEOUT_S,
    evaluation_timeout_s: float = EVALUATION_TIMEOUT_S,
    epsilon_greed: float | None = None,
    hyperpriors: RunHyperpriorsConfig | None = None,
    llm: RunLLMConfig | None = None,
) -> dict[str, object]:
    configure_example_runtime()
    documents, labels = load_movie_reviews(max_examples=max_examples, seed=SEED)

    # Classification contract:
    # - inputs: Seq[Document]
    # - outputs: VectorCategorical
    automl = AutoML(input_types=[Seq[Document]], output_type=VectorCategorical)
    # Registry-backed selection is open to any installed sklearn/nltk contrib wrapper.
    # AutoML.search best-effort autoloads known contribs by default.
    search_space = SearchSpace(include_tags=["sklearn", "nltk"])

    observer = ModelProbabilitiesArtifactObserver(
        dir_name=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
    )
    resolved_hyperpriors = (
        hyperpriors if hyperpriors is not None else RunHyperpriorsConfig()
    )
    resolved_llm = llm if llm is not None else RunLLMConfig()
    resolved_max_generations = (
        UNBOUNDED_MAX_GENERATIONS_SENTINEL
        if max_generations is None
        else int(max_generations)
    )
    if resolved_max_generations <= 0:
        raise ValueError("max_generations must be >= 1 when provided.")
    run = automl.fit(
        documents,
        labels,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        run=RunConfig(
            io=RunIOConfig(run_id=run_id, delete_existing=True),
            search=RunSearchConfig(
                search_space=search_space,
                max_generations=resolved_max_generations,
                search_timeout_s=search_timeout_s,
                population_size=population_size,
                epsilon_greed=epsilon_greed,
                random_state=SEED,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode=EVALUATION_MODE,  # validated downstream
                n_folds=N_FOLDS,
                evaluation_timeout_s=evaluation_timeout_s,
            ),
            logging=RunLoggingConfig(console_log_level=CONSOLE_LOG_LEVEL),
            observability=OBSERVABILITY,
            observers=[observer],
            hyperpriors=resolved_hyperpriors,
            llm=resolved_llm,
        ),
    )

    run_root = run.run_root
    model_probabilities_artifacts_dir = (
        run.artifacts_root / MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
    )
    best = select_best_result(run.results, run_root=run_root)
    summary = {
        "example": example_name,
        "run_id": run_id,
        "run_root": str(run_root),
        "artifacts_root": str(run.artifacts_root),
        "results_count": len(run.results),
        "best_fitness": [float(value) for value in best.fitness],
        "best_pipeline_hash": best.pipeline_hash,
        "max_examples": int(max_examples),
        "max_generations": (None if max_generations is None else int(max_generations)),
        "population_size": int(population_size),
        "search_timeout_s": float(search_timeout_s),
        "evaluation_timeout_s": float(evaluation_timeout_s),
        "console_log_level": CONSOLE_LOG_LEVEL,
        "search_log_mode": run.run_config_metadata["logging"]["search_log_mode"],
        "observability": OBSERVABILITY,
        "model_probabilities_artifacts_dir": str(model_probabilities_artifacts_dir),
        "objectives": OBJECTIVES,
        "observables": OBSERVABLES,
        "evaluation_mode": EVALUATION_MODE,
        "n_folds": int(N_FOLDS),
        "search_status": extract_search_status(run),
    }

    write_json(run_root / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=argv)
    summary = run_example(run_id=run_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
