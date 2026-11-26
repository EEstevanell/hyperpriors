"""Transformer embeddings + sklearn classifier search on movie reviews.

Run:
  `python -m hypergoal.examples.movie_reviews_search_transformer_embeddings`

This example searches over frozen encoder embeddings composed with dense sklearn classifiers.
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
from hypergoal.core.registry import filter_algorithms, get_registry
from hypergoal.observability import ModelProbabilitiesArtifactObserver
from hypergoal.types import MatrixContinuousDense, Seq, Sentence, VectorCategorical

from .example_utils import extract_search_status, select_best_result
from .movie_reviews_data import (
    configure_example_runtime,
    load_movie_reviews,
    write_json,
)
from .run_cli import parse_example_run_id

SEED = 42
RUN_ID = "movie-reviews-search-transformer-embeddings"

MAX_EXAMPLES = 400
SEARCH_TIMEOUT_S = 1800.0
EVALUATION_TIMEOUT_S = 900.0
MAX_GENERATIONS = 10
POPULATION_SIZE = 16
MODEL_PROBABILITIES_ARTIFACTS_DIRNAME = "model_probabilities_raw"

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


def _resolve_embedding_pipeline_algorithms() -> list[type]:
    try:
        import hypergoal_sklearn  # noqa: F401
        import hypergoal_transformers  # noqa: F401
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing sklearn/transformers contribs. Install them with "
            "`python scripts/install_contrib.py --contrib sklearn --contrib transformers` "
            "from the repository root."
        ) from exc

    registry = get_registry()
    embedders = [
        entry.cls
        for entry in registry.values()
        if "encoder-embedding" in entry.tags and "heavy" not in entry.tags
    ]
    classifiers = filter_algorithms(
        input_type=MatrixContinuousDense,
        output_type=VectorCategorical,
    )
    return [*embedders, *classifiers]


def run_example(
    *,
    example_name: str = "movie_reviews_search_transformer_embeddings",
    run_id: str = RUN_ID,
    max_examples: int = MAX_EXAMPLES,
    max_generations: int = MAX_GENERATIONS,
    population_size: int = POPULATION_SIZE,
    search_timeout_s: float = SEARCH_TIMEOUT_S,
    evaluation_timeout_s: float = EVALUATION_TIMEOUT_S,
    hyperpriors: RunHyperpriorsConfig | None = None,
    llm: RunLLMConfig | None = None,
) -> dict[str, object]:
    configure_example_runtime()
    documents, labels = load_movie_reviews(max_examples=max_examples, seed=SEED)

    automl = AutoML(input_types=[Seq[Sentence]], output_type=VectorCategorical)
    search_space = SearchSpace(algorithms=_resolve_embedding_pipeline_algorithms())

    observer = ModelProbabilitiesArtifactObserver(
        dir_name=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
    )
    resolved_hyperpriors = (
        hyperpriors if hyperpriors is not None else RunHyperpriorsConfig()
    )
    resolved_llm = llm if llm is not None else RunLLMConfig()
    run = automl.fit(
        documents,
        labels,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        run=RunConfig(
            io=RunIOConfig(run_id=run_id, delete_existing=True),
            search=RunSearchConfig(
                search_space=search_space,
                max_generations=int(max_generations),
                search_timeout_s=search_timeout_s,
                population_size=population_size,
                random_state=SEED,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode=EVALUATION_MODE,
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

    best = select_best_result(run.results, run_root=run.run_root)
    summary = {
        "example": example_name,
        "run_id": run_id,
        "run_root": str(run.run_root),
        "artifacts_root": str(run.artifacts_root),
        "results_count": len(run.results),
        "best_fitness": [float(value) for value in best.fitness],
        "best_pipeline_hash": best.pipeline_hash,
        "max_examples": int(max_examples),
        "max_generations": int(max_generations),
        "population_size": int(population_size),
        "search_timeout_s": float(search_timeout_s),
        "evaluation_timeout_s": float(evaluation_timeout_s),
        "console_log_level": CONSOLE_LOG_LEVEL,
        "search_log_mode": run.run_config_metadata["logging"]["search_log_mode"],
        "observability": OBSERVABILITY,
        "model_probabilities_artifacts_dir": str(
            run.artifacts_root / MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
        ),
        "objectives": OBJECTIVES,
        "observables": OBSERVABLES,
        "evaluation_mode": EVALUATION_MODE,
        "n_folds": int(N_FOLDS),
        "search_status": extract_search_status(run),
    }

    write_json(run.run_root / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=argv)
    summary = run_example(run_id=run_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
