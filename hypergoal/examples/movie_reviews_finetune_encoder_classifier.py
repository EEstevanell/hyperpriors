"""Encoder-classifier fine-tune search on movie reviews.

Run:
  `python -m hypergoal.examples.movie_reviews_finetune_encoder_classifier`

The searched fine-tune wrappers now separate pretrained model choice from fine-tune policy:
`base_model` selects a curated pretrained model identity, while train/predict batch size and input
length policy belong to the fine-tune wrapper itself.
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
from hypergoal.core.registry import filter_algorithms
from hypergoal.types import Document, Seq, VectorCategorical

from .example_utils import extract_search_status, select_best_result
from .movie_reviews_data import (
    configure_example_runtime,
    load_movie_reviews,
    write_json,
)
from .run_cli import parse_example_run_id

SEED = 42
RUN_ID = "movie-reviews-finetune-encoder-classifier"

MAX_EXAMPLES = 400
SEARCH_TIMEOUT_S = 1800.0
EVALUATION_TIMEOUT_S = 300.0
MAX_GENERATIONS = 8
POPULATION_SIZE = 12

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


def _resolve_encoder_classifier_algorithms() -> list[type]:
    try:
        import hypergoal_transformers
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing transformers contrib. Install it with "
            "`python scripts/install_contrib.py --contrib transformers` "
            "from the repository root, or use `environment.contrib.transformers.yml`."
        ) from exc
    except ImportError as exc:
        raise ImportError(
            "Transformers finetune wrappers require extra deps (e.g. peft). "
            "Install with `pip install -e ./hypergoal_transformers[finetune]` "
            "or use the contrib environment."
        ) from exc

    try:
        hypergoal_transformers.register_finetune_wrappers()
    except ImportError as exc:
        raise ImportError(
            "Transformers finetune wrappers require extra deps (e.g. peft). "
            "Install with `pip install -e ./hypergoal_transformers[finetune]` "
            "or use the contrib environment."
        ) from exc
    return filter_algorithms(tags={"encoder-classifier", "finetune"})


def run_example(
    *,
    example_name: str = "movie_reviews_finetune_encoder_classifier",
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

    automl = AutoML(input_types=[Seq[Document]], output_type=VectorCategorical)
    # Search explores encoder-classifier fine-tune wrappers whose `base_model` is chosen
    # separately from strategy-owned runtime fields like train/predict batch size.
    search_space = SearchSpace(algorithms=_resolve_encoder_classifier_algorithms())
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
