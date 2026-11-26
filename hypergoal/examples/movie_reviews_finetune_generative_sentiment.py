"""Fine-tune generative sentiment search on movie reviews (transformers registry).

Run:
  `python -m hypergoal.examples.movie_reviews_finetune_generative_sentiment`

This example intentionally uses locked runtime bounds so it stays approachable and finishes in
~30 minutes tops (see module constants below).

The searched fine-tune wrappers now separate pretrained model choice from fine-tune policy:
`base_model` selects a curated pretrained model identity, while batch sizing and decoding settings
stay owned by the fine-tune wrapper.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import cast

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
from hypergoal.types import GeneratedText, Prompt, Seq, Target

from .example_utils import extract_search_status, select_best_result
from .movie_reviews_data import (
    build_sentiment_prompts,  # noqa: E402
    compute_accuracy,
    configure_example_runtime,
    load_movie_reviews,
    normalize_sentiment_label,
    sentiment_accuracy,
    sentiment_f1_macro,
    to_generative_labels,
    write_json,
    write_predictions_csv,
)
from .run_cli import parse_example_run_id, prepare_example_run_root

# Locked bounds for a predictable, tutorial-shaped run.
MAX_EXAMPLES = 1200
MAX_REVIEW_CHARS = 1200
SEED = 42
RUN_ID = "movie-reviews-finetune-generative-search"

SEARCH_TIMEOUT_S = 1800.0
EVALUATION_TIMEOUT_S = 300.0
MAX_GENERATIONS = 10
POPULATION_SIZE = 20

EVALUATION_MODE = "cv"
EVALUATION_N_FOLDS = 2
OBJECTIVES = [sentiment_f1_macro]
OBJECTIVE_NAMES = ["sentiment_f1_macro"]
OBSERVABLES = [sentiment_accuracy]
OBSERVABLE_NAMES = ["sentiment_accuracy"]

CONSOLE_LOG_LEVEL = "INFO"
OBSERVABILITY = {
    "telemetry": {"mode": "basic"},
    "model_updates": {
        "capture_level": "full",
        "summary_level": "detailed",
        "export_to_telemetry": True,
    },
}

EVAL_SAMPLE_SIZE = 200


def run_example(
    *,
    example_name: str = "movie_reviews_finetune_generative_sentiment",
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
    try:
        import hypergoal_transformers

        hypergoal_transformers.register_finetune_wrappers()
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

    texts, labels = load_movie_reviews(max_examples=max_examples, seed=SEED)
    prompts = build_sentiment_prompts(texts, max_chars=MAX_REVIEW_CHARS)
    generative_labels = to_generative_labels(labels)

    automl = AutoML(input_types=[Seq[Prompt]], output_type=Seq[GeneratedText])
    # Search explores seq2seq fine-tune wrappers whose `base_model` is independent from
    # strategy-owned batch sizing and generation settings.
    search_space = SearchSpace(
        include_tags=["text-generation-conditional", "finetune"],
    )

    run_root = prepare_example_run_root(run_id=run_id)
    resolved_hyperpriors = (
        hyperpriors if hyperpriors is not None else RunHyperpriorsConfig()
    )
    resolved_llm = llm if llm is not None else RunLLMConfig()
    run = automl.fit(
        prompts,
        generative_labels,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        run=RunConfig(
            io=RunIOConfig(run_id=run_id, run_root=run_root),
            search=RunSearchConfig(
                search_space=search_space,
                max_generations=max_generations,
                population_size=population_size,
                search_timeout_s=search_timeout_s,
                random_state=SEED,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode=EVALUATION_MODE,  # validated downstream
                n_folds=EVALUATION_N_FOLDS,
                evaluation_timeout_s=evaluation_timeout_s,
            ),
            logging=RunLoggingConfig(console_log_level=CONSOLE_LOG_LEVEL),
            observability=OBSERVABILITY,
            hyperpriors=resolved_hyperpriors,
            llm=resolved_llm,
        ),
    )

    best = select_best_result(run.results, run_root=run_root)

    sample_prompts = prompts[:EVAL_SAMPLE_SIZE]
    sample_labels = generative_labels[:EVAL_SAMPLE_SIZE]

    # Evaluate the best pipeline on a small fixed sample to keep this example bounded.
    values = best.pipeline.eval().run(
        root_values={
            Seq[Prompt]: sample_prompts,
            Target[Seq[GeneratedText]]: sample_labels,
        }
    )
    after_raw = [
        str(value) for value in cast(Sequence[object], values[Seq[GeneratedText]])
    ]
    after_normalized = [normalize_sentiment_label(value) for value in after_raw]
    after_accuracy = compute_accuracy(after_normalized, sample_labels)
    after_parsed = sum(value is not None for value in after_normalized)
    summary = {
        "example": example_name,
        "run_id": run_id,
        "run_root": str(run_root),
        "artifacts_root": str(run.artifacts_root),
        "results_count": len(run.results),
        "best_fitness": [float(value) for value in best.fitness],
        "best_pipeline_hash": best.pipeline_hash,
        "eval_sample_size": EVAL_SAMPLE_SIZE,
        "sample_accuracy_after": after_accuracy,
        "sample_parsed_rate_after": after_parsed / len(sample_labels),
        "max_generations": int(max_generations),
        "population_size": int(population_size),
        "search_timeout_s": float(search_timeout_s),
        "evaluation_timeout_s": float(evaluation_timeout_s),
        "console_log_level": CONSOLE_LOG_LEVEL,
        "search_log_mode": run.run_config_metadata["logging"]["search_log_mode"],
        "observability": OBSERVABILITY,
        "objectives": OBJECTIVE_NAMES,
        "observables": OBSERVABLE_NAMES,
        "evaluation_mode": EVALUATION_MODE,
        "n_folds": int(EVALUATION_N_FOLDS),
        "search_status": extract_search_status(run),
    }

    write_json(run_root / "summary.json", summary)
    write_predictions_csv(
        run_root / "predictions_after.csv",
        prompts=sample_prompts,
        labels=sample_labels,
        raw_predictions=after_raw,
        normalized_predictions=after_normalized,
    )

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=argv)
    summary = run_example(run_id=run_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
