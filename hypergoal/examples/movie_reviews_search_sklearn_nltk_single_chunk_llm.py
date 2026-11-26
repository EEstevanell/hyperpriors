"""Movie-reviews sklearn+nltk example with Hyperpriors Single-Chunk strategy (LLM backend).

Run:
  `python -m hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk_llm`

This example does not embed credentials. It expects `llm.*` to be configured via project/user
config (`.hypergoal/config.json`, `~/.config/hypergoal/config.json`) or via environment variables
(`HYPERGOAL_LLM_*`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from hypergoal.api import RunHyperpriorsConfig, RunLLMConfig, SearchRunFailedError

from .movie_reviews_search_sklearn_nltk import (
    EVALUATION_TIMEOUT_S,
    MAX_EXAMPLES,
    POPULATION_SIZE,
    SEARCH_TIMEOUT_S,
)
from .movie_reviews_search_sklearn_nltk import run_example as _run_base_example
from .movie_reviews_data import MOVIE_REVIEWS_DATASET_DESCRIPTION
from .run_cli import parse_example_run_id, resolve_example_run_root

RUN_ID = "movie-reviews-search-sklearn-nltk-single-chunk-llm"

MAX_GENERATIONS: int | None = None

HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="single_chunk",
    backend="llm",
    context_max_targets=256,
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=True,
    audit_capture_llm_prompt_text=True,
)


def run_example(
    *,
    run_id: str = RUN_ID,
) -> dict[str, object]:
    return _run_base_example(
        example_name="movie_reviews_search_sklearn_nltk_single_chunk_llm",
        run_id=run_id,
        max_examples=MAX_EXAMPLES,
        max_generations=MAX_GENERATIONS,
        population_size=POPULATION_SIZE,
        search_timeout_s=SEARCH_TIMEOUT_S,
        evaluation_timeout_s=EVALUATION_TIMEOUT_S,
        hyperpriors=HYPERPRIORS_RUN_CONFIG,
        llm=RunLLMConfig(dataset_description=MOVIE_REVIEWS_DATASET_DESCRIPTION),
        epsilon_greed=0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=argv)
    run_root = resolve_example_run_root(run_id=run_id)
    try:
        summary = run_example(run_id=run_id)
    except SearchRunFailedError as exc:
        print(
            "Search failed after execution started. "
            f"termination_reason={exc.run.termination_reason!r} "
            f"summary_path={exc.run.search_summary_path}"
        )
        print(
            "Inspect Hyperpriors artifacts (if created) under: "
            f"{run_root / 'artifacts' / 'hyperpriors'}"
        )
        raise
    except Exception:
        print(
            "Example failed. Inspect Hyperpriors artifacts (if created) under: "
            f"{run_root / 'artifacts' / 'hyperpriors'}"
        )
        raise
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
