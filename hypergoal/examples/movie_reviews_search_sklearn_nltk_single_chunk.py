"""Movie-reviews sklearn+nltk example with Hyperpriors Single-Chunk strategy (heuristic backend).

Run:
  `python -m hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk`
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from hypergoal.api import RunHyperpriorsConfig

from .movie_reviews_search_sklearn_nltk import (
    EVALUATION_TIMEOUT_S,
    MAX_EXAMPLES,
    POPULATION_SIZE,
    SEARCH_TIMEOUT_S,
)
from .movie_reviews_search_sklearn_nltk import run_example as _run_base_example
from .run_cli import parse_example_run_id

RUN_ID = "movie-reviews-search-sklearn-nltk-single-chunk"

MAX_GENERATIONS: int | None = None

HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="single_chunk",
    backend="heuristic",
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=False,
)


def run_example(
    *,
    run_id: str = RUN_ID,
) -> dict[str, object]:
    return _run_base_example(
        example_name="movie_reviews_search_sklearn_nltk_single_chunk",
        run_id=run_id,
        max_examples=MAX_EXAMPLES,
        max_generations=MAX_GENERATIONS,
        population_size=POPULATION_SIZE,
        search_timeout_s=SEARCH_TIMEOUT_S,
        evaluation_timeout_s=EVALUATION_TIMEOUT_S,
        hyperpriors=HYPERPRIORS_RUN_CONFIG,
        epsilon_greed=0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=argv)
    summary = run_example(run_id=run_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
