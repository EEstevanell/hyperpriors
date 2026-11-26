"""IMDb sklearn+nltk example with Hyperpriors Single-Chunk strategy (LLM backend).

Run:
  `python -m hypergoal.examples.imdb_search_sklearn_nltk_single_chunk_llm`

This example does not embed credentials. It expects `llm.*` to be configured via project/user
config (`.hypergoal/config.json`, `~/.config/hypergoal/config.json`) or via environment variables
(`HYPERGOAL_LLM_*`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from hypergoal.api import RunHyperpriorsConfig, RunLLMConfig

from .imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION, load_imdb_full
from .imdb_search_sklearn_nltk_common import (
    DEFAULT_OFFICIAL_TEST_TOP_K,
    IMDB_EVALUATION_MEMORY_LIMIT_BYTES,
    run_imdb_search_example,
)
from .run_cli import parse_example_run_id

SEED = 42
RUN_ID = "imdb-search-sklearn-nltk-single-chunk-llm-1"

SEARCH_TIMEOUT_S = 3600.0
EVALUATION_TIMEOUT_S = 900.0
EVALUATION_MEMORY_LIMIT_BYTES = IMDB_EVALUATION_MEMORY_LIMIT_BYTES
MAX_GENERATIONS: int | None = None
POPULATION_SIZE = 10
MODEL_PROBABILITIES_ARTIFACTS_DIRNAME = "model_probabilities_raw"
# 120s proved too tight for reasoning-model assessment prompts under provider
# congestion.
LLM_TIMEOUT_S = 300.0
LLM_MAX_RETRIES = 4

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
    max_generations: int | None = MAX_GENERATIONS,
    population_size: int = POPULATION_SIZE,
    official_test_top_k: int = DEFAULT_OFFICIAL_TEST_TOP_K,
) -> dict[str, object]:
    return run_imdb_search_example(
        example_name="imdb_search_sklearn_nltk_single_chunk_llm",
        load_dataset=load_imdb_full,
        run_id=run_id,
        seed=SEED,
        search_timeout_s=SEARCH_TIMEOUT_S,
        evaluation_timeout_s=EVALUATION_TIMEOUT_S,
        evaluation_memory_limit_bytes=EVALUATION_MEMORY_LIMIT_BYTES,
        max_generations=max_generations,
        population_size=population_size,
        evaluation_mode=EVALUATION_MODE,
        n_folds=N_FOLDS,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        official_test_top_k=official_test_top_k,
        console_log_level=CONSOLE_LOG_LEVEL,
        observability=OBSERVABILITY,
        model_probabilities_artifacts_dirname=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME,
        hyperpriors=HYPERPRIORS_RUN_CONFIG,
        llm=RunLLMConfig(
            dataset_description=IMDB_SENTIMENT_DATASET_DESCRIPTION,
            timeout_s=LLM_TIMEOUT_S,
            max_retries=LLM_MAX_RETRIES,
        ),
        epsilon_greed=0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=argv)
    summary = run_example(run_id=run_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
