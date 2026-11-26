"""Shared orchestration for local text-classification benchmark examples."""

from __future__ import annotations

from collections.abc import Callable

from hypergoal.api import RunHyperpriorsConfig, RunLLMConfig
from hypergoal.runtime.evaluation.stratification import StratifyMode

from .imdb_search_sklearn_nltk_common import (
    DEFAULT_OFFICIAL_TEST_TOP_K,
    IMDB_EVALUATION_MEMORY_LIMIT_BYTES,
    run_imdb_search_example,
)
from .text_classification_data import TextClassificationBenchmarkDataset

TEXT_CLASSIFICATION_EVALUATION_MEMORY_LIMIT_BYTES = IMDB_EVALUATION_MEMORY_LIMIT_BYTES


def run_text_classification_search_example(
    *,
    example_name: str,
    dataset_name: str,
    dataset_description: str,
    load_dataset: Callable[[], TextClassificationBenchmarkDataset],
    run_id: str,
    seed: int,
    search_timeout_s: float,
    evaluation_timeout_s: float,
    max_generations: int | None,
    population_size: int,
    evaluation_mode: str,
    n_folds: int | None = None,
    test_size: float | None = None,
    stratify: StratifyMode | None = None,
    objectives: list[str],
    observables: list[str],
    official_test_top_k: int = DEFAULT_OFFICIAL_TEST_TOP_K,
    console_log_level: str = "INFO",
    observability: dict[str, object] | None = None,
    model_probabilities_artifacts_dirname: str = "model_probabilities_raw",
    epsilon_greed: float | None = None,
    evaluation_memory_limit_bytes: (
        int | None
    ) = TEXT_CLASSIFICATION_EVALUATION_MEMORY_LIMIT_BYTES,
    hyperpriors: RunHyperpriorsConfig | None = None,
    llm: RunLLMConfig | None = None,
) -> dict[str, object]:
    """Reuse the benchmark-clean sklearn+nltk search runtime for non-IMDb datasets."""

    summary = run_imdb_search_example(
        example_name=example_name,
        load_dataset=load_dataset,
        run_id=run_id,
        seed=seed,
        search_timeout_s=search_timeout_s,
        evaluation_timeout_s=evaluation_timeout_s,
        max_generations=max_generations,
        population_size=population_size,
        evaluation_mode=evaluation_mode,
        n_folds=n_folds,
        test_size=test_size,
        stratify=stratify,
        objectives=objectives,
        observables=observables,
        official_test_top_k=official_test_top_k,
        console_log_level=console_log_level,
        observability=(
            {"telemetry": {"mode": "basic"}} if observability is None else observability
        ),
        model_probabilities_artifacts_dirname=model_probabilities_artifacts_dirname,
        epsilon_greed=epsilon_greed,
        evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
        hyperpriors=hyperpriors,
        llm=llm,
    )
    summary["dataset_name"] = dataset_name
    summary["dataset_description"] = dataset_description
    return summary
