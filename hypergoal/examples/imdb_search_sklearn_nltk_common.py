"""Shared orchestration for sklearn+nltk IMDb search examples.

These examples differ only in Hyperpriors wiring (disabled vs. enabled backends).
We keep the actual dataset load + AutoML.fit call in one place to reduce drift.
"""

from __future__ import annotations

from collections.abc import Callable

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
from hypergoal.runtime.evaluation.stratification import StratifyMode
from hypergoal.types import Document, Seq, VectorCategorical

from .benchmark_artifacts import (
    build_benchmark_summary_payload,
    canonical_benchmark_artifact_paths,
    write_completed_benchmark_artifacts,
    write_official_test_progress,
)
from .example_utils import extract_search_status, select_best_result
from .imdb_benchmark import (
    OfficialTestEvaluation,
    evaluate_top_k_on_official_test,
    validate_official_test_rows,
)
from .imdb_data import IMDbBenchmarkDataset
from .movie_reviews_data import configure_example_runtime
from .text_classification_data import (
    holdout_split_args,
    resolve_search_partition,
    validation_partition_protocol,
)

UNBOUNDED_MAX_GENERATIONS_SENTINEL = 2_147_483_647
IMDB_EVALUATION_MEMORY_LIMIT_BYTES = 64 * 1024**3
DEFAULT_OFFICIAL_TEST_TOP_K = 2


def _resolve_max_generations(max_generations: int | None) -> int:
    if max_generations is None:
        return UNBOUNDED_MAX_GENERATIONS_SENTINEL
    resolved = int(max_generations)
    if resolved <= 0:
        raise ValueError("max_generations must be >= 1 when provided.")
    return resolved


def _official_test_dataset_protocol(
    *,
    benchmark_data: IMDbBenchmarkDataset,
    search_samples: int,
    official_test_samples: int,
) -> dict[str, object]:
    return {
        "benchmark_mode": "official_test_withheld",
        "train_split_names": list(benchmark_data.train_split_names),
        "test_split_name": benchmark_data.test_split_name,
        "train_includes_eval_split": benchmark_data.train_includes_eval_split,
        "search_samples": int(search_samples),
        "official_test_samples": int(official_test_samples),
        **validation_partition_protocol(benchmark_data),
    }


def run_imdb_search_example(
    *,
    example_name: str,
    load_dataset: Callable[..., IMDbBenchmarkDataset],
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
    console_log_level: str,
    observability: dict[str, object],
    model_probabilities_artifacts_dirname: str,
    epsilon_greed: float | None = None,
    evaluation_memory_limit_bytes: int | None = IMDB_EVALUATION_MEMORY_LIMIT_BYTES,
    hyperpriors: RunHyperpriorsConfig | None = None,
    llm: RunLLMConfig | None = None,
) -> dict[str, object]:
    """Run one IMDb search example with explicit in-code config.

    The example relies on the public `RunIOConfig` contract for deterministic
    run-root replacement and does not add a separate example-only path layer.
    A dataset with a predefined validation partition replaces the random
    `test_size`/`stratify` holdout split.
    """
    configure_example_runtime()

    benchmark_data = load_dataset()
    partition = resolve_search_partition(benchmark_data)
    X_train = partition.texts
    y_train = partition.labels
    X_test = benchmark_data.official_test_texts
    y_test = benchmark_data.official_test_labels
    if not X_train or not y_train:
        raise ValueError("IMDb benchmark loader returned an empty search dataset.")
    if not X_test or not y_test:
        raise ValueError(
            "IMDb benchmark loader returned an empty official test dataset."
        )

    automl = AutoML(input_types=[Seq[Document]], output_type=VectorCategorical)
    search_space = SearchSpace(include_tags=["sklearn", "nltk"])
    observer = ModelProbabilitiesArtifactObserver(
        dir_name=model_probabilities_artifacts_dirname
    )

    resolved_hyperpriors = (
        hyperpriors if hyperpriors is not None else RunHyperpriorsConfig()
    )
    resolved_llm = llm if llm is not None else RunLLMConfig()
    resolved_max_generations = _resolve_max_generations(max_generations)

    if partition.validation_start is not None and evaluation_mode != "holdout":
        raise ValueError(
            "A predefined validation partition requires holdout evaluation_mode "
            f"(got {evaluation_mode!r})."
        )
    test_size, stratify = holdout_split_args(
        partition, test_size=test_size, stratify=stratify
    )

    evaluation_config_kwargs: dict[str, object] = {
        "evaluation_mode": evaluation_mode,  # validated downstream
        "evaluation_timeout_s": evaluation_timeout_s,
        "evaluation_memory_limit_bytes": evaluation_memory_limit_bytes,
        "validation_start": partition.validation_start,
    }
    if evaluation_mode == "cv":
        if test_size is not None:
            raise ValueError("test_size is not supported for cv evaluation_mode.")
        if n_folds is None:
            raise ValueError("n_folds is required for cv evaluation_mode.")
        evaluation_config_kwargs["n_folds"] = int(n_folds)
    elif evaluation_mode == "holdout":
        if n_folds is not None:
            raise ValueError("n_folds is not supported for holdout evaluation_mode.")
        if test_size is not None:
            evaluation_config_kwargs["test_size"] = float(test_size)
        elif partition.validation_start is None:
            raise ValueError("test_size is required for holdout evaluation_mode.")
    else:
        raise ValueError(
            "evaluation_mode must be either 'cv' or 'holdout' "
            f"(got {evaluation_mode!r})."
        )
    if stratify is not None:
        evaluation_config_kwargs["stratify"] = stratify

    run_config = RunConfig(
        io=RunIOConfig(run_id=run_id, delete_existing=True),
        search=RunSearchConfig(
            search_space=search_space,
            max_generations=resolved_max_generations,
            search_timeout_s=search_timeout_s,
            population_size=population_size,
            epsilon_greed=epsilon_greed,
            random_state=seed,
        ),
        evaluation=RunEvaluationConfig(**evaluation_config_kwargs),
        logging=RunLoggingConfig(console_log_level=console_log_level),
        observability=observability,
        observers=[observer],
        hyperpriors=resolved_hyperpriors,
        llm=resolved_llm,
    )

    run = automl.fit(
        X_train,
        y_train,
        objectives=objectives,
        observables=observables,
        run=run_config,
    )

    run_root = run.run_root
    model_probabilities_artifacts_dir = (
        run.artifacts_root / model_probabilities_artifacts_dirname
    )
    best = select_best_result(run.results, run_root=run_root)
    metric_names = list(dict.fromkeys([*objectives, *observables]))
    dataset_protocol = _official_test_dataset_protocol(
        benchmark_data=benchmark_data,
        search_samples=len(X_train),
        official_test_samples=len(X_test),
    )
    artifact_paths = canonical_benchmark_artifact_paths(run_root)
    partial_official_rows: list[OfficialTestEvaluation] = []

    def _on_row_evaluated(
        _row: OfficialTestEvaluation,
        ranked_rows: list[OfficialTestEvaluation],
    ) -> None:
        partial_official_rows[:] = list(ranked_rows)
        write_official_test_progress(
            paths=artifact_paths,
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            requested_top_k=official_test_top_k,
            status="in_progress",
            rows=partial_official_rows,
        )

    write_official_test_progress(
        paths=artifact_paths,
        dataset_protocol=dataset_protocol,
        metric_names=metric_names,
        requested_top_k=official_test_top_k,
        status="in_progress",
        rows=[],
    )

    try:
        official_test_rows = evaluate_top_k_on_official_test(
            run=run,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            objective_names=objectives,
            metric_names=metric_names,
            top_k=official_test_top_k,
            on_row_evaluated=_on_row_evaluated,
        )
        official_test_rows = validate_official_test_rows(official_test_rows)
        partial_official_rows[:] = list(official_test_rows)
        summary = build_benchmark_summary_payload(
            example_name=example_name,
            run_id=run_id,
            seed=seed,
            run_root=run_root,
            artifacts_root=run.artifacts_root,
            results_count=len(run.results),
            best_search_validation_fitness=best.fitness,
            best_search_pipeline_hash=best.pipeline_hash,
            max_generations=max_generations,
            population_size=population_size,
            search_timeout_s=search_timeout_s,
            evaluation_timeout_s=evaluation_timeout_s,
            evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
            console_log_level=console_log_level,
            search_log_mode=run.run_config_metadata["logging"]["search_log_mode"],
            observability=observability,
            model_probabilities_artifacts_dir=model_probabilities_artifacts_dir,
            objectives=objectives,
            observables=observables,
            evaluation_mode=evaluation_mode,
            n_folds=n_folds,
            test_size=test_size,
            stratify=stratify,
            dataset_protocol=dataset_protocol,
            official_test_rows=official_test_rows,
            metric_names=metric_names,
            official_test_top_k=official_test_top_k,
            search_status=extract_search_status(run),
            official_results_path=artifact_paths.results_path,
            official_leaderboard_csv_path=artifact_paths.leaderboard_path,
        )
        write_completed_benchmark_artifacts(
            paths=artifact_paths,
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            requested_top_k=official_test_top_k,
            rows=official_test_rows,
            summary_payload=summary,
        )
    except Exception as exc:
        write_official_test_progress(
            paths=artifact_paths,
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            requested_top_k=official_test_top_k,
            status="failed",
            rows=partial_official_rows,
            error=str(exc),
        )
        raise
    return summary
