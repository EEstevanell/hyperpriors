"""Shared orchestration for benchmark-clean encoder-classifier finetune experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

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

from ..benchmark_artifacts import (
    build_benchmark_summary_payload,
    canonical_benchmark_artifact_paths,
    write_completed_benchmark_artifacts,
    write_official_test_progress,
)
from ..example_utils import extract_search_status, select_best_result
from ..imdb_benchmark import OfficialTestEvaluation, evaluate_top_k_on_official_test
from ..movie_reviews_data import configure_example_runtime
from ..text_classification_data import (
    SearchPartition,
    TextClassificationBenchmarkDataset,
    holdout_split_args,
    resolve_search_partition,
    validation_partition_protocol,
)
from ..text_classification_search_sklearn_nltk_common import (
    TEXT_CLASSIFICATION_EVALUATION_MEMORY_LIMIT_BYTES,
)
from ..transformers_search_surface import (
    register_transformers_finetune_wrappers,
    resolve_transformers_search_surface,
)
from .imdb_experiment_common import (
    GPT_OSS_120B_MODEL,
    MAIN_ADVISOR_MODEL,
    advisor_decoding,
    CONSOLE_LOG_LEVEL,
    DEFAULT_SEED,
    GLM_5P3_FLASH_MODEL,
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    HEURISTIC_HYPERPRIORS_RUN_CONFIG,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    LLM_HYPERPRIORS_RUN_CONFIG,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_S,
    MODEL_PROBABILITIES_ARTIFACTS_DIRNAME,
    OBJECTIVES,
    OBSERVABILITY,
    OBSERVABLES,
)

EVALUATION_MEMORY_LIMIT_BYTES = TEXT_CLASSIFICATION_EVALUATION_MEMORY_LIMIT_BYTES
# Population 8 with 12 generations caps the search at 96 evaluations, so the
# search time stays the binding budget.
MAX_GENERATIONS = 12
POPULATION_SIZE = 8
OFFICIAL_TEST_TOP_K = 1

EVALUATION_MODE = "holdout"
TEST_SIZE = 0.2
STRATIFY = True


@dataclass(frozen=True, slots=True)
class TextClassificationEncoderExperimentProtocol:
    """Dataset-specific budgets for one canonical Finetuning family."""

    dataset_name: str
    search_timeout_s: float
    evaluation_timeout_s: float


SST2_SEARCH_TIMEOUT_S = 21_600.0
IMDB_SEARCH_TIMEOUT_S = 25_200.0
AG_NEWS_SEARCH_TIMEOUT_S = 28_800.0
LIAR_SEARCH_TIMEOUT_S = 14_400.0

SST2_EVALUATION_TIMEOUT_S = 2_100.0
IMDB_EVALUATION_TIMEOUT_S = 2_100.0
AG_NEWS_EVALUATION_TIMEOUT_S = 2_400.0
LIAR_EVALUATION_TIMEOUT_S = 1_500.0

_PROTOCOLS: dict[str, TextClassificationEncoderExperimentProtocol] = {
    "sst2": TextClassificationEncoderExperimentProtocol(
        dataset_name="sst2",
        search_timeout_s=SST2_SEARCH_TIMEOUT_S,
        evaluation_timeout_s=SST2_EVALUATION_TIMEOUT_S,
    ),
    "imdb": TextClassificationEncoderExperimentProtocol(
        dataset_name="imdb",
        search_timeout_s=IMDB_SEARCH_TIMEOUT_S,
        evaluation_timeout_s=IMDB_EVALUATION_TIMEOUT_S,
    ),
    "ag-news": TextClassificationEncoderExperimentProtocol(
        dataset_name="ag-news",
        search_timeout_s=AG_NEWS_SEARCH_TIMEOUT_S,
        evaluation_timeout_s=AG_NEWS_EVALUATION_TIMEOUT_S,
    ),
    "liar": TextClassificationEncoderExperimentProtocol(
        dataset_name="liar",
        search_timeout_s=LIAR_SEARCH_TIMEOUT_S,
        evaluation_timeout_s=LIAR_EVALUATION_TIMEOUT_S,
    ),
}


def resolve_text_classification_encoder_protocol(
    dataset_name: str,
) -> TextClassificationEncoderExperimentProtocol:
    """Return the canonical Finetuning budget for one benchmark dataset."""

    try:
        return _PROTOCOLS[dataset_name]
    except KeyError as exc:
        raise ValueError(
            "Unsupported text-classification encoder-finetune dataset "
            f"{dataset_name!r}."
        ) from exc


def build_llm_run_config(
    *, dataset_description: str, model: str = MAIN_ADVISOR_MODEL
) -> RunLLMConfig:
    """Return the standard long-run LLM config for one encoder-finetune family.

    `model` defaults to the main advisor, GLM-5.3-Flash; decoding follows
    `advisor_decoding(model)`.
    """

    decoding = advisor_decoding(model)
    return RunLLMConfig(
        model=model,
        dataset_description=dataset_description,
        timeout_s=LLM_TIMEOUT_S,
        max_retries=LLM_MAX_RETRIES,
        temperature=decoding.temperature,
        max_output_tokens=decoding.max_output_tokens,
        reasoning_effort=decoding.reasoning_effort,
    )


def build_text_classification_encoder_finetune_search_space() -> SearchSpace:
    """Return the semantic top-level wrapper selector for Finetuning."""

    return SearchSpace(
        include_tags=["encoder-classifier", "finetune"],
        exclude_tags=["text-generation", "text-generation-conditional"],
    )


def build_text_classification_encoder_base_model_space() -> SearchSpace:
    """Return the semantic base-model selector for Finetuning."""

    return SearchSpace(
        include_tags=["classification-base-model"],
        exclude_tags=["finetune"],
    )


def run_text_classification_encoder_finetune_experiment(
    *,
    example_name: str,
    dataset_name: str,
    dataset_description: str,
    load_dataset: Callable[[], TextClassificationBenchmarkDataset],
    run_id: str,
    seed: int,
    hyperpriors: RunHyperpriorsConfig | None = None,
    llm: RunLLMConfig | None = None,
) -> dict[str, object]:
    """Run one benchmark-clean encoder-classifier finetuning experiment."""

    configure_example_runtime()
    protocol = resolve_text_classification_encoder_protocol(dataset_name)
    contrib_provenance = register_transformers_finetune_wrappers()
    surface = resolve_transformers_search_surface(
        search_space=build_text_classification_encoder_finetune_search_space(),
        base_model_space=build_text_classification_encoder_base_model_space(),
        selector_tags={
            "wrapper_include_tags": ["encoder-classifier", "finetune"],
            "wrapper_exclude_tags": [
                "text-generation",
                "text-generation-conditional",
            ],
            "base_model_include_tags": ["classification-base-model"],
            "base_model_exclude_tags": ["finetune"],
        },
        contrib_provenance=contrib_provenance,
    )

    benchmark = load_dataset()
    partition = resolve_search_partition(benchmark)
    search_texts = partition.texts
    search_labels = partition.labels
    official_test_texts = benchmark.official_test_texts
    official_test_labels = benchmark.official_test_labels
    if not search_texts or not search_labels:
        raise ValueError(
            "Text-classification benchmark loader returned an empty search set."
        )
    if not official_test_texts or not official_test_labels:
        raise ValueError(
            "Text-classification benchmark loader returned an empty official test set."
        )

    automl = AutoML(input_types=[Seq[Document]], output_type=VectorCategorical)
    observer = ModelProbabilitiesArtifactObserver(
        dir_name=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
    )
    resolved_hyperpriors = (
        hyperpriors if hyperpriors is not None else RunHyperpriorsConfig(enabled=False)
    )
    resolved_llm = llm if llm is not None else RunLLMConfig()
    test_size, stratify = holdout_split_args(
        partition, test_size=TEST_SIZE, stratify=STRATIFY
    )
    run = automl.fit(
        search_texts,
        search_labels,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        run=RunConfig(
            io=RunIOConfig(run_id=run_id, delete_existing=True),
            search=RunSearchConfig(
                search_space=surface.search_space,
                max_generations=MAX_GENERATIONS,
                search_timeout_s=protocol.search_timeout_s,
                population_size=POPULATION_SIZE,
                random_state=seed,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode=EVALUATION_MODE,
                test_size=test_size,
                stratify=stratify,
                validation_start=partition.validation_start,
                evaluation_timeout_s=protocol.evaluation_timeout_s,
                evaluation_memory_limit_bytes=EVALUATION_MEMORY_LIMIT_BYTES,
            ),
            logging=RunLoggingConfig(console_log_level=CONSOLE_LOG_LEVEL),
            observability=OBSERVABILITY,
            observers=[observer],
            hyperpriors=resolved_hyperpriors,
            llm=resolved_llm,
        ),
    )

    best = select_best_result(run.results, run_root=run.run_root)
    metric_names = list(dict.fromkeys([*OBJECTIVES, *OBSERVABLES]))
    dataset_protocol = _dataset_protocol_payload(
        benchmark=benchmark,
        partition=partition,
        dataset_name=dataset_name,
        dataset_description=dataset_description,
    )
    artifact_paths = canonical_benchmark_artifact_paths(run.run_root)
    partial_rows: list[OfficialTestEvaluation] = []

    def _on_row_evaluated(
        _row: OfficialTestEvaluation,
        ranked_rows: list[OfficialTestEvaluation],
    ) -> None:
        partial_rows[:] = list(ranked_rows)
        write_official_test_progress(
            paths=artifact_paths,
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            requested_top_k=OFFICIAL_TEST_TOP_K,
            status="in_progress",
            rows=partial_rows,
        )

    write_official_test_progress(
        paths=artifact_paths,
        dataset_protocol=dataset_protocol,
        metric_names=metric_names,
        requested_top_k=OFFICIAL_TEST_TOP_K,
        status="in_progress",
        rows=[],
    )

    try:
        official_test_rows = evaluate_top_k_on_official_test(
            run=run,
            X_train=search_texts,
            y_train=search_labels,
            X_test=official_test_texts,
            y_test=official_test_labels,
            objective_names=OBJECTIVES,
            metric_names=metric_names,
            top_k=OFFICIAL_TEST_TOP_K,
            on_row_evaluated=_on_row_evaluated,
        )
        partial_rows[:] = list(official_test_rows)
        summary = build_benchmark_summary_payload(
            example_name=example_name,
            run_id=run_id,
            seed=seed,
            run_root=run.run_root,
            artifacts_root=run.artifacts_root,
            results_count=len(run.results),
            best_search_validation_fitness=best.fitness,
            best_search_pipeline_hash=best.pipeline_hash,
            max_generations=MAX_GENERATIONS,
            population_size=POPULATION_SIZE,
            search_timeout_s=protocol.search_timeout_s,
            evaluation_timeout_s=protocol.evaluation_timeout_s,
            evaluation_memory_limit_bytes=EVALUATION_MEMORY_LIMIT_BYTES,
            console_log_level=CONSOLE_LOG_LEVEL,
            search_log_mode=run.run_config_metadata["logging"]["search_log_mode"],
            observability=OBSERVABILITY,
            model_probabilities_artifacts_dir=(
                run.artifacts_root / MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
            ),
            objectives=OBJECTIVES,
            observables=OBSERVABLES,
            evaluation_mode=EVALUATION_MODE,
            n_folds=None,
            test_size=test_size,
            stratify=stratify,
            dataset_protocol=dataset_protocol,
            official_test_rows=official_test_rows,
            metric_names=metric_names,
            official_test_top_k=OFFICIAL_TEST_TOP_K,
            search_status=extract_search_status(run),
            official_results_path=artifact_paths.results_path,
            official_leaderboard_csv_path=artifact_paths.leaderboard_path,
        )
        summary["search_space_inventory"] = surface.summary_payload()
        write_completed_benchmark_artifacts(
            paths=artifact_paths,
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            requested_top_k=OFFICIAL_TEST_TOP_K,
            rows=official_test_rows,
            summary_payload=summary,
        )
    except Exception as exc:
        write_official_test_progress(
            paths=artifact_paths,
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            requested_top_k=OFFICIAL_TEST_TOP_K,
            status="failed",
            rows=partial_rows,
            error=str(exc),
        )
        raise

    return summary


def _dataset_protocol_payload(
    *,
    benchmark: TextClassificationBenchmarkDataset,
    partition: SearchPartition,
    dataset_name: str,
    dataset_description: str,
) -> dict[str, object]:
    return {
        "benchmark_mode": "official_test_withheld",
        "dataset_name": dataset_name,
        "dataset_description": dataset_description,
        "train_split_names": list(benchmark.train_split_names),
        "test_split_name": benchmark.test_split_name,
        "train_includes_eval_split": benchmark.train_includes_eval_split,
        "search_samples": len(partition.texts),
        "official_test_samples": len(benchmark.official_test_texts),
        **validation_partition_protocol(benchmark),
    }


__all__ = [
    "CONSOLE_LOG_LEVEL",
    "DEFAULT_SEED",
    "TextClassificationEncoderExperimentProtocol",
    "AG_NEWS_EVALUATION_TIMEOUT_S",
    "AG_NEWS_SEARCH_TIMEOUT_S",
    "EVALUATION_MEMORY_LIMIT_BYTES",
    "EVALUATION_MODE",
    "GLM_5P3_FLASH_MODEL",
    "NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL",
    "HEURISTIC_HYPERPRIORS_RUN_CONFIG",
    "HIERARCHICAL_HYPERPRIORS_RUN_CONFIG",
    "IMDB_EVALUATION_TIMEOUT_S",
    "IMDB_SEARCH_TIMEOUT_S",
    "LIAR_EVALUATION_TIMEOUT_S",
    "LIAR_SEARCH_TIMEOUT_S",
    "LLM_HYPERPRIORS_RUN_CONFIG",
    "LLM_MAX_RETRIES",
    "LLM_TIMEOUT_S",
    "MAX_GENERATIONS",
    "MODEL_PROBABILITIES_ARTIFACTS_DIRNAME",
    "OBJECTIVES",
    "OBSERVABILITY",
    "OBSERVABLES",
    "OFFICIAL_TEST_TOP_K",
    "POPULATION_SIZE",
    "SST2_EVALUATION_TIMEOUT_S",
    "SST2_SEARCH_TIMEOUT_S",
    "STRATIFY",
    "TEST_SIZE",
    "build_llm_run_config",
    "build_text_classification_encoder_base_model_space",
    "build_text_classification_encoder_finetune_search_space",
    "resolve_text_classification_encoder_protocol",
    "run_text_classification_encoder_finetune_experiment",
]
