"""Shared orchestration for combined classical + encoder-finetune experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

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
from hypergoal.core.algorithms import Algorithm
from hypergoal.core.registry import AlgorithmEntry, get_registry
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
from ..transformers_search_surface import (
    register_transformers_finetune_wrappers,
    resolve_transformers_search_surface,
)
from .imdb_experiment_common import (
    GPT_OSS_120B_MODEL,
    MAIN_ADVISOR_MODEL,
    advisor_decoding,
)
from .text_classification_encoder_finetune_experiment_common import (
    CONSOLE_LOG_LEVEL,
    DEFAULT_SEED,
    AG_NEWS_EVALUATION_TIMEOUT_S,
    AG_NEWS_SEARCH_TIMEOUT_S,
    EVALUATION_MEMORY_LIMIT_BYTES,
    EVALUATION_MODE,
    GLM_5P3_FLASH_MODEL,
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    HEURISTIC_HYPERPRIORS_RUN_CONFIG,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    IMDB_EVALUATION_TIMEOUT_S,
    IMDB_SEARCH_TIMEOUT_S,
    LIAR_EVALUATION_TIMEOUT_S,
    LIAR_SEARCH_TIMEOUT_S,
    LLM_HYPERPRIORS_RUN_CONFIG,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_S,
    MAX_GENERATIONS,
    MODEL_PROBABILITIES_ARTIFACTS_DIRNAME,
    OBJECTIVES,
    OBSERVABILITY,
    OBSERVABLES,
    OFFICIAL_TEST_TOP_K,
    POPULATION_SIZE,
    SST2_EVALUATION_TIMEOUT_S,
    SST2_SEARCH_TIMEOUT_S,
    STRATIFY,
    TEST_SIZE,
    build_text_classification_encoder_base_model_space,
    build_text_classification_encoder_finetune_search_space,
    resolve_text_classification_encoder_protocol,
)

_TEXT_GENERATION_EXCLUDE_TAGS = ["text-generation", "text-generation-conditional"]


def build_llm_run_config(
    *, dataset_description: str, model: str = MAIN_ADVISOR_MODEL
) -> RunLLMConfig:
    """Return the standard long-run LLM config for one combined family.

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


def build_text_classification_combined_search_space() -> SearchSpace:
    """Return the Combined (Classical + Finetuning) text-classification selector."""

    return SearchSpace(
        include_tags=["sklearn", "nltk", "encoder-classifier", "finetune"],
        exclude_tags=_TEXT_GENERATION_EXCLUDE_TAGS,
    )


def build_text_classification_classical_search_space() -> SearchSpace:
    """Return the classical sklearn + nltk selector used inside combined runs."""

    return SearchSpace(
        include_tags=["sklearn", "nltk"],
        exclude_tags=_TEXT_GENERATION_EXCLUDE_TAGS,
    )


def register_classical_text_wrappers() -> dict[str, object]:
    """Register sklearn and NLTK contrib wrappers by importing their packages."""

    try:
        import hypergoal_sklearn
    except ImportError as exc:
        raise ImportError(
            "Combined text-classification experiments require the sklearn contrib. "
            "Install it with `python scripts/install_contrib.py --contrib sklearn` "
            "or use `environment.contrib.sklearn.yml`."
        ) from exc

    try:
        import hypergoal_nltk
    except ImportError as exc:
        raise ImportError(
            "Combined text-classification experiments require the NLTK contrib. "
            "Install it with `python scripts/install_contrib.py --contrib nltk` "
            "or use `environment.contrib.nltk.yml`."
        ) from exc

    return {
        "sklearn": _package_provenance(
            package_name="hypergoal_sklearn",
            package_module=hypergoal_sklearn,
        ),
        "nltk": _package_provenance(
            package_name="hypergoal_nltk",
            package_module=hypergoal_nltk,
        ),
    }


def register_text_classification_combined_contribs() -> dict[str, object]:
    """Register all contrib wrappers required by the combined search surface."""

    return {
        "classical": register_classical_text_wrappers(),
        "transformers_finetune": register_transformers_finetune_wrappers(),
    }


def resolve_text_classification_combined_search_inventory(
    *,
    search_space: SearchSpace,
    contrib_provenance: Mapping[str, object],
    registry: Mapping[str, AlgorithmEntry] | None = None,
) -> dict[str, object]:
    """Resolve and serialize the combined, classical, and finetune inventories."""

    registry_map = dict(get_registry() if registry is None else registry)
    combined_algorithms, combined_metadata = search_space.resolve(registry=registry_map)
    if not combined_algorithms:
        raise ValueError(
            "Combined text-classification search space resolved no eligible algorithms."
        )

    classical_space = build_text_classification_classical_search_space()
    classical_algorithms, classical_metadata = classical_space.resolve(
        registry=registry_map
    )
    if not classical_algorithms:
        raise ValueError(
            "Combined text-classification search space resolved no classical "
            "sklearn/nltk algorithms."
        )

    finetune_wrapper_space = build_text_classification_encoder_finetune_search_space()
    finetune_base_model_space = build_text_classification_encoder_base_model_space()
    finetune_surface = resolve_transformers_search_surface(
        search_space=finetune_wrapper_space,
        base_model_space=finetune_base_model_space,
        selector_tags={
            "combined_include_tags": [
                "sklearn",
                "nltk",
                "encoder-classifier",
                "finetune",
            ],
            "combined_exclude_tags": _TEXT_GENERATION_EXCLUDE_TAGS,
            "classical_include_tags": ["sklearn", "nltk"],
            "classical_exclude_tags": _TEXT_GENERATION_EXCLUDE_TAGS,
            "wrapper_include_tags": ["encoder-classifier", "finetune"],
            "wrapper_exclude_tags": _TEXT_GENERATION_EXCLUDE_TAGS,
            "base_model_include_tags": ["classification-base-model"],
            "base_model_exclude_tags": ["finetune"],
        },
        contrib_provenance=contrib_provenance,
        registry=registry_map,
    )

    return {
        "combined_selection": combined_metadata,
        "combined_inventory": _serialize_inventory(
            registry_map=registry_map,
            algorithms=combined_algorithms,
        ),
        "classical_selection": classical_metadata,
        "classical_inventory": _serialize_inventory(
            registry_map=registry_map,
            algorithms=classical_algorithms,
        ),
        "finetune_wrapper_selection": dict(finetune_surface.search_space_metadata),
        "finetune_wrapper_inventory": list(finetune_surface.wrapper_inventory),
        "finetune_base_model_selection": dict(
            finetune_surface.base_model_space_metadata
        ),
        "finetune_base_model_inventory": list(finetune_surface.base_model_inventory),
        "selector_tags": dict(finetune_surface.selector_tags),
        "contrib_provenance": dict(contrib_provenance),
    }


def run_text_classification_combined_experiment(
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
    """Run one benchmark-clean combined text-classification experiment."""

    configure_example_runtime()
    protocol = resolve_text_classification_encoder_protocol(dataset_name)
    contrib_provenance = register_text_classification_combined_contribs()
    search_space = build_text_classification_combined_search_space()
    search_space_inventory = resolve_text_classification_combined_search_inventory(
        search_space=search_space,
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
                search_space=search_space,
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
        summary["search_space_inventory"] = search_space_inventory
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


def _package_provenance(
    *,
    package_name: str,
    package_module: object,
) -> dict[str, object]:
    payload: dict[str, object] = {"package": package_name}
    package_file = getattr(package_module, "__file__", None)
    if isinstance(package_file, str):
        payload["package_root"] = str(Path(package_file).resolve().parent)
    return payload


def _serialize_inventory(
    *,
    registry_map: Mapping[str, AlgorithmEntry],
    algorithms: Sequence[type[Algorithm]],
) -> list[dict[str, object]]:
    names_by_cls = {entry.cls: entry.name for entry in registry_map.values()}
    entries_by_name = {entry.name: entry for entry in registry_map.values()}
    serialized: list[dict[str, object]] = []
    for algorithm_cls in algorithms:
        entry_name = names_by_cls.get(algorithm_cls, algorithm_cls.__name__)
        entry = entries_by_name.get(entry_name)
        if entry is None:
            entry = AlgorithmEntry(
                cls=algorithm_cls,
                name=entry_name,
                description="",
                tags=frozenset(),
            )
        serialized.append(_serialize_algorithm_entry(entry))
    return serialized


def _serialize_algorithm_entry(entry: AlgorithmEntry) -> dict[str, object]:
    cls = entry.cls
    payload: dict[str, object] = {
        "algorithm_name": entry.name,
        "module": cls.__module__,
        "qualname": cls.__qualname__,
        "description": entry.description,
        "tags": sorted(entry.tags),
    }
    model_name = getattr(cls, "model_name", None)
    if isinstance(model_name, str) and model_name:
        payload["model_name"] = model_name
    family = getattr(cls, "family", None)
    if isinstance(family, str) and family:
        payload["family"] = family
    parameter_count = getattr(cls, "parameter_count", None)
    if isinstance(parameter_count, int):
        payload["parameter_count"] = parameter_count
    context_window = getattr(cls, "context_window", None)
    if isinstance(context_window, int):
        payload["context_window"] = context_window
    resource_modes_supported = getattr(cls, "resource_modes_supported", None)
    if resource_modes_supported is not None:
        payload["resource_modes_supported"] = [
            str(item) for item in list(resource_modes_supported)
        ]
    return payload


__all__ = [
    "CONSOLE_LOG_LEVEL",
    "DEFAULT_SEED",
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
    "build_text_classification_classical_search_space",
    "build_text_classification_combined_search_space",
    "register_classical_text_wrappers",
    "register_text_classification_combined_contribs",
    "resolve_text_classification_combined_search_inventory",
    "run_text_classification_combined_experiment",
]
