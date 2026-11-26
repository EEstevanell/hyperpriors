"""Shared orchestration for dilution text-classification experiments.

The dilution surface is the combined surface (sklearn + nltk + encoder-classifier
finetune) augmented with the 36 *precomposed classical* wrappers shipped in
``hypergoal_sklearn._precomposed``. Each precomposed wrapper is a
single-decision peer of the encoder-finetune branch at the grammar root, so the
classical pipeline content is reachable both through the existing compositional
chain (vectorizer + classifier, two decisions) and through topologically flat
single-decision twins.

Reuses the protocol, budgets and run configuration of the combined experiments. The
only differences are the ``precomposed-classical`` tag in the search space and two
extra inventory keys.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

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
from .text_classification_combined_experiment_common import (
    CONSOLE_LOG_LEVEL,
    DEFAULT_SEED,
    AG_NEWS_EVALUATION_TIMEOUT_S,
    AG_NEWS_SEARCH_TIMEOUT_S,
    EVALUATION_MEMORY_LIMIT_BYTES,
    EVALUATION_MODE,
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
    build_llm_run_config,
    build_text_classification_classical_search_space,
    build_text_classification_combined_search_space,
    register_classical_text_wrappers,
    register_text_classification_combined_contribs,
    resolve_text_classification_combined_search_inventory,
    _serialize_inventory,
)
from .text_classification_encoder_finetune_experiment_common import (
    resolve_text_classification_encoder_protocol,
)

_TEXT_GENERATION_EXCLUDE_TAGS = ["text-generation", "text-generation-conditional"]
_PRECOMPOSED_CLASSICAL_TAG = "precomposed-classical"


def build_text_classification_dilution_search_space() -> SearchSpace:
    """Return the combined surface augmented with precomposed-classical wrappers."""

    return SearchSpace(
        include_tags=[
            "sklearn",
            "nltk",
            "encoder-classifier",
            "finetune",
            _PRECOMPOSED_CLASSICAL_TAG,
        ],
        exclude_tags=_TEXT_GENERATION_EXCLUDE_TAGS,
    )


def build_text_classification_precomposed_classical_search_space() -> SearchSpace:
    """Return the precomposed-classical-only selector used for inventory resolution."""

    return SearchSpace(
        include_tags=[_PRECOMPOSED_CLASSICAL_TAG],
        exclude_tags=_TEXT_GENERATION_EXCLUDE_TAGS,
    )


def register_text_classification_dilution_contribs() -> dict[str, object]:
    """Register classical + encoder-finetune + precomposed-classical wrappers.

    The combined contrib registration handles sklearn, nltk, and transformers
    finetune. This function adds the precomposed-classical wrappers by importing
    ``hypergoal_sklearn._precomposed`` (which triggers registration as a side
    effect of import). The returned provenance dict mirrors combined's structure
    with one extra ``precomposed_classical`` key.
    """

    from hypergoal_sklearn._precomposed import register_precomposed_classical_wrappers

    combined_provenance = register_text_classification_combined_contribs()
    return {
        **combined_provenance,
        "precomposed_classical": register_precomposed_classical_wrappers(),
    }


def resolve_text_classification_dilution_search_inventory(
    *,
    search_space: SearchSpace,
    contrib_provenance: Mapping[str, object],
    registry: Mapping[str, AlgorithmEntry] | None = None,
) -> dict[str, object]:
    """Resolve the dilution search space and serialize the inventory payload.

    Returns the combined inventory payload (combined, classical, finetune
    wrappers, finetune base models, selector_tags, contrib_provenance) **plus**
    two new keys describing the precomposed-classical surface:

    - ``precomposed_classical_selection``: metadata dict from
      ``SearchSpace.resolve`` for the precomposed-only space.
    - ``precomposed_classical_inventory``: list of serialized algorithm entries
      tagged ``precomposed-classical``.

    Fails explicitly if any of the precomposed-classical / classical /
    finetune-wrapper / encoder-finetune surfaces resolves to zero algorithms.
    """

    registry_map = dict(get_registry() if registry is None else registry)

    base_inventory = resolve_text_classification_combined_search_inventory(
        search_space=search_space,
        contrib_provenance=contrib_provenance,
        registry=registry_map,
    )

    precomposed_space = build_text_classification_precomposed_classical_search_space()
    precomposed_algorithms, precomposed_metadata = precomposed_space.resolve(
        registry=registry_map
    )
    if not precomposed_algorithms:
        raise ValueError(
            "Dilution text-classification search space resolved no "
            "precomposed-classical algorithms. Ensure "
            "hypergoal_sklearn._precomposed has been imported (e.g. via "
            "register_text_classification_dilution_contribs)."
        )

    payload: dict[str, object] = dict(base_inventory)
    payload["precomposed_classical_selection"] = precomposed_metadata
    payload["precomposed_classical_inventory"] = _serialize_inventory(
        registry_map=registry_map,
        algorithms=precomposed_algorithms,
    )
    selector_tags = dict(base_inventory["selector_tags"])
    selector_tags["dilution_include_tags"] = [
        "sklearn",
        "nltk",
        "encoder-classifier",
        "finetune",
        _PRECOMPOSED_CLASSICAL_TAG,
    ]
    selector_tags["precomposed_classical_include_tags"] = [_PRECOMPOSED_CLASSICAL_TAG]
    selector_tags["precomposed_classical_exclude_tags"] = list(
        _TEXT_GENERATION_EXCLUDE_TAGS
    )
    payload["selector_tags"] = selector_tags
    payload["contrib_provenance"] = dict(contrib_provenance)
    return payload


def run_text_classification_dilution_experiment(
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
    """Run one dilution-surface text-classification experiment.

    Mirrors ``run_text_classification_combined_experiment`` exactly, swapping
    the search space and inventory resolver for their dilution counterparts so
    the 36 precomposed-classical wrappers are visible to the optimizer and to
    the LLM/hierarchical prompt builders.
    """

    configure_example_runtime()
    protocol = resolve_text_classification_encoder_protocol(dataset_name)
    contrib_provenance = register_text_classification_dilution_contribs()
    search_space = build_text_classification_dilution_search_space()
    search_space_inventory = resolve_text_classification_dilution_search_inventory(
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


__all__ = [
    "CONSOLE_LOG_LEVEL",
    "DEFAULT_SEED",
    "AG_NEWS_EVALUATION_TIMEOUT_S",
    "AG_NEWS_SEARCH_TIMEOUT_S",
    "EVALUATION_MEMORY_LIMIT_BYTES",
    "EVALUATION_MODE",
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
    "build_text_classification_dilution_search_space",
    "build_text_classification_precomposed_classical_search_space",
    "register_classical_text_wrappers",
    "register_text_classification_combined_contribs",
    "register_text_classification_dilution_contribs",
    "resolve_text_classification_combined_search_inventory",
    "resolve_text_classification_dilution_search_inventory",
    "resolve_text_classification_encoder_protocol",
    "run_text_classification_dilution_experiment",
]
