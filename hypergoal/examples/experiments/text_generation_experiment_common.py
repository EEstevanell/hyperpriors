"""Shared orchestration for finetune-only text-generation benchmark experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import importlib
import os
import random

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
from hypergoal.metrics import MetricResolver
from hypergoal.observability import ModelProbabilitiesArtifactObserver
from hypergoal.types import GeneratedText, Prompt, Seq

from ..benchmark_artifacts import (
    build_benchmark_summary_payload,
    canonical_benchmark_artifact_paths,
    write_completed_benchmark_artifacts,
    write_official_test_progress,
)
from ..example_utils import extract_search_status, select_best_result
from ..imdb_benchmark import OfficialTestEvaluation, rank_official_test_rows
from ..movie_reviews_data import configure_example_runtime
from ..text_generation_data import TextGenerationBenchmarkDataset
from ..transformers_search_surface import (
    register_transformers_finetune_wrappers,
    resolve_transformers_search_surface,
)
from .imdb_experiment_common import (
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    GPT_OSS_120B_MODEL,
    MAIN_ADVISOR_MODEL,
    advisor_decoding,
)

DEFAULT_SEED = 42
SEARCH_TIMEOUT_S = 72_000.0
MAX_GENERATIONS = 8
POPULATION_SIZE = 4
OFFICIAL_TEST_TOP_K = 1
EVALUATION_MODE = "holdout"
TEST_SIZE = 0.2
SUBSET_SEED = 0
# 120s proved too tight for reasoning-model assessment prompts under provider
# congestion.
LLM_TIMEOUT_S = 300.0
LLM_MAX_RETRIES = 4

CONSOLE_LOG_LEVEL = "INFO"
OBSERVABILITY = {
    "telemetry": {"mode": "basic"},
    "model_updates": {
        "capture_level": "full",
        "summary_level": "basic",
        "export_to_telemetry": True,
    },
}
MODEL_PROBABILITIES_ARTIFACTS_DIRNAME = "model_probabilities_raw"

NO_HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(enabled=False)
HEURISTIC_HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="single_chunk",
    backend="heuristic",
    # Same reach and budgets as the hierarchical arm: the untruncated action
    # surface (its full-surface target cap) and 8 algorithm + 16 parameter
    # actions per generation.
    context_max_targets=4096,
    context_max_actions=24,
    max_algorithm_actions=8,
    max_parameter_actions=16,
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=False,
)
LLM_HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="single_chunk",
    backend="llm",
    context_max_targets=512,
    context_max_actions=48,
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=True,
    audit_capture_llm_prompt_text=True,
)
HIERARCHICAL_HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="hierarchical",
    backend="llm",
    max_algorithm_actions=8,
    max_parameter_actions=16,
    max_focused_clusters=2,
    max_rendered_parameters=32,
    max_rendered_traces=64,
    memory_enabled=True,
    hyperprior_memory_size=5,
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=True,
    audit_capture_llm_prompt_text=True,
)


@dataclass(frozen=True, slots=True)
class TextGenerationExperimentProtocol:
    """Dataset-specific settings for one benchmark experiment family."""

    dataset_name: str
    objectives: tuple[str, ...]
    observables: tuple[str, ...]
    search_pool_cap: int
    official_test_cap: int
    evaluation_timeout_s: float


_PROTOCOLS: dict[str, TextGenerationExperimentProtocol] = {
    "cnn-dailymail": TextGenerationExperimentProtocol(
        dataset_name="cnn-dailymail",
        objectives=("rouge_lsum_f1",),
        observables=("rouge1_f1", "rouge2_f1", "sacrebleu"),
        search_pool_cap=1_024,
        official_test_cap=256,
        evaluation_timeout_s=3_600.0,
    ),
    "xsum": TextGenerationExperimentProtocol(
        dataset_name="xsum",
        objectives=("rouge_lsum_f1",),
        observables=("rouge1_f1", "rouge2_f1", "sacrebleu"),
        search_pool_cap=1_024,
        official_test_cap=256,
        evaluation_timeout_s=5_400.0,
    ),
    "e2e-nlg": TextGenerationExperimentProtocol(
        dataset_name="e2e-nlg",
        objectives=("sacrebleu",),
        observables=("rouge1_f1", "rouge2_f1", "rouge_lsum_f1"),
        search_pool_cap=2_048,
        official_test_cap=512,
        evaluation_timeout_s=2_700.0,
    ),
    "squad-v2": TextGenerationExperimentProtocol(
        dataset_name="squad-v2",
        objectives=("squad_token_f1",),
        observables=("squad_exact_match",),
        search_pool_cap=2_048,
        official_test_cap=512,
        evaluation_timeout_s=3_600.0,
    ),
}


def resolve_text_generation_protocol(
    protocol_name: str,
) -> TextGenerationExperimentProtocol:
    """Return the configured protocol for one text-generation benchmark family."""

    try:
        return _PROTOCOLS[protocol_name]
    except KeyError as exc:
        raise ValueError(
            "Unsupported text-generation experiment protocol " f"{protocol_name!r}."
        ) from exc


def build_llm_run_config(
    *, dataset_description: str, model: str = MAIN_ADVISOR_MODEL
) -> RunLLMConfig:
    """Return the standard LLM config for one text-generation benchmark family.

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


def build_text_generation_finetune_search_space() -> SearchSpace:
    """Return the finetune-only, non-heavy generation search-space filter."""

    return SearchSpace(
        include_tags=["finetune"],
        exclude_tags=["heavy", "encoder-classifier"],
    )


def build_canonical_text_generation_finetune_search_space() -> SearchSpace:
    """Return the canonical text-generation search-space filter."""

    return SearchSpace(
        include_tags=["finetune"],
        exclude_tags=["encoder-classifier"],
    )


def build_text_generation_base_model_space() -> SearchSpace:
    """Return the semantic base-model selector for generation finetuning."""

    return SearchSpace(
        include_tags=["generation-base-model"],
        exclude_tags=["finetune"],
    )


def register_text_generation_finetune_wrappers() -> dict[str, object]:
    """Register finetune wrappers with clear operator-facing dependency errors."""

    return register_transformers_finetune_wrappers()


def preflight_text_generation_finetune_runtime(
    *,
    importer: Callable[[str], object] = importlib.import_module,
) -> dict[str, str | None]:
    """Report cache paths and fail early when finetune dependencies are missing."""

    cache_env = {
        "HF_HOME": os.environ.get("HF_HOME"),
        "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
        "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE"),
        "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE"),
    }
    cache_text = ", ".join(
        f"{name}={value if value else '<unset>'}"
        for name, value in sorted(cache_env.items())
    )
    print(f"HyperGOAL text-generation finetune runtime cache paths: {cache_text}")

    try:
        deps_module = importer("hypergoal_transformers._deps")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing transformers contrib. Install it with "
            "`pip install -e ./hypergoal_transformers[finetune]` from the "
            "repository root or use the HyperGOAL conda environment."
        ) from exc
    require_finetune_dependencies = getattr(
        deps_module,
        "require_finetune_dependencies",
        None,
    )
    if not callable(require_finetune_dependencies):
        raise ImportError(
            "hypergoal_transformers is installed but does not expose "
            "`require_finetune_dependencies`; reinstall with "
            "`pip install -e ./hypergoal_transformers[finetune]`."
        )
    try:
        require_finetune_dependencies(importer=importer)
    except ImportError as exc:
        raise ImportError(
            "Text-generation finetune experiments require transformers finetune "
            "dependencies. Install with "
            "`pip install -e ./hypergoal_transformers[finetune]`."
        ) from exc

    return cache_env


def cap_text_generation_benchmark(
    dataset: TextGenerationBenchmarkDataset,
    *,
    search_pool_cap: int,
    official_test_cap: int,
) -> TextGenerationBenchmarkDataset:
    """Return a deterministic capped benchmark view for practical AutoML runs."""

    _validate_benchmark_dataset(dataset)
    if search_pool_cap <= 0:
        raise ValueError("search_pool_cap must be >= 1.")
    if official_test_cap <= 0:
        raise ValueError("official_test_cap must be >= 1.")

    (
        search_prompts,
        search_targets,
        search_reference_sets,
    ) = _cap_split(
        prompts=dataset.search_prompts,
        targets=dataset.search_targets,
        reference_sets=dataset.search_reference_sets,
        cap=search_pool_cap,
    )
    (
        official_test_prompts,
        official_test_targets,
        official_test_reference_sets,
    ) = _cap_split(
        prompts=dataset.official_test_prompts,
        targets=dataset.official_test_targets,
        reference_sets=dataset.official_test_reference_sets,
        cap=official_test_cap,
    )

    return TextGenerationBenchmarkDataset(
        search_prompts=search_prompts,
        search_targets=search_targets,
        search_reference_sets=search_reference_sets,
        official_test_prompts=official_test_prompts,
        official_test_targets=official_test_targets,
        official_test_reference_sets=official_test_reference_sets,
        train_split_names=dataset.train_split_names,
        test_split_name=dataset.test_split_name,
        task_kind=dataset.task_kind,
    )


def evaluate_generation_top_k_on_official_test(
    *,
    run: object,
    search_prompts: Sequence[str],
    search_targets: Sequence[str],
    official_test_prompts: Sequence[str],
    official_test_reference_sets: Sequence[tuple[str, ...]],
    objective_names: Sequence[str],
    metric_names: Sequence[str],
    top_k: int = 3,
    on_row_evaluated: (
        Callable[[OfficialTestEvaluation, list[OfficialTestEvaluation]], None] | None
    ) = None,
) -> list[OfficialTestEvaluation]:
    """Refit generation candidates and score predictions against reference sets."""

    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1 (got {top_k}).")
    if not metric_names:
        raise ValueError(
            "At least one metric name is required for official-test scoring."
        )
    if not objective_names:
        raise ValueError(
            "At least one objective metric is required for official-test ranking."
        )
    if len(official_test_prompts) != len(official_test_reference_sets):
        raise ValueError(
            "Official-test prompts and reference sets must have equal length."
        )

    rows: list[OfficialTestEvaluation] = []
    for candidate in run.top_k(top_k):
        official_metrics = score_generation_candidate_on_official_test(
            candidate=candidate,
            search_prompts=search_prompts,
            search_targets=search_targets,
            official_test_prompts=official_test_prompts,
            official_test_reference_sets=official_test_reference_sets,
            metric_names=metric_names,
        )
        rows.append(
            OfficialTestEvaluation(
                pipeline_hash=candidate.pipeline_hash,
                pipeline_repr=candidate.pipeline_repr,
                generation=int(candidate.generation),
                source=str(candidate.source),
                evaluation_id=candidate.evaluation_id,
                search_validation_fitness=tuple(
                    float(value) for value in candidate.fitness
                ),
                official_test_metrics=official_metrics,
            )
        )
        ranked_rows = rank_official_test_rows(
            rows=list(rows),
            objective_names=list(objective_names),
        )
        if on_row_evaluated is not None:
            on_row_evaluated(rows[-1], list(ranked_rows))

    return rank_official_test_rows(rows=rows, objective_names=list(objective_names))


def score_generation_candidate_on_official_test(
    *,
    candidate: object,
    search_prompts: Sequence[str],
    search_targets: Sequence[str],
    official_test_prompts: Sequence[str],
    official_test_reference_sets: Sequence[tuple[str, ...]],
    metric_names: Sequence[str],
) -> dict[str, float]:
    """Refit one generation candidate and compute metrics from predictions."""

    trained = candidate.refit(X=list(search_prompts), y=list(search_targets))
    predictions = trained.predict(X=list(official_test_prompts))
    prediction_list = [str(value) for value in list(predictions)]
    reference_sets = [
        tuple(str(ref) for ref in refs) for refs in official_test_reference_sets
    ]
    if len(prediction_list) != len(reference_sets):
        raise ValueError(
            "Generation official-test predictions and reference sets have different "
            f"lengths: predictions={len(prediction_list)}, references={len(reference_sets)}."
        )

    resolver = MetricResolver()
    metrics: dict[str, float] = {}
    for metric_name in metric_names:
        spec = resolver.resolve(str(metric_name))
        metric_fn = spec.resolve()
        metrics[spec.name] = float(
            metric_fn(y_ref=reference_sets, y_pred=prediction_list)
        )
    return metrics


def run_text_generation_finetune_experiment(
    *,
    example_name: str,
    protocol_name: str,
    dataset_description: str,
    load_dataset: Callable[[], TextGenerationBenchmarkDataset],
    run_id: str,
    seed: int,
    hyperpriors: RunHyperpriorsConfig | None = None,
    llm: RunLLMConfig | None = None,
    canonical_search_space: bool = False,
) -> dict[str, object]:
    """Run one text-generation benchmark search over finetune wrappers only."""

    configure_example_runtime()
    preflight_text_generation_finetune_runtime()
    contrib_provenance = register_text_generation_finetune_wrappers()

    protocol = resolve_text_generation_protocol(protocol_name)
    loaded_benchmark = load_dataset()
    _validate_benchmark_dataset(loaded_benchmark)
    benchmark = (
        loaded_benchmark
        if _uses_full_generation_benchmark(protocol_name)
        else cap_text_generation_benchmark(
            loaded_benchmark,
            search_pool_cap=protocol.search_pool_cap,
            official_test_cap=protocol.official_test_cap,
        )
    )

    search_prompts = benchmark.search_prompts
    search_targets = benchmark.search_targets
    official_test_prompts = benchmark.official_test_prompts
    official_test_reference_sets = benchmark.official_test_reference_sets
    if not search_prompts or not search_targets:
        raise ValueError(
            "Text-generation benchmark loader returned an empty search set."
        )
    if not official_test_prompts or not official_test_reference_sets:
        raise ValueError(
            "Text-generation benchmark loader returned an empty official test set."
        )

    automl = AutoML(input_types=[Seq[Prompt]], output_type=Seq[GeneratedText])
    search_space = (
        build_canonical_text_generation_finetune_search_space()
        if canonical_search_space
        else build_text_generation_finetune_search_space()
    )
    surface = resolve_transformers_search_surface(
        search_space=search_space,
        base_model_space=build_text_generation_base_model_space(),
        selector_tags={
            "wrapper_include_tags": ["finetune"],
            "wrapper_exclude_tags": (
                ["encoder-classifier"]
                if canonical_search_space
                else ["encoder-classifier", "heavy"]
            ),
            "base_model_include_tags": ["generation-base-model"],
            "base_model_exclude_tags": ["finetune"],
        },
        contrib_provenance=contrib_provenance,
    )
    observer = ModelProbabilitiesArtifactObserver(
        dir_name=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
    )
    resolved_hyperpriors = (
        hyperpriors if hyperpriors is not None else NO_HYPERPRIORS_RUN_CONFIG
    )
    resolved_llm = llm if llm is not None else RunLLMConfig()
    run = automl.fit(
        search_prompts,
        search_targets,
        objectives=list(protocol.objectives),
        observables=list(protocol.observables),
        run=RunConfig(
            io=RunIOConfig(run_id=run_id, delete_existing=True),
            search=RunSearchConfig(
                search_space=surface.search_space,
                max_generations=MAX_GENERATIONS,
                search_timeout_s=SEARCH_TIMEOUT_S,
                population_size=POPULATION_SIZE,
                random_state=seed,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode=EVALUATION_MODE,
                test_size=TEST_SIZE,
                evaluation_timeout_s=protocol.evaluation_timeout_s,
            ),
            logging=RunLoggingConfig(console_log_level=CONSOLE_LOG_LEVEL),
            observability=OBSERVABILITY,
            observers=[observer],
            hyperpriors=resolved_hyperpriors,
            llm=resolved_llm,
        ),
    )

    best = select_best_result(run.results, run_root=run.run_root)
    metric_names = list(dict.fromkeys([*protocol.objectives, *protocol.observables]))
    dataset_protocol = _dataset_protocol_payload(
        benchmark=benchmark,
        dataset_description=dataset_description,
        protocol=protocol,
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
        official_test_rows = evaluate_generation_top_k_on_official_test(
            run=run,
            search_prompts=search_prompts,
            search_targets=search_targets,
            official_test_prompts=official_test_prompts,
            official_test_reference_sets=official_test_reference_sets,
            objective_names=list(protocol.objectives),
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
            search_timeout_s=SEARCH_TIMEOUT_S,
            evaluation_timeout_s=protocol.evaluation_timeout_s,
            evaluation_memory_limit_bytes=None,
            console_log_level=CONSOLE_LOG_LEVEL,
            search_log_mode=run.run_config_metadata["logging"]["search_log_mode"],
            observability=OBSERVABILITY,
            model_probabilities_artifacts_dir=(
                run.artifacts_root / MODEL_PROBABILITIES_ARTIFACTS_DIRNAME
            ),
            objectives=list(protocol.objectives),
            observables=list(protocol.observables),
            evaluation_mode=EVALUATION_MODE,
            n_folds=None,
            test_size=TEST_SIZE,
            stratify=None,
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


def _uses_full_generation_benchmark(protocol_name: str) -> bool:
    return protocol_name in {"xsum", "squad-v2"}


def _dataset_protocol_payload(
    *,
    benchmark: TextGenerationBenchmarkDataset,
    dataset_description: str,
    protocol: TextGenerationExperimentProtocol,
) -> dict[str, object]:
    return {
        "benchmark_mode": "official_test_withheld",
        "dataset_name": protocol.dataset_name,
        "dataset_description": dataset_description,
        "task_kind": benchmark.task_kind,
        "train_split_names": list(benchmark.train_split_names),
        "test_split_name": benchmark.test_split_name,
        "search_pool_cap": (
            None
            if _uses_full_generation_benchmark(protocol.dataset_name)
            else protocol.search_pool_cap
        ),
        "official_test_cap": (
            None
            if _uses_full_generation_benchmark(protocol.dataset_name)
            else protocol.official_test_cap
        ),
        "search_samples": len(benchmark.search_prompts),
        "official_test_samples": len(benchmark.official_test_prompts),
    }


def _validate_benchmark_dataset(dataset: TextGenerationBenchmarkDataset) -> None:
    _validate_split_lengths(
        prompts=dataset.search_prompts,
        targets=dataset.search_targets,
        reference_sets=dataset.search_reference_sets,
        split_name="search",
    )
    _validate_split_lengths(
        prompts=dataset.official_test_prompts,
        targets=dataset.official_test_targets,
        reference_sets=dataset.official_test_reference_sets,
        split_name="official_test",
    )


def _validate_split_lengths(
    *,
    prompts: Sequence[str],
    targets: Sequence[str],
    reference_sets: Sequence[tuple[str, ...]],
    split_name: str,
) -> None:
    if len(prompts) != len(targets) or len(prompts) != len(reference_sets):
        raise ValueError(
            "Text-generation benchmark split "
            f"{split_name!r} has mismatched prompt/target/reference lengths."
        )
    if not prompts:
        raise ValueError(f"Text-generation benchmark split {split_name!r} is empty.")


def _cap_split(
    *,
    prompts: Sequence[str],
    targets: Sequence[str],
    reference_sets: Sequence[tuple[str, ...]],
    cap: int,
) -> tuple[list[str], list[str], list[tuple[str, ...]]]:
    if cap >= len(prompts):
        return list(prompts), list(targets), list(reference_sets)

    rng = random.Random(SUBSET_SEED)
    selected_indices = set(rng.sample(range(len(prompts)), k=cap))
    kept_indices = [index for index in range(len(prompts)) if index in selected_indices]
    return (
        [prompts[index] for index in kept_indices],
        [targets[index] for index in kept_indices],
        [reference_sets[index] for index in kept_indices],
    )


__all__ = [
    "CONSOLE_LOG_LEVEL",
    "DEFAULT_SEED",
    "EVALUATION_MODE",
    "HEURISTIC_HYPERPRIORS_RUN_CONFIG",
    "HIERARCHICAL_HYPERPRIORS_RUN_CONFIG",
    "LLM_HYPERPRIORS_RUN_CONFIG",
    "LLM_MAX_RETRIES",
    "LLM_TIMEOUT_S",
    "MAX_GENERATIONS",
    "MODEL_PROBABILITIES_ARTIFACTS_DIRNAME",
    "NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL",
    "NO_HYPERPRIORS_RUN_CONFIG",
    "OBSERVABILITY",
    "OFFICIAL_TEST_TOP_K",
    "POPULATION_SIZE",
    "SEARCH_TIMEOUT_S",
    "SUBSET_SEED",
    "TEST_SIZE",
    "TextGenerationExperimentProtocol",
    "build_canonical_text_generation_finetune_search_space",
    "build_text_generation_base_model_space",
    "build_llm_run_config",
    "build_text_generation_finetune_search_space",
    "cap_text_generation_benchmark",
    "evaluate_generation_top_k_on_official_test",
    "preflight_text_generation_finetune_runtime",
    "register_text_generation_finetune_wrappers",
    "resolve_text_generation_protocol",
    "run_text_generation_finetune_experiment",
    "score_generation_candidate_on_official_test",
]
