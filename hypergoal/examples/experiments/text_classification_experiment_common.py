"""Shared utilities for reproducible local zip-backed text-classification experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from hypergoal.api import RunHyperpriorsConfig, RunLLMConfig

from ..text_classification_data import TextClassificationBenchmarkDataset
from ..text_classification_search_sklearn_nltk_common import (
    TEXT_CLASSIFICATION_EVALUATION_MEMORY_LIMIT_BYTES,
    run_text_classification_search_example,
)
from .imdb_experiment_common import (
    GPT_OSS_120B_MODEL,
    MAIN_ADVISOR_MODEL,
    advisor_decoding,
    CONSOLE_LOG_LEVEL,
    DEFAULT_SEED,
    EVALUATION_MODE,
    GLM_5P3_FLASH_MODEL,
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    GPT_OSS_20B_MODEL,
    HEURISTIC_HYPERPRIORS_RUN_CONFIG,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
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
    RULES_HYPERPRIORS_RUN_CONFIG,
    RULES_ONLINE_HYPERPRIORS_RUN_CONFIG,
    SEARCH_TIMEOUT_S,
    STRATIFY,
    TEST_SIZE,
    EVALUATION_TIMEOUT_S,
)

EVALUATION_MEMORY_LIMIT_BYTES = TEXT_CLASSIFICATION_EVALUATION_MEMORY_LIMIT_BYTES


@dataclass(frozen=True, slots=True)
class _DatasetExperimentProtocol:
    evaluation_timeout_s: float
    official_test_top_k: int = OFFICIAL_TEST_TOP_K


LIAR_EVALUATION_TIMEOUT_S = EVALUATION_TIMEOUT_S
SST2_EVALUATION_TIMEOUT_S = 1_800.0
# SST-2 selects the final pipeline on its official validation partition, so only
# that single best pipeline is evaluated on the official test split.
SST2_OFFICIAL_TEST_TOP_K = 1
AG_NEWS_EVALUATION_TIMEOUT_S = 1_800.0
TREC6_EVALUATION_TIMEOUT_S = EVALUATION_TIMEOUT_S
OLID_EVALUATION_TIMEOUT_S = EVALUATION_TIMEOUT_S
TWENTY_NEWSGROUPS_EVALUATION_TIMEOUT_S = 1_800.0

_DATASET_PROTOCOLS: dict[str, _DatasetExperimentProtocol] = {
    "liar": _DatasetExperimentProtocol(evaluation_timeout_s=LIAR_EVALUATION_TIMEOUT_S),
    "sst2": _DatasetExperimentProtocol(
        evaluation_timeout_s=SST2_EVALUATION_TIMEOUT_S,
        official_test_top_k=SST2_OFFICIAL_TEST_TOP_K,
    ),
    "ag-news": _DatasetExperimentProtocol(
        evaluation_timeout_s=AG_NEWS_EVALUATION_TIMEOUT_S
    ),
    "trec-6": _DatasetExperimentProtocol(
        evaluation_timeout_s=TREC6_EVALUATION_TIMEOUT_S
    ),
    "olid": _DatasetExperimentProtocol(evaluation_timeout_s=OLID_EVALUATION_TIMEOUT_S),
    "twenty-newsgroups": _DatasetExperimentProtocol(
        evaluation_timeout_s=TWENTY_NEWSGROUPS_EVALUATION_TIMEOUT_S
    ),
}


def _resolve_dataset_protocol(dataset_name: str) -> _DatasetExperimentProtocol:
    try:
        return _DATASET_PROTOCOLS[dataset_name]
    except KeyError as exc:
        raise ValueError(
            "Unsupported text-classification experiment dataset " f"{dataset_name!r}."
        ) from exc


def resolve_official_test_top_k(dataset_name: str) -> int:
    """Return the canonical official-test top_k for one classical dataset suite.

    Datasets without a text-classification protocol entry (IMDb) use the shared
    `OFFICIAL_TEST_TOP_K`.
    """

    protocol = _DATASET_PROTOCOLS.get(dataset_name)
    return OFFICIAL_TEST_TOP_K if protocol is None else protocol.official_test_top_k


def build_llm_run_config(
    *, dataset_description: str, model: str = MAIN_ADVISOR_MODEL
) -> RunLLMConfig:
    """Return the standard long-run LLM config for one dataset family.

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


def run_text_classification_train_only_experiment(
    *,
    example_name: str,
    dataset_name: str,
    dataset_description: str,
    load_dataset: Callable[[], TextClassificationBenchmarkDataset],
    run_id: str,
    seed: int,
    hyperpriors: RunHyperpriorsConfig,
    llm: RunLLMConfig | None = None,
    epsilon_greed: float,
) -> dict[str, object]:
    """Run one regular experiment variant for a local text dataset."""

    protocol = _resolve_dataset_protocol(dataset_name)

    return run_text_classification_search_example(
        example_name=example_name,
        dataset_name=dataset_name,
        dataset_description=dataset_description,
        load_dataset=load_dataset,
        run_id=run_id,
        seed=seed,
        search_timeout_s=SEARCH_TIMEOUT_S,
        evaluation_timeout_s=protocol.evaluation_timeout_s,
        evaluation_memory_limit_bytes=EVALUATION_MEMORY_LIMIT_BYTES,
        max_generations=MAX_GENERATIONS,
        population_size=POPULATION_SIZE,
        evaluation_mode=EVALUATION_MODE,
        test_size=TEST_SIZE,
        stratify=STRATIFY,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        official_test_top_k=protocol.official_test_top_k,
        console_log_level=CONSOLE_LOG_LEVEL,
        observability=OBSERVABILITY,
        model_probabilities_artifacts_dirname=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME,
        epsilon_greed=epsilon_greed,
        hyperpriors=hyperpriors,
        llm=llm,
    )


__all__ = [
    "CONSOLE_LOG_LEVEL",
    "DEFAULT_SEED",
    "EVALUATION_MEMORY_LIMIT_BYTES",
    "EVALUATION_MODE",
    "EVALUATION_TIMEOUT_S",
    "GLM_5P3_FLASH_MODEL",
    "NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL",
    "GPT_OSS_20B_MODEL",
    "LIAR_EVALUATION_TIMEOUT_S",
    "SST2_EVALUATION_TIMEOUT_S",
    "SST2_OFFICIAL_TEST_TOP_K",
    "AG_NEWS_EVALUATION_TIMEOUT_S",
    "TREC6_EVALUATION_TIMEOUT_S",
    "OLID_EVALUATION_TIMEOUT_S",
    "TWENTY_NEWSGROUPS_EVALUATION_TIMEOUT_S",
    "HEURISTIC_HYPERPRIORS_RUN_CONFIG",
    "HIERARCHICAL_HYPERPRIORS_RUN_CONFIG",
    "LLM_HYPERPRIORS_RUN_CONFIG",
    "MAX_GENERATIONS",
    "MODEL_PROBABILITIES_ARTIFACTS_DIRNAME",
    "OBJECTIVES",
    "OBSERVABILITY",
    "OBSERVABLES",
    "OFFICIAL_TEST_TOP_K",
    "POPULATION_SIZE",
    "RULES_HYPERPRIORS_RUN_CONFIG",
    "RULES_ONLINE_HYPERPRIORS_RUN_CONFIG",
    "SEARCH_TIMEOUT_S",
    "STRATIFY",
    "TEST_SIZE",
    "build_llm_run_config",
    "resolve_official_test_top_k",
    "run_text_classification_train_only_experiment",
]
