"""Shared utilities for reproducible IMDb benchmark experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hypergoal.api import RunHyperpriorsConfig, RunLLMConfig

from ..imdb_data import (
    IMDB_SENTIMENT_DATASET_DESCRIPTION,
    IMDbBenchmarkDataset,
    load_imdb_full,
)
from ..imdb_search_sklearn_nltk_common import (
    IMDB_EVALUATION_MEMORY_LIMIT_BYTES,
    run_imdb_search_example,
)

DEFAULT_SEED = 42

SEARCH_TIMEOUT_S = 21_600.0
EVALUATION_TIMEOUT_S = 900.0
EVALUATION_MEMORY_LIMIT_BYTES = IMDB_EVALUATION_MEMORY_LIMIT_BYTES
MAX_GENERATIONS = 10
POPULATION_SIZE = 20
OFFICIAL_TEST_TOP_K = 2

EVALUATION_MODE = "holdout"
TEST_SIZE = 0.2
STRATIFY = True
OBJECTIVES = ["f1_macro"]
OBSERVABLES = ["accuracy"]

CONSOLE_LOG_LEVEL = "INFO"
OBSERVABILITY = {
    "telemetry": {
        "mode": "full",
        "sinks": ["local"],
        "emit_periodic_snapshots": False,
    },
    "model_updates": {
        "capture_level": "full",
        "summary_level": "detailed",
        "export_to_telemetry": True,
    },
}

MODEL_PROBABILITIES_ARTIFACTS_DIRNAME = "model_probabilities_raw"

# 120s proved too tight for gpt-oss-20b assessment prompts under Fireworks
# congestion: requests that finally clear the rate
# limiter can take minutes to complete.
LLM_TIMEOUT_S = 300.0
LLM_MAX_RETRIES = 4

# Advisor models. GLM-5.3-Flash at low reasoning effort is the main advisor:
# every `build_llm_run_config` pins it by default, so neither the
# operator config nor `HYPERGOAL_LLM_MODEL` can swap it. The model-swap arms
# (`hierarchical-20b`, `hierarchical-glm`, `*-nemotron`) pass their model
# explicitly.
GPT_OSS_120B_MODEL = "accounts/fireworks/models/gpt-oss-120b"
GPT_OSS_20B_MODEL = "accounts/fireworks/models/gpt-oss-20b"
GLM_5P3_FLASH_MODEL = "accounts/fireworks/models/glm-5p3-flash"
NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL = (
    "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"
)
MAIN_ADVISOR_MODEL = GLM_5P3_FLASH_MODEL


@dataclass(frozen=True, slots=True)
class AdvisorDecoding:
    """Decoding overrides for one advisor model; `None` keeps the config default."""

    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None


# Models absent here decode with the config defaults (temperature 0, no output
# cap, provider-default reasoning effort). GLM-5.3-Flash reasons at maximum
# effort by default: in replays of stored advisor prompts it spent ~4.6x the
# output tokens of gpt-oss-120b per generation, while `low` used ~0.5x and was
# judged the better advisor. Nemotron-Lightning falls into repetition loops under
# greedy decoding: 50 of 51 failed stage calls in the first cohort ended
# `finish_reason=length`.
# It samples at a reasoning-model temperature, and the cap sits above its
# longest successful call (26k completion tokens) so a loop fails fast and the
# repair retry draws a fresh sample.
_ADVISOR_DECODING: dict[str, AdvisorDecoding] = {
    GLM_5P3_FLASH_MODEL: AdvisorDecoding(reasoning_effort="low"),
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL: AdvisorDecoding(
        temperature=0.6, max_output_tokens=32_768
    ),
}


def advisor_decoding(model: str | None) -> AdvisorDecoding:
    """Return the decoding overrides for `model` (none for the default model)."""

    if model is None:
        return AdvisorDecoding()
    return _ADVISOR_DECODING.get(model, AdvisorDecoding())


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


def build_llm_run_config(
    *, dataset_description: str, model: str = MAIN_ADVISOR_MODEL
) -> RunLLMConfig:
    """Return the standard long-run LLM config for one IMDb arm.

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


LLM_RUN_CONFIG = build_llm_run_config(
    dataset_description=IMDB_SENTIMENT_DATASET_DESCRIPTION
)

# The static guidance table is an experiment-supplied asset: the rules backend
# ships no data, so the experiment layer owns this path and passes it through
# `hyperpriors.rules_table_path`. Resolved against this package so the arms run
# from any working directory. The other datasets reuse it unchanged.
RULES_STATIC_TABLE_PATH = (
    Path(__file__).resolve().parent
    / "assets"
    / "negative_guidance"
    / "rules_static_components.json"
)

RULES_HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="single_chunk",
    backend="rules",
    rules_table_path=str(RULES_STATIC_TABLE_PATH),
    context_max_targets=512,
    context_max_actions=48,
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=False,
)

RULES_ONLINE_HYPERPRIORS_RUN_CONFIG = RunHyperpriorsConfig(
    enabled=True,
    strategy="single_chunk",
    backend="rules_online",
    context_max_targets=512,
    context_max_actions=48,
    audit_enabled=True,
    audit_capture_model_probabilities_raw=True,
    audit_capture_llm_io=False,
)


def load_imdb_train_only() -> IMDbBenchmarkDataset:
    """Load IMDb with train-only search data and withheld official test split."""

    dataset = load_imdb_full(include_eval_in_train=False)
    if dataset.train_split_names != ("train",):
        raise ValueError(
            "Train-only IMDb experiment requires train_split_names=('train',)."
        )
    if dataset.train_includes_eval_split:
        raise ValueError(
            "Train-only IMDb experiment cannot include eval/validation in search."
        )
    if dataset.test_split_name != "test":
        raise ValueError(
            "Train-only IMDb experiment requires official test split named 'test'."
        )
    return dataset


def run_imdb_train_only_experiment(
    *,
    example_name: str,
    run_id: str,
    seed: int,
    hyperpriors: RunHyperpriorsConfig,
    llm: RunLLMConfig | None = None,
    epsilon_greed: float,
) -> dict[str, object]:
    """Run one reproducible IMDb train-only experiment variant."""

    return run_imdb_search_example(
        example_name=example_name,
        load_dataset=load_imdb_train_only,
        run_id=run_id,
        seed=seed,
        search_timeout_s=SEARCH_TIMEOUT_S,
        evaluation_timeout_s=EVALUATION_TIMEOUT_S,
        max_generations=MAX_GENERATIONS,
        population_size=POPULATION_SIZE,
        evaluation_mode=EVALUATION_MODE,
        test_size=TEST_SIZE,
        stratify=STRATIFY,
        objectives=OBJECTIVES,
        observables=OBSERVABLES,
        official_test_top_k=OFFICIAL_TEST_TOP_K,
        console_log_level=CONSOLE_LOG_LEVEL,
        observability=OBSERVABILITY,
        model_probabilities_artifacts_dirname=MODEL_PROBABILITIES_ARTIFACTS_DIRNAME,
        epsilon_greed=epsilon_greed,
        evaluation_memory_limit_bytes=EVALUATION_MEMORY_LIMIT_BYTES,
        hyperpriors=hyperpriors,
        llm=llm,
    )


__all__ = [
    "CONSOLE_LOG_LEVEL",
    "EVALUATION_MEMORY_LIMIT_BYTES",
    "EVALUATION_MODE",
    "EVALUATION_TIMEOUT_S",
    "MAX_GENERATIONS",
    "MODEL_PROBABILITIES_ARTIFACTS_DIRNAME",
    "OBJECTIVES",
    "OBSERVABILITY",
    "OBSERVABLES",
    "OFFICIAL_TEST_TOP_K",
    "POPULATION_SIZE",
    "SEARCH_TIMEOUT_S",
    "STRATIFY",
    "TEST_SIZE",
    "DEFAULT_SEED",
    "load_imdb_train_only",
    "HEURISTIC_HYPERPRIORS_RUN_CONFIG",
    "HIERARCHICAL_HYPERPRIORS_RUN_CONFIG",
    "LLM_HYPERPRIORS_RUN_CONFIG",
    "RULES_HYPERPRIORS_RUN_CONFIG",
    "RULES_ONLINE_HYPERPRIORS_RUN_CONFIG",
    "RULES_STATIC_TABLE_PATH",
    "GLM_5P3_FLASH_MODEL",
    "GPT_OSS_120B_MODEL",
    "MAIN_ADVISOR_MODEL",
    "GPT_OSS_20B_MODEL",
    "NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL",
    "AdvisorDecoding",
    "advisor_decoding",
    "LLM_MAX_RETRIES",
    "LLM_RUN_CONFIG",
    "LLM_TIMEOUT_S",
    "build_llm_run_config",
    "run_imdb_train_only_experiment",
]
