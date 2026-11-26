"""Typed run configuration for the public AutoML API.

This module defines an "options object" surface intended to replace parameter-heavy call sites
with a single `run=RunConfig(...)` argument on `AutoML.search(...)` / `AutoML.fit(...)`.

Notes:
- Fields are optional: `None` means "do not override".
- Dotted-key operator config (`hyperpriors.*`, `llm.*`) continues to be resolved by
  `hypergoal.config.resolver.resolve_config(...)`. This module only provides typed inputs and an
  internal translation to `flag_overrides`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from hypergoal.api.runtime.search_runtime_config import (
    SearchLogMode,
    SearchObservabilityConfig,
    SearchTTYPolicy,
)
from hypergoal.runtime.evaluation.stratification import StratifyMode

if TYPE_CHECKING:
    from hypergoal.api.search_space import SearchSpace
    from hypergoal.observability.observers import SearchObserver
    from hypergoal.optimization.hyperpriors.strategies import HyperpriorGenerator
    from hypergoal.optimization.search import SearchAlgorithm
    from hypergoal.runtime.evaluation import Evaluator
    from hypergoal.runtime.evaluation.executor import Executor


EvaluationMode = Literal["cv", "holdout"]


@dataclass(frozen=True, slots=True)
class RunIOConfig:
    """Run directory selection settings."""

    run_id: str | None = None
    run_root: Path | None = None
    delete_existing: bool = True


@dataclass(frozen=True, slots=True)
class RunSearchConfig:
    """Search-space selection and search loop stopping settings."""

    search_space: SearchSpace | None = None
    search_algorithm: SearchAlgorithm | None = None
    max_generations: int | None = None
    max_evaluations: int | None = None
    search_timeout_s: float | None = None
    population_size: int | None = None
    selection_ratio: float | None = None
    epsilon_greed: float | None = None
    learning_factor: float | None = None
    random_state: int | None = None


@dataclass(frozen=True, slots=True)
class RunEvaluationConfig:
    """Evaluation wiring and evaluation-specific resource limits."""

    evaluator: Evaluator | None = None
    executor: Executor | None = None
    evaluation_mode: EvaluationMode | None = None
    n_folds: int | None = None
    test_size: float | None = None
    stratify: StratifyMode | None = None
    # Holdout only: rows before this index train candidates, the rest score them.
    validation_start: int | None = None
    evaluation_timeout_s: float | None = None
    evaluation_memory_limit_bytes: int | None = None
    evaluation_log_artifacts: bool | None = None


@dataclass(frozen=True, slots=True)
class RunLoggingConfig:
    """Console/logging and interactive UI policy settings."""

    console_log_level: int | str | None = None
    search_log_mode: SearchLogMode | None = None
    search_tty_policy: SearchTTYPolicy | None = None


@dataclass(frozen=True, slots=True)
class RunHyperpriorsConfig:
    """Typed overrides for `hyperpriors.*` operator config dotted keys."""

    # Advanced/testing seam: direct injection (does not map to dotted keys).
    generator: HyperpriorGenerator | None = None

    enabled: bool | None = None
    strategy: str | None = None
    backend: str | None = None
    rules_table_path: str | None = None
    evidence_window_gens: int | None = None
    audit_enabled: bool | None = None
    audit_capture_llm_io: bool | None = None
    audit_prompt_excerpt_chars: int | None = None
    audit_capture_llm_prompt_text: bool | None = None
    audit_capture_model_probabilities_raw: bool | None = None
    context_max_targets: int | None = None
    context_max_actions: int | None = None
    max_algorithm_actions: int | None = None
    max_parameter_actions: int | None = None
    max_focused_clusters: int | None = None
    max_rendered_parameters: int | None = None
    max_rendered_traces: int | None = None
    memory_enabled: bool | None = None
    hyperprior_memory_size: int | None = None
    ablation_withhold: str | None = None


@dataclass(frozen=True, slots=True)
class RunLLMConfig:
    """Typed overrides for `llm.*` operator config dotted keys.

    This config intentionally does not accept raw secret values.
    """

    endpoint_url: str | None = None
    model: str | None = None
    provider_profile: str | None = None
    api_key_envs: Sequence[str] | None = None
    api_key_keyring: str | None = None
    api_key_pool_start_index: int | None = None
    rate_limit_cooldown_s: float | None = None
    rate_limit_max_wait_s: float | None = None
    timeout_s: float | None = None
    max_retries: int | None = None
    max_repair_attempts: int | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None
    require_structured_outputs: bool | None = None
    require_json_schema: bool | None = None
    prompt_encodings: str | None = None
    dataset_description: str | None = None


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Top-level typed options object for AutoML runs."""

    io: RunIOConfig = field(default_factory=RunIOConfig)
    search: RunSearchConfig = field(default_factory=RunSearchConfig)
    evaluation: RunEvaluationConfig = field(default_factory=RunEvaluationConfig)
    logging: RunLoggingConfig = field(default_factory=RunLoggingConfig)

    observability: SearchObservabilityConfig | Mapping[str, object] | None = None
    observers: Sequence[SearchObserver] | None = None

    hyperpriors: RunHyperpriorsConfig = field(default_factory=RunHyperpriorsConfig)
    llm: RunLLMConfig = field(default_factory=RunLLMConfig)


def build_flag_overrides(run: RunConfig) -> dict[str, object]:
    """Internal: translate typed operator overrides to dotted-key config overrides.

    Only fields explicitly set (not `None`) are included.
    """

    overrides: dict[str, object] = {}

    hyperpriors = run.hyperpriors
    if hyperpriors.enabled is not None:
        overrides["hyperpriors.enabled"] = hyperpriors.enabled
    if hyperpriors.strategy is not None:
        overrides["hyperpriors.strategy"] = hyperpriors.strategy
    if hyperpriors.backend is not None:
        overrides["hyperpriors.backend"] = hyperpriors.backend
    if hyperpriors.rules_table_path is not None:
        overrides["hyperpriors.rules_table_path"] = hyperpriors.rules_table_path
    if hyperpriors.evidence_window_gens is not None:
        overrides["hyperpriors.evidence_window_gens"] = hyperpriors.evidence_window_gens
    if hyperpriors.audit_enabled is not None:
        overrides["hyperpriors.audit.enabled"] = hyperpriors.audit_enabled
    if hyperpriors.audit_capture_llm_io is not None:
        overrides["hyperpriors.audit.capture_llm_io"] = hyperpriors.audit_capture_llm_io
    if hyperpriors.audit_prompt_excerpt_chars is not None:
        overrides["hyperpriors.audit.prompt_excerpt_chars"] = (
            hyperpriors.audit_prompt_excerpt_chars
        )
    if hyperpriors.audit_capture_llm_prompt_text is not None:
        overrides["hyperpriors.audit.capture_llm_prompt_text"] = (
            hyperpriors.audit_capture_llm_prompt_text
        )
    if hyperpriors.audit_capture_model_probabilities_raw is not None:
        overrides["hyperpriors.audit.capture_model_probabilities_raw"] = (
            hyperpriors.audit_capture_model_probabilities_raw
        )
    if hyperpriors.context_max_targets is not None:
        overrides["hyperpriors.context.max_targets"] = hyperpriors.context_max_targets
    if hyperpriors.context_max_actions is not None:
        overrides["hyperpriors.context.max_actions"] = hyperpriors.context_max_actions
    if hyperpriors.max_algorithm_actions is not None:
        overrides["hyperpriors.budgets.max_algorithm_actions"] = (
            hyperpriors.max_algorithm_actions
        )
    if hyperpriors.max_parameter_actions is not None:
        overrides["hyperpriors.budgets.max_parameter_actions"] = (
            hyperpriors.max_parameter_actions
        )
    if hyperpriors.max_focused_clusters is not None:
        overrides["hyperpriors.budgets.max_focused_clusters"] = (
            hyperpriors.max_focused_clusters
        )
    if hyperpriors.max_rendered_parameters is not None:
        overrides["hyperpriors.budgets.max_rendered_parameters"] = (
            hyperpriors.max_rendered_parameters
        )
    if hyperpriors.max_rendered_traces is not None:
        overrides["hyperpriors.budgets.max_rendered_traces"] = (
            hyperpriors.max_rendered_traces
        )
    if hyperpriors.memory_enabled is not None:
        overrides["hyperpriors.memory.enabled"] = hyperpriors.memory_enabled
    if hyperpriors.hyperprior_memory_size is not None:
        overrides["hyperpriors.memory.hyperprior_memory_size"] = (
            hyperpriors.hyperprior_memory_size
        )
    if hyperpriors.ablation_withhold is not None:
        overrides["hyperpriors.ablation.withhold"] = hyperpriors.ablation_withhold

    llm = run.llm
    if llm.endpoint_url is not None:
        overrides["llm.endpoint_url"] = llm.endpoint_url
    if llm.model is not None:
        overrides["llm.model"] = llm.model
    if llm.provider_profile is not None:
        overrides["llm.provider_profile"] = llm.provider_profile
    if llm.api_key_envs is not None:
        overrides["llm.api_key_envs"] = list(llm.api_key_envs)
    if llm.api_key_keyring is not None:
        overrides["llm.api_key_keyring"] = llm.api_key_keyring
    if llm.api_key_pool_start_index is not None:
        overrides["llm.api_key_pool_start_index"] = llm.api_key_pool_start_index
    if llm.rate_limit_cooldown_s is not None:
        overrides["llm.rate_limit_cooldown_s"] = llm.rate_limit_cooldown_s
    if llm.rate_limit_max_wait_s is not None:
        overrides["llm.rate_limit_max_wait_s"] = llm.rate_limit_max_wait_s
    if llm.timeout_s is not None:
        overrides["llm.timeout_s"] = llm.timeout_s
    if llm.max_retries is not None:
        overrides["llm.max_retries"] = llm.max_retries
    if llm.max_repair_attempts is not None:
        overrides["llm.max_repair_attempts"] = llm.max_repair_attempts
    if llm.temperature is not None:
        overrides["llm.temperature"] = llm.temperature
    if llm.max_output_tokens is not None:
        overrides["llm.max_output_tokens"] = llm.max_output_tokens
    if llm.reasoning_effort is not None:
        overrides["llm.reasoning_effort"] = llm.reasoning_effort
    if llm.require_structured_outputs is not None:
        overrides["llm.require_structured_outputs"] = llm.require_structured_outputs
    if llm.require_json_schema is not None:
        overrides["llm.require_json_schema"] = llm.require_json_schema
    if llm.prompt_encodings is not None:
        overrides["llm.prompt_encodings"] = llm.prompt_encodings
    if llm.dataset_description is not None:
        overrides["llm.dataset_description"] = llm.dataset_description

    return overrides
