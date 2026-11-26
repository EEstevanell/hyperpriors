"""Resolve external-config and Hyperpriors runtime dependencies."""

from __future__ import annotations

from dataclasses import dataclass

import hypergoal.config.resolver as runtime_config_resolver
from hypergoal.config.resolver import ResolvedConfig
from hypergoal.api.run_config import RunConfig, build_flag_overrides
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.hyperpriors.config import resolve_hyperpriors_runtime_config
from hypergoal.optimization.hyperpriors.effective import EffectivePolicyBuilder
from hypergoal.optimization.hyperpriors.effective.types import (
    HyperpriorEffectiveBuilder,
)


@dataclass(frozen=True, slots=True)
class HyperpriorsRuntimeResolution:
    """Resolved external config and optional Hyperpriors LLM dependencies."""

    resolved_external_config: ResolvedConfig
    resolved_hyperpriors_config: HyperpriorsConfig
    hyperpriors_effective_builder: HyperpriorEffectiveBuilder | None
    hyperpriors_llm_runtime_config: object | None
    hyperpriors_llm_executor: object | None


def resolve_hyperpriors_runtime_dependencies(
    *,
    resolved_run: RunConfig,
) -> HyperpriorsRuntimeResolution:
    """Resolve config and optional LLM executor wiring for Hyperpriors."""

    flag_overrides = build_flag_overrides(resolved_run) or None
    resolved_external_config = runtime_config_resolver.resolve_config(
        scope="all", flag_overrides=flag_overrides
    )
    resolved_hyperpriors_config = resolve_hyperpriors_runtime_config(
        resolved=resolved_external_config
    )

    hyperpriors_llm_runtime_config = None
    hyperpriors_llm_executor = None
    hyperpriors_effective_builder: HyperpriorEffectiveBuilder | None = None

    if resolved_hyperpriors_config.enabled:
        hyperpriors_effective_builder = EffectivePolicyBuilder()

    if (
        resolved_hyperpriors_config.enabled
        and resolved_hyperpriors_config.backend == "llm"
    ):
        from hypergoal.optimization.hyperpriors.llm.config import (
            resolve_hyperpriors_llm_runtime_config,
        )
        from hypergoal.optimization.hyperpriors.llm.executor import (
            StructuredOutputExecutor,
        )
        from hypergoal.optimization.hyperpriors.llm.providers.openai_compatible import (
            OpenAICompatibleAdapter,
        )
        from hypergoal.optimization.hyperpriors.llm.providers.profiles.registry import (
            get_provider_profile,
        )

        hyperpriors_llm_runtime_config = resolve_hyperpriors_llm_runtime_config(
            resolved=resolved_external_config
        )

        provider_profile = get_provider_profile(
            hyperpriors_llm_runtime_config.provider_profile
        )
        gateway = OpenAICompatibleAdapter(
            runtime_config=hyperpriors_llm_runtime_config,
            capability=provider_profile.capability_profile(
                runtime_config=hyperpriors_llm_runtime_config
            ),
        )
        hyperpriors_llm_executor = StructuredOutputExecutor(
            gateway=gateway,
            require_structured_outputs=hyperpriors_llm_runtime_config.require_structured_outputs,
            require_json_schema=hyperpriors_llm_runtime_config.require_json_schema,
            max_prompt_chars=None,
            max_repair_attempts=hyperpriors_llm_runtime_config.max_repair_attempts,
        )

    return HyperpriorsRuntimeResolution(
        resolved_external_config=resolved_external_config,
        resolved_hyperpriors_config=resolved_hyperpriors_config,
        hyperpriors_effective_builder=hyperpriors_effective_builder,
        hyperpriors_llm_runtime_config=hyperpriors_llm_runtime_config,
        hyperpriors_llm_executor=hyperpriors_llm_executor,
    )
