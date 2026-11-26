"""Hyperpriors strategy implementations.

Strategies are orchestration-only and must consume the shared Actions DSL core under
`hypergoal.optimization.hyperpriors.actions`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from hypergoal.optimization.hyperpriors.actions.types import ActionEnvelope
    from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
    from hypergoal.optimization.hyperpriors.llm.config import (
        HyperpriorsLLMRuntimeConfig,
    )
    from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
    from hypergoal.optimization.search.state import GenerationState, SearchState


class HyperpriorGenerator(Protocol):
    """Protocol for strategy-specific Hyperprior generators."""

    def propose(
        self,
        state: SearchState,
        gen_state: GenerationState,
        generation: int,
    ) -> ActionEnvelope: ...


def resolve_strategy(
    config: HyperpriorsConfig,
    *,
    llm_runtime_config: HyperpriorsLLMRuntimeConfig | None = None,
    llm_executor: StructuredOutputExecutor | None = None,
    evaluation_timeout_s: float | None = None,
    evaluation_memory_limit_bytes: int | None = None,
    max_generations: int | None = None,
    search_timeout_s: float | None = None,
) -> HyperpriorGenerator:
    """Map config.strategy to a concrete generator instance.

    Raises ValueError for unrecognized strategy keys.
    """

    strategy = config.strategy

    if strategy == "single_chunk":
        from hypergoal.optimization.hyperpriors.strategies.single_chunk.generator import (
            SingleChunkHyperpriorGenerator,
        )

        # NOTE: max_generations and search_timeout_s intentionally NOT forwarded;
        # single_chunk is out of scope for these options.
        return SingleChunkHyperpriorGenerator(
            config=config,
            llm_runtime_config=llm_runtime_config,
            llm_executor=llm_executor,
            evaluation_timeout_s=evaluation_timeout_s,
            evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
        )

    if strategy == "hierarchical":
        from hypergoal.optimization.hyperpriors.strategies.hierarchical.generator import (
            HierarchicalHyperpriorGenerator,
        )

        return HierarchicalHyperpriorGenerator(
            config=config,
            llm_runtime_config=llm_runtime_config,
            llm_executor=llm_executor,
            evaluation_timeout_s=evaluation_timeout_s,
            evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
            max_generations=max_generations,
            search_timeout_s=search_timeout_s,
        )

    raise ValueError(
        f"Unknown hyperpriors strategy: {strategy!r}. "
        f"Supported values: ['hierarchical', 'single_chunk']."
    )


__all__ = [
    "HyperpriorGenerator",
    "resolve_strategy",
]
