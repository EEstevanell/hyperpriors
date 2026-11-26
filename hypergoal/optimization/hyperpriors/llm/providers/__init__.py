"""Provider adapters for Hyperpriors shared LLM gateway."""

from hypergoal.optimization.hyperpriors.llm.providers.openai_compatible import (
    OpenAIClient,
    OpenAICompatibleAdapter,
)

__all__ = [
    "OpenAIClient",
    "OpenAICompatibleAdapter",
]
