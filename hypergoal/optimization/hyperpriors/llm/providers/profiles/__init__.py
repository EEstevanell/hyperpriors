"""Provider profiles for the shared OpenAI-compatible adapter."""

from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    ProviderProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.registry import (
    get_provider_profile,
)

__all__ = ["ProviderProfile", "get_provider_profile"]
