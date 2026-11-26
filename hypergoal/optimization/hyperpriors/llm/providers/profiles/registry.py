"""Registry for provider profiles used by OpenAI-compatible adapter."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError
from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    ProviderProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.fireworks import (
    FireworksProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.lmstudio import (
    LMStudioProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.openai import (
    OpenAIProfile,
)

_PROFILES: dict[str, ProviderProfile] = {
    "lmstudio": LMStudioProfile(),
    "fireworks": FireworksProfile(),
    "openai": OpenAIProfile(),
}


def get_provider_profile(profile_name: str) -> ProviderProfile:
    """Return registered provider profile or raise config error."""

    profile = _PROFILES.get(profile_name.strip().lower())
    if profile is None:
        raise HyperpriorsConfigError(
            "Unsupported `llm.provider_profile` value.",
            details={
                "llm.provider_profile": profile_name,
                "supported": sorted(_PROFILES),
            },
        )
    return profile
