from __future__ import annotations

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.providers.profiles.registry import (
    get_provider_profile,
)


def _runtime(provider_profile: str) -> HyperpriorsLLMRuntimeConfig:
    return HyperpriorsLLMRuntimeConfig(
        endpoint_url="http://127.0.0.1:1234/v1",
        model="test-model",
        provider_profile=provider_profile,
        timeout_s=30.0,
        max_retries=0,
        require_structured_outputs=True,
        require_json_schema=True,
        api_key=None,
        api_key_source="none",
        configured_api_key_env=None,
        configured_api_key_keyring=None,
        credential_lookup_error=None,
    )


def test_provider_profile_registry_remains_stable() -> None:
    assert get_provider_profile("lmstudio").name == "lmstudio"
    assert get_provider_profile("fireworks").name == "fireworks"
    assert get_provider_profile("openai").name == "openai"


def test_provider_profiles_share_openai_compatible_gateway_contract() -> None:
    lmstudio = get_provider_profile("lmstudio").capability_profile(
        runtime_config=_runtime("lmstudio")
    )
    fireworks = get_provider_profile("fireworks").capability_profile(
        runtime_config=_runtime("fireworks")
    )
    openai = get_provider_profile("openai").capability_profile(
        runtime_config=_runtime("openai")
    )

    assert lmstudio.backend_name == "openai_compatible"
    assert fireworks.backend_name == "openai_compatible"
    assert openai.backend_name == "openai_compatible"
    assert fireworks.requires_api_key is True
    assert openai.requires_api_key is True
    assert lmstudio.requires_api_key is False
