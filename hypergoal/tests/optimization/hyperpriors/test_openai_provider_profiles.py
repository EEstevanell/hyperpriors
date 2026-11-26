from __future__ import annotations

from dataclasses import dataclass

import pytest

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsCapabilityMismatchError,
    HyperpriorsConfigError,
    HyperpriorsProviderSchemaCompatibilityError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.schema_compat import (
    has_unresolved_local_refs,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import load_schema
from hypergoal.optimization.hyperpriors.llm.providers.profiles.fireworks import (
    FireworksProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.lmstudio import (
    LMStudioProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.openai import (
    OpenAIProfile,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.registry import (
    get_provider_profile,
)


@dataclass
class _FakeModelsAPI:
    payload: object
    retrieve_fails: bool = False

    def retrieve(self, model_id: str) -> object:
        _ = model_id
        if self.retrieve_fails:
            raise RuntimeError("retrieve failed")
        return self.payload

    def list(self) -> object:
        return self.payload


@dataclass
class _FakeClient:
    models: _FakeModelsAPI


def _runtime(*, provider_profile: str) -> HyperpriorsLLMRuntimeConfig:
    return HyperpriorsLLMRuntimeConfig(
        endpoint_url="http://127.0.0.1:1234/v1",
        model="mistralai/ministral-3-14b-reasoning",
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


def test_registry_rejects_unknown_profile() -> None:
    with pytest.raises(HyperpriorsConfigError, match="llm.provider_profile"):
        get_provider_profile("unknown-profile")


def test_lmstudio_profile_discovers_loaded_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "models": [
            {
                "key": "mistralai/ministral-3-14b-reasoning",
                "loaded_instances": [{"config": {"context_length": 16384}}],
            }
        ]
    }
    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.llm.providers.profiles.lmstudio._fetch_json",
        lambda **kwargs: payload,
    )

    profile = LMStudioProfile()
    context = profile.discover_context_chars(
        client=object(),
        runtime_config=_runtime(provider_profile="lmstudio"),
    )
    assert context == 16384


def test_lmstudio_profile_requires_loaded_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "models": [
            {
                "key": "mistralai/ministral-3-14b-reasoning",
                "loaded_instances": [],
            }
        ]
    }
    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.llm.providers.profiles.lmstudio._fetch_json",
        lambda **kwargs: payload,
    )
    profile = LMStudioProfile()
    with pytest.raises(HyperpriorsCapabilityMismatchError, match="not loaded"):
        _ = profile.discover_context_chars(
            client=object(),
            runtime_config=_runtime(provider_profile="lmstudio"),
        )


def test_openai_profile_discovers_context_via_retrieve() -> None:
    profile = OpenAIProfile()
    client = _FakeClient(
        models=_FakeModelsAPI(payload={"id": "m", "context_window": 8192})
    )
    context = profile.discover_context_chars(
        client=client,
        runtime_config=_runtime(provider_profile="openai"),
    )
    assert context == 8192


def test_fireworks_profile_adds_request_override() -> None:
    profile = FireworksProfile()
    assert profile.request_payload_overrides(
        runtime_config=_runtime(provider_profile="fireworks")
    ) == {"context_length_exceeded_behavior": "error"}


def test_profile_capability_policy_requires_key_for_hosted_profiles() -> None:
    fireworks = FireworksProfile().capability_profile(
        runtime_config=_runtime(provider_profile="fireworks")
    )
    openai = OpenAIProfile().capability_profile(
        runtime_config=_runtime(provider_profile="openai")
    )
    lmstudio = LMStudioProfile().capability_profile(
        runtime_config=_runtime(provider_profile="lmstudio")
    )

    assert fireworks.requires_api_key is True
    assert openai.requires_api_key is True
    assert lmstudio.requires_api_key is False


def test_hosted_profiles_classify_transient_rate_limit_errors_as_recoverable() -> None:
    error = HyperpriorsTransportError(
        "Rate limit exceeded for this account.",
        details={"status_code": 429, "error_type": "rate_limit_exceeded"},
    )

    assert (
        FireworksProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="fireworks"),
        )
        == "wait_and_retry_pool"
    )
    assert (
        OpenAIProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="openai"),
        )
        == "wait_and_retry_pool"
    )


@pytest.mark.parametrize(
    ("message", "error_type"),
    (
        (
            "You exceeded your current quota, please check your plan and billing.",
            "insufficient_quota",
        ),
        (
            "The configured billing hard limit has been reached.",
            "billing_hard_limit_reached",
        ),
        (
            "Request failed because the account has insufficient credits.",
            "insufficient_credits",
        ),
        (
            "This account is suspended.",
            "account_suspended",
        ),
    ),
)
def test_hosted_profiles_classify_provider_limit_errors_as_rotate_recoverable(
    message: str,
    error_type: str,
) -> None:
    error = HyperpriorsTransportError(
        message,
        details={"status_code": 429, "error_type": error_type},
    )

    assert (
        FireworksProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="fireworks"),
        )
        == "rotate_credential"
    )
    assert (
        OpenAIProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="openai"),
        )
        == "rotate_credential"
    )


def test_hosted_profiles_classify_fireworks_suspension_message_as_rotate() -> None:
    error = HyperpriorsTransportError(
        "Error code: 412 - Account alexrodriguez199601 is suspended, possibly "
        "due to reaching the monthly spending limit or failure to pay past "
        "invoices.",
        details={"status_code": 412, "error_type": "error"},
    )

    assert (
        FireworksProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="fireworks"),
        )
        == "rotate_credential"
    )
    assert (
        OpenAIProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="openai"),
        )
        == "rotate_credential"
    )


@pytest.mark.parametrize(
    ("message", "details"),
    (
        (
            "Request timed out.",
            {"status_code": None, "error_type": "APITimeoutError"},
        ),
        (
            "Connection error.",
            {"status_code": None, "exception_type": "APIConnectionError"},
        ),
        (
            "Service unavailable.",
            {"status_code": 503, "error_type": "server_error"},
        ),
    ),
)
def test_fireworks_profile_classifies_connectivity_errors_as_wait_recoverable(
    message: str,
    details: dict[str, object],
) -> None:
    error = HyperpriorsTransportError(message, details=details)

    assert (
        FireworksProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="fireworks"),
        )
        == "wait_and_retry_pool"
    )


def test_fireworks_profile_classifies_any_transport_error_as_rotate() -> None:
    error = HyperpriorsTransportError(
        "Model not available on this account.",
        details={"status_code": 404, "error_type": "not_found_error"},
    )

    assert (
        FireworksProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="fireworks"),
        )
        == "rotate_credential"
    )
    assert (
        OpenAIProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="openai"),
        )
        == "fail"
    )


def test_lmstudio_profile_never_classifies_transport_errors_as_recoverable() -> None:
    error = HyperpriorsTransportError(
        "Rate limit exceeded for this account.",
        details={"status_code": 429, "error_type": "rate_limit_exceeded"},
    )

    assert (
        LMStudioProfile().classify_transport_error(
            error=error,
            runtime_config=_runtime(provider_profile="lmstudio"),
        )
        == "fail"
    )


def test_fireworks_profile_normalizes_schema_for_response_format() -> None:
    profile = FireworksProfile()
    schema = {
        "type": "object",
        "required": ["claim"],
        "properties": {"claim": {"$ref": "#/$defs/Claim"}},
        "$defs": {
            "Claim": {
                "type": "object",
                "required": ["target"],
                "properties": {
                    "target": {"type": "string", "minLength": 1, "pattern": "^[a-z]+$"}
                },
            }
        },
    }

    normalized = profile.normalize_schema_for_response_format(schema=schema)

    assert has_unresolved_local_refs(normalized) is False
    assert "$defs" not in normalized
    claim = normalized["properties"]["claim"]
    assert "minLength" not in claim["properties"]["target"]
    assert "pattern" not in claim["properties"]["target"]


def test_fireworks_profile_rewrites_nullable_enum_to_anyof_for_hierarchical_schema() -> (
    None
):
    profile = FireworksProfile()
    schema = load_schema("hierarchical_algorithm_assessment.schema.json")

    normalized = profile.normalize_schema_for_response_format(schema=schema)

    strength = normalized["properties"]["algorithm_assessments"]["items"]["properties"][
        "strength"
    ]
    assert "enum" not in strength
    assert strength["anyOf"] == [
        {
            "description": "Semantic strength chosen by the model for this verdict; null is allowed only for neutral.",
            "enum": ["weak", "moderate", "strong"],
        },
        {"type": "null"},
    ]


def test_fireworks_profile_rejects_provider_unsupported_oneof() -> None:
    profile = FireworksProfile()
    schema = {
        "type": "object",
        "properties": {
            "action": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "number"},
                ]
            }
        },
    }

    with pytest.raises(
        HyperpriorsProviderSchemaCompatibilityError, match="unsupported `oneOf`"
    ):
        profile.normalize_schema_for_response_format(schema=schema)
