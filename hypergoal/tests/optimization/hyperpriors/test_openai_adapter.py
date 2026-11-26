from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import pytest

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsAuthenticationError,
    HyperpriorsCapabilityMismatchError,
    HyperpriorsContextBudgetExceededError,
    HyperpriorsSchemaValidationError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.providers.openai_compatible import (
    OpenAICompatibleAdapter,
    SDKOpenAIClient,
)
from hypergoal.optimization.hyperpriors.llm.types import CapabilityProfile, LLMRequest


@dataclass
class _FakeMessage:
    content: object


@dataclass
class _FakeChoice:
    finish_reason: str
    message: _FakeMessage


@dataclass
class _FakeUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class _FakeCompletion:
    id: str
    choices: list[_FakeChoice]
    usage: _FakeUsage | None = None


@dataclass
class _FakeApiErrorResponse:
    status_code: int
    headers: Mapping[str, str] | None = None


class _FakeApiError(Exception):
    def __init__(
        self,
        *,
        message: str,
        status_code: int | None = None,
        error_type: str = "transport_error",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body: dict[str, object] = {
            "error": {"message": message, "type": error_type}
        }
        self.response = (
            None
            if status_code is None
            else _FakeApiErrorResponse(status_code=status_code, headers=headers)
        )


@dataclass
class _FakeOpenAIClient:
    outcomes: list[object]
    calls: list[dict[str, object]]

    def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_output_tokens: int | None,
        response_format: dict[str, object] | None,
        seed: int | None,
        metadata: Mapping[str, str],
        timeout_s: float,
        request_overrides: Mapping[str, object] | None,
    ) -> object:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "response_format": response_format,
                "seed": seed,
                "metadata": dict(metadata),
                "timeout_s": timeout_s,
                "request_overrides": dict(request_overrides or {}),
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@dataclass
class _FakeChatCompletionsAPI:
    calls: list[dict[str, object]]

    def create(self, *, timeout: float, **payload: object) -> object:
        self.calls.append({"timeout": timeout, **payload})
        return {"id": "chatcmpl-sdk", "choices": []}


@dataclass
class _FakeChatAPI:
    completions: _FakeChatCompletionsAPI


@dataclass
class _FakeSDKClient:
    chat: _FakeChatAPI


@dataclass
class _FakeModelsAPI:
    payload: object
    retrieve_calls: int = 0
    list_calls: int = 0
    should_retrieve_fail: bool = False
    should_list_fail: bool = False

    def retrieve(self, model_id: str) -> object:
        self.retrieve_calls += 1
        if self.should_retrieve_fail:
            raise _FakeApiError(
                status_code=500,
                message="retrieve not available",
            )
        return self.payload

    def list(self) -> object:
        self.list_calls += 1
        if self.should_list_fail:
            raise _FakeApiError(
                status_code=500,
                message="list not available",
            )
        return self.payload


class _FakeOpenAIClientWithModels(_FakeOpenAIClient):
    def __init__(
        self,
        outcomes: list[object],
        calls: list[dict[str, object]],
        models_api: _FakeModelsAPI,
    ) -> None:
        super().__init__(outcomes=outcomes, calls=calls)
        self.models = models_api


def test_openai_adapter_discover_model_context_via_retrieve() -> None:
    models_api = _FakeModelsAPI(
        payload={"id": "mistral-local", "context_length": 4096},
        should_list_fail=True,
    )
    client = _FakeOpenAIClientWithModels(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
            )
        ],
        calls=[],
        models_api=models_api,
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    capability = adapter.capability_profile()

    assert capability.max_context_chars == 4096
    assert models_api.retrieve_calls == 1
    assert models_api.list_calls == 0


def test_openai_adapter_discover_model_context_via_list() -> None:
    models_api = _FakeModelsAPI(
        payload={
            "data": [
                {"id": "small-model", "context_window": 1024},
                {"id": "mistral-local", "max_context_length": 5120},
            ]
        },
        should_retrieve_fail=True,
    )
    client = _FakeOpenAIClientWithModels(
        outcomes=[],
        calls=[],
        models_api=models_api,
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    capability = adapter.capability_profile()

    assert capability.max_context_chars == 5120
    assert models_api.retrieve_calls == 1
    assert models_api.list_calls == 1


def test_openai_adapter_generates_structured_without_auth() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
                usage=_FakeUsage(
                    prompt_tokens=12,
                    completion_tokens=4,
                    total_tokens=16,
                ),
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.raw_id == "chatcmpl-local"
    assert (
        response.content_json["schema_version"] == "hyperpriors.action_envelope.tier1"
    )
    assert len(client.calls) == 1
    response_format = client.calls[0]["response_format"]
    assert isinstance(response_format, dict)
    assert response_format["type"] == "json_schema"
    assert response.usage == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
    }


def test_openai_adapter_uses_json_object_when_json_schema_not_required() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
            )
        ],
        calls=[],
    )
    runtime = _runtime_config(api_key=None)
    runtime = HyperpriorsLLMRuntimeConfig(
        endpoint_url=runtime.endpoint_url,
        model=runtime.model,
        provider_profile=runtime.provider_profile,
        timeout_s=runtime.timeout_s,
        max_retries=runtime.max_retries,
        require_structured_outputs=True,
        require_json_schema=False,
        api_key=runtime.api_key,
        api_key_source=runtime.api_key_source,
        configured_api_key_env=runtime.configured_api_key_env,
        configured_api_key_keyring=runtime.configured_api_key_keyring,
        credential_lookup_error=runtime.credential_lookup_error,
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=runtime,
        capability=_capability(requires_api_key=False),
        client=client,
    )

    _ = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert len(client.calls) == 1
    response_format = client.calls[0]["response_format"]
    assert isinstance(response_format, dict)
    assert response_format["type"] == "json_object"


def test_fireworks_profile_adds_context_length_exceeded_behavior() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key="secret", provider_profile="fireworks"),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    _ = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert len(client.calls) == 1
    assert client.calls[0]["request_overrides"] == {
        "context_length_exceeded_behavior": "error"
    }


def test_request_reasoning_effort_joins_provider_overrides() -> None:
    client = _FakeOpenAIClient(outcomes=[_success_completion()], calls=[])
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key="secret", provider_profile="fireworks"),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    _ = adapter.generate_structured(
        request=replace(_request(), reasoning_effort="low"),
        response_schema={"type": "object"},
    )

    assert client.calls[0]["request_overrides"] == {
        "context_length_exceeded_behavior": "error",
        "reasoning_effort": "low",
    }


def test_fireworks_profile_inlines_local_defs_in_response_schema() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(content='{"x":{"v":"ok"}}'),
                    )
                ],
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key="secret", provider_profile="fireworks"),
        capability=_capability(requires_api_key=False),
        client=client,
    )
    schema_with_defs = {
        "type": "object",
        "required": ["x"],
        "properties": {"x": {"$ref": "#/$defs/XClaim"}},
        "$defs": {
            "XClaim": {
                "type": "object",
                "required": ["v"],
                "properties": {"v": {"type": "string"}},
            }
        },
    }

    _ = adapter.generate_structured(
        request=_request(),
        response_schema=schema_with_defs,
    )

    response_format = client.calls[0]["response_format"]
    assert isinstance(response_format, dict)
    json_schema = response_format["json_schema"]["schema"]
    assert isinstance(json_schema, dict)
    assert _contains_schema_key(json_schema, "$defs") is False
    assert _contains_schema_ref_value(json_schema, "#/$defs/") is False


def test_openai_adapter_auth_required_missing_key_raises_typed_error() -> None:
    client = _FakeOpenAIClient(outcomes=[], calls=[])
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsAuthenticationError, match="requires credentials"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )
    assert client.calls == []


def test_openai_adapter_maps_401_to_auth_error() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=401,
                message="bad key",
                error_type="invalid_api_key",
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key="secret"),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsAuthenticationError, match="bad key"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )


def test_openai_adapter_rejects_non_json_content() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(content="not-json"),
                    )
                ],
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(HyperpriorsSchemaValidationError, match="not valid JSON") as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )
    assert exc.value.details.get("finish_reason") == "stop"
    assert exc.value.details.get("likely_truncated") is False


def test_openai_adapter_marks_likely_truncated_when_finish_reason_is_length() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="length",
                        message=_FakeMessage(content='{"actions":[{"type":"Prefer"'),
                    )
                ],
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(HyperpriorsSchemaValidationError, match="not valid JSON") as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )
    assert exc.value.details.get("finish_reason") == "length"
    assert exc.value.details.get("likely_truncated") is True
    assert isinstance(exc.value.details.get("parse_error_message"), str)
    assert isinstance(exc.value.details.get("parse_error_pos"), int)


def test_openai_adapter_accepts_markdown_fenced_json_content() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content=(
                                "```json\n"
                                '{"schema_version":"hyperpriors.action_envelope.tier1",'
                                '"run_id":"r1","generation":0,"actions":[],'
                                '"constraints":[],"notes":null}\n'
                                "```"
                            ),
                        ),
                    )
                ],
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert (
        response.content_json["schema_version"] == "hyperpriors.action_envelope.tier1"
    )


def test_openai_adapter_rejects_non_json_markdown_fenced_content() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(content="```json\nnot-json\n```"),
                    )
                ],
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(HyperpriorsSchemaValidationError, match="not valid JSON"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )


def test_openai_adapter_does_not_retry_non_retryable_transport_error() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=400,
                message="bad request",
                error_type="invalid_request",
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None, max_retries=3),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(HyperpriorsTransportError, match="bad request"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )
    assert len(client.calls) == 1


def test_openai_adapter_retries_retryable_transport_error() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=500,
                message="server busy",
                error_type="server_error",
            ),
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
            ),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None, max_retries=1),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )
    assert response.finish_reason == "stop"
    assert len(client.calls) == 2


def test_openai_adapter_fireworks_retries_unknown_statusless_transport_error() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=None,
                    message="provider stream closed before response",
                    error_type="transport_error",
                ),
                _success_completion(),
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(outcomes=[_success_completion()], calls=[]),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 0
    assert response.credential_rotation_count == 0
    assert response.tried_credential_slots == (0,)
    assert len(slot_clients[0].calls) == 2
    assert len(slot_clients[1].calls) == 0
    assert build_calls == [(0, "key-a")]


def test_openai_adapter_fireworks_exhausted_unknown_statusless_transport_error_preserves_retry_diagnostics() -> (
    None
):
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=None,
                message="provider stream closed before response",
                error_type="transport_error",
            ),
            _FakeApiError(
                status_code=None,
                message="provider stream closed before response",
                error_type="transport_error",
            ),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="fireworks",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(
        HyperpriorsTransportError, match="failed after 2 attempts"
    ) as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 2
    assert exc.value.details.get("provider_profile") == "fireworks"
    assert exc.value.details.get("status_code") is None
    assert exc.value.details.get("retryable") is True
    assert exc.value.details.get("retryable_reason") == (
        "fireworks_unknown_transport_default"
    )
    assert exc.value.details.get("attempts") == 2
    assert exc.value.details.get("exhausted_retries") is True


def test_openai_adapter_openai_unknown_statusless_transport_error_does_not_retry() -> (
    None
):
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=None,
                message="provider stream closed before response",
                error_type="transport_error",
            ),
            _success_completion(),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="openai",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsTransportError, match="provider stream closed"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 1


def test_openai_adapter_fireworks_invalid_request_400_does_not_retry() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=400,
                message="invalid request payload",
                error_type="invalid_request_error",
            ),
            _success_completion(),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="fireworks",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsTransportError, match="invalid request payload"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 1


def test_openai_adapter_fireworks_statusless_invalid_request_does_not_retry() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=None,
                message="invalid request payload",
                error_type="invalid_request_error",
            ),
            _success_completion(),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="fireworks",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsTransportError, match="invalid request payload"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 1


def test_openai_adapter_fireworks_statusless_invalid_api_key_maps_auth_without_retry() -> (
    None
):
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=None,
                message="invalid api key",
                error_type="invalid_api_key",
            ),
            _success_completion(),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="fireworks",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsAuthenticationError, match="invalid api key"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 1


def test_openai_adapter_fireworks_statusless_capability_mismatch_does_not_retry() -> (
    None
):
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=None,
                message="response_format json_schema is not supported",
                error_type="invalid_request_error",
            ),
            _success_completion(),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="fireworks",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsCapabilityMismatchError, match="not supported"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 1


def test_openai_adapter_fireworks_retries_malformed_bare_string_response() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=["transient malformed envelope", _success_completion()],
            calls=[],
        ),
        1: _FakeOpenAIClient(outcomes=[_success_completion()], calls=[]),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 0
    assert response.credential_rotation_count == 0
    assert response.tried_credential_slots == (0,)
    assert len(slot_clients[0].calls) == 2
    assert len(slot_clients[1].calls) == 0
    assert build_calls == [(0, "key-a")]


def test_openai_adapter_fireworks_retries_malformed_missing_and_empty_choices() -> None:
    malformed_responses: tuple[object, ...] = (
        {"id": "chatcmpl-missing-choices"},
        {"id": "chatcmpl-empty-choices", "choices": []},
    )
    for malformed_response in malformed_responses:
        client = _FakeOpenAIClient(
            outcomes=[malformed_response, _success_completion()],
            calls=[],
        )
        adapter = OpenAICompatibleAdapter(
            runtime_config=_runtime_config(
                api_key="secret",
                provider_profile="fireworks",
                max_retries=1,
            ),
            capability=_capability(requires_api_key=True),
            client=client,
        )

        response = adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

        assert response.finish_reason == "stop"
        assert len(client.calls) == 2


def test_openai_adapter_fireworks_exhausted_malformed_response_preserves_payload() -> (
    None
):
    raw_payload = "transient text envelope"
    client = _FakeOpenAIClient(
        outcomes=[raw_payload, raw_payload],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="fireworks",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(
        HyperpriorsTransportError, match="failed after 2 attempts"
    ) as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 2
    assert exc.value.raw_content == raw_payload
    assert exc.value.details.get("transport_error_kind") == (
        "malformed_response_envelope"
    )
    assert exc.value.details.get("provider_profile") == "fireworks"
    assert exc.value.details.get("response_type") == "str"
    assert exc.value.details.get("content_excerpt") == raw_payload
    assert exc.value.details.get("content_length") == len(raw_payload)
    assert exc.value.details.get("retryable") is True
    assert exc.value.details.get("attempts") == 2
    assert exc.value.details.get("exhausted_retries") is True


def test_openai_adapter_openai_malformed_response_does_not_retry() -> None:
    client = _FakeOpenAIClient(
        outcomes=["malformed openai envelope", _success_completion()],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="secret",
            provider_profile="openai",
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client=client,
    )

    with pytest.raises(HyperpriorsTransportError, match="bare string") as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert len(client.calls) == 1
    assert exc.value.details.get("transport_error_kind") == (
        "malformed_response_envelope"
    )
    assert exc.value.details.get("provider_profile") == "openai"
    assert exc.value.details.get("retryable") is False


def test_openai_adapter_retries_builtin_timeout_error() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            TimeoutError("request timed out"),
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
            ),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None, max_retries=1),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert len(client.calls) == 2


def test_openai_adapter_retries_timeout_error_in_exception_chain() -> None:
    wrapped_error = RuntimeError("upstream transport failure")
    wrapped_error.__cause__ = TimeoutError("connect timed out")
    client = _FakeOpenAIClient(
        outcomes=[
            wrapped_error,
            _FakeCompletion(
                id="chatcmpl-local",
                choices=[
                    _FakeChoice(
                        finish_reason="stop",
                        message=_FakeMessage(
                            content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                        ),
                    )
                ],
            ),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None, max_retries=1),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert len(client.calls) == 2


def test_openai_adapter_reports_retry_exhaustion_for_timeout_errors() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            TimeoutError("Request timed out."),
            TimeoutError("Request timed out."),
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None, max_retries=1),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(
        HyperpriorsTransportError, match="failed after 2 attempts"
    ) as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )
    assert len(client.calls) == 2
    assert exc.value.details.get("retryable") is True
    assert exc.value.details.get("attempts") == 2
    assert exc.value.details.get("exhausted_retries") is True


def test_openai_adapter_rotates_to_next_credential_slot_on_quota_error() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[_success_completion()],
            calls=[],
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 1
    assert response.credential_rotation_count == 1
    assert response.tried_credential_slots == (0, 1)
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 1
    assert build_calls == [(0, "key-a"), (1, "key-b")]


@pytest.mark.parametrize(
    ("provider_profile", "message", "error_type"),
    (
        (
            "openai",
            "You exceeded your current quota, please check your plan and billing.",
            "insufficient_quota",
        ),
        (
            "fireworks",
            "Request failed because the account has insufficient credits.",
            "insufficient_credits",
        ),
    ),
)
def test_openai_adapter_rotates_to_next_credential_slot_on_provider_limit_error(
    provider_profile: str,
    message: str,
    error_type: str,
) -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message=message,
                    error_type=error_type,
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[_success_completion()],
            calls=[],
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile=provider_profile,
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 1
    assert response.credential_rotation_count == 1
    assert response.tried_credential_slots == (0, 1)
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 1
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_fireworks_rotates_on_account_suspension_error() -> None:
    suspension_message = (
        "Account alexrodriguez199601 is suspended, possibly due to reaching the "
        "monthly spending limit or failure to pay past invoices. Please go to "
        "https://fireworks.ai/account/billing for more information."
    )
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=412,
                    message=suspension_message,
                    error_type="error",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[_success_completion()],
            calls=[],
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 1
    assert response.credential_rotation_count == 1
    assert response.tried_credential_slots == (0, 1)
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 1
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_fireworks_timeouts_rotate_then_wait_and_retry_pool() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=None,
                    message="Request timed out.",
                    error_type="APITimeoutError",
                ),
                _success_completion(),
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=None,
                    message="Request timed out.",
                    error_type="APITimeoutError",
                ),
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
            max_retries=4,
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 0
    assert response.tried_credential_slots == (0, 1, 0)
    assert response.credential_rotation_count == 1
    assert response.pool_retry_cycle_count == 1
    assert response.rate_limit_wait_count == 1
    assert sleep_calls == [60.0]
    # Timeouts must not burn max_retries same-slot attempts (each one costs a
    # full client timeout): one attempt per slot per cycle.
    assert len(slot_clients[0].calls) == 2
    assert len(slot_clients[1].calls) == 1
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_fireworks_rotates_on_arbitrary_api_error_then_raises() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=404,
                    message="Model not available on this account.",
                    error_type="not_found_error",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=404,
                    message="Model not available on this account.",
                    error_type="not_found_error",
                )
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, _build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    with pytest.raises(HyperpriorsTransportError, match="Model not available") as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert exc.value.details.get("pool_exhausted") is True
    assert exc.value.details.get("tried_credential_slots") == [0, 1]
    assert exc.value.details.get("credential_rotation_count") == 1
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 1
    assert sleep_calls == []


def test_openai_adapter_discovery_rotates_credentials_on_api_error() -> None:
    suspension_message = (
        "Account alexrodriguez199601 is suspended, possibly due to reaching the "
        "monthly spending limit or failure to pay past invoices."
    )
    suspended_models_api = _FakeModelsAPI(payload={})

    def _suspended_retrieve(model_id: str) -> object:
        suspended_models_api.retrieve_calls += 1
        raise _FakeApiError(status_code=412, message=suspension_message)

    def _suspended_list() -> object:
        suspended_models_api.list_calls += 1
        raise _FakeApiError(status_code=412, message=suspension_message)

    suspended_models_api.retrieve = _suspended_retrieve  # type: ignore[method-assign]
    suspended_models_api.list = _suspended_list  # type: ignore[method-assign]
    healthy_models_api = _FakeModelsAPI(
        payload={"id": "mistral-local", "context_length": 4096},
    )
    slot_clients = {
        0: _FakeOpenAIClientWithModels(
            outcomes=[],
            calls=[],
            models_api=suspended_models_api,
        ),
        1: _FakeOpenAIClientWithModels(
            outcomes=[],
            calls=[],
            models_api=healthy_models_api,
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    capability = adapter.capability_profile()

    assert capability.max_context_chars == 4096
    assert suspended_models_api.retrieve_calls == 1
    assert suspended_models_api.list_calls == 1
    assert healthy_models_api.retrieve_calls == 1
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_discovery_maps_raw_error_and_raises_typed_after_pool() -> None:
    failing_models_api = _FakeModelsAPI(
        payload={},
        should_retrieve_fail=True,
        should_list_fail=True,
    )
    slot_clients = {
        0: _FakeOpenAIClientWithModels(
            outcomes=[],
            calls=[],
            models_api=failing_models_api,
        ),
    }
    client_factory, _build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="fireworks",
            api_keys=("key-a",),
            configured_api_key_envs=("API_KEY_A",),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    with pytest.raises(HyperpriorsTransportError, match="list not available") as exc:
        adapter.capability_profile()

    assert exc.value.details.get("pool_exhausted") is True
    assert exc.value.details.get("tried_credential_slots") == [0]
    assert exc.value.details.get("status_code") == 500


def test_openai_adapter_waits_and_retries_full_pool_after_transient_rate_limit_exhaustion() -> (
    None
):
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                    headers={"Retry-After": "17"},
                ),
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                ),
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="too many requests",
                    error_type="rate_limit_exceeded",
                ),
                _success_completion(),
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 1
    assert response.credential_rotation_count == 2
    assert response.tried_credential_slots == (0, 1, 0, 1)
    assert response.rate_limit_wait_count == 1
    assert response.rate_limit_wait_seconds_total == 17.0
    assert response.pool_retry_cycle_count == 1
    assert sleep_calls == [17.0]
    assert len(slot_clients[0].calls) == 2
    assert len(slot_clients[1].calls) == 2
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_single_key_pool_uses_only_that_slot() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[_success_completion()],
            calls=[],
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a",),
            configured_api_key_envs=("API_KEY_A",),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.credential_slot == 0
    assert response.credential_rotation_count == 0
    assert response.tried_credential_slots == (0,)
    assert len(slot_clients[0].calls) == 1
    assert build_calls == [(0, "key-a")]


def test_openai_adapter_single_key_pool_waits_and_retries_same_slot() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                ),
                _success_completion(),
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a",),
            configured_api_key_envs=("API_KEY_A",),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.credential_slot == 0
    assert response.credential_rotation_count == 0
    assert response.tried_credential_slots == (0, 0)
    assert response.rate_limit_wait_count == 1
    assert response.rate_limit_wait_seconds_total == 60.0
    assert response.pool_retry_cycle_count == 1
    assert sleep_calls == [60.0]
    assert len(slot_clients[0].calls) == 2
    assert build_calls == [(0, "key-a")]


def test_openai_adapter_rotates_on_auth_error_with_pooled_credentials() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=401,
                    message="invalid api key",
                    error_type="authentication_error",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[_success_completion()],
            calls=[],
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert response.finish_reason == "stop"
    assert response.credential_slot == 1
    assert response.credential_rotation_count == 1
    assert response.tried_credential_slots == (0, 1)
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 1
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_auth_error_pool_exhaustion_raises_typed_error() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=401,
                    message="invalid api key",
                    error_type="authentication_error",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=401,
                    message="invalid api key",
                    error_type="authentication_error",
                )
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, _build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    with pytest.raises(HyperpriorsAuthenticationError, match="invalid api key") as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert exc.value.details.get("pool_exhausted") is True
    assert exc.value.details.get("tried_credential_slots") == [0, 1]
    assert exc.value.details.get("credential_rotation_count") == 1
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 1
    assert sleep_calls == []


def test_openai_adapter_provider_limit_exhaustion_raises_after_full_rotation() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="Request failed because the account has insufficient credits.",
                    error_type="insufficient_credits",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="The configured billing hard limit has been reached.",
                    error_type="billing_hard_limit_reached",
                )
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, _build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
            rate_limit_cooldown_s=10.0,
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    with pytest.raises(
        HyperpriorsTransportError,
        match="billing hard limit",
    ) as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert exc.value.details.get("pool_exhausted") is True
    assert exc.value.details.get("max_wait_exhausted") is False
    assert exc.value.details.get("active_credential_slot") == 1
    assert exc.value.details.get("tried_credential_slots") == [0, 1]
    assert exc.value.details.get("credential_rotation_count") == 1
    assert exc.value.details.get("rate_limit_wait_count") == 0
    assert exc.value.details.get("rate_limit_wait_seconds_total") == 0.0
    assert exc.value.details.get("pool_retry_cycle_count") == 0
    assert sleep_calls == []


def test_openai_adapter_fails_after_exceeding_rate_limit_max_wait() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                ),
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                ),
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                ),
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                ),
            ],
            calls=[],
        ),
    }
    sleep_calls: list[float] = []
    client_factory, _build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
            rate_limit_cooldown_s=10.0,
            rate_limit_max_wait_s=5.0,
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
        sleep_fn=sleep_calls.append,
    )

    with pytest.raises(
        HyperpriorsTransportError,
        match="exceeded the configured rate-limit wait budget",
    ) as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert exc.value.details.get("pool_exhausted") is True
    assert exc.value.details.get("max_wait_exhausted") is True
    assert exc.value.details.get("tried_credential_slots") == [0, 1]
    assert exc.value.details.get("credential_rotation_count") == 1
    assert exc.value.details.get("rate_limit_wait_count") == 0
    assert exc.value.details.get("rate_limit_wait_seconds_total") == 0.0
    assert exc.value.details.get("pool_retry_cycle_count") == 0
    assert exc.value.details.get("attempted_cooldown_s") == 10.0
    assert sleep_calls == []


def test_openai_adapter_preserves_full_slot_history_on_terminal_failure_after_rotation() -> (
    None
):
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=500,
                    message="server busy",
                    error_type="server_error",
                ),
                _FakeApiError(
                    status_code=500,
                    message="server busy",
                    error_type="server_error",
                ),
            ],
            calls=[],
        ),
    }
    client_factory, _build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
            max_retries=1,
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    with pytest.raises(
        HyperpriorsTransportError, match="failed after 2 attempts"
    ) as exc:
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )

    assert exc.value.details.get("tried_credential_slots") == [0, 1]
    assert exc.value.details.get("credential_rotation_count") == 1
    assert exc.value.details.get("active_credential_slot") == 1
    assert exc.value.details.get("pool_exhausted") is False
    assert exc.value.details.get("max_wait_exhausted") is False


def test_openai_adapter_persists_successful_rotated_slot() -> None:
    slot_clients = {
        0: _FakeOpenAIClient(
            outcomes=[
                _FakeApiError(
                    status_code=429,
                    message="rate limit exceeded",
                    error_type="rate_limit_exceeded",
                )
            ],
            calls=[],
        ),
        1: _FakeOpenAIClient(
            outcomes=[_success_completion(), _success_completion()],
            calls=[],
        ),
    }
    client_factory, build_calls = _slot_client_factory(slot_clients)
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(
            api_key="key-a",
            provider_profile="openai",
            api_keys=("key-a", "key-b"),
            configured_api_key_envs=("API_KEY_A", "API_KEY_B"),
        ),
        capability=_capability(requires_api_key=True),
        client_factory=client_factory,
    )

    first_response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )
    second_response = adapter.generate_structured(
        request=_request(),
        response_schema={"type": "object"},
    )

    assert first_response.credential_slot == 1
    assert second_response.credential_slot == 1
    assert second_response.credential_rotation_count == 0
    assert second_response.tried_credential_slots == (1,)
    assert second_response.rate_limit_wait_count == 0
    assert second_response.pool_retry_cycle_count == 0
    assert len(slot_clients[0].calls) == 1
    assert len(slot_clients[1].calls) == 2
    assert build_calls == [(0, "key-a"), (1, "key-b")]


def test_openai_adapter_maps_400_capability_error() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=400,
                message="response_format json_schema is not supported",
                error_type="invalid_request_error",
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(HyperpriorsCapabilityMismatchError, match="not supported"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )


def test_openai_adapter_maps_context_overflow_error() -> None:
    client = _FakeOpenAIClient(
        outcomes=[
            _FakeApiError(
                status_code=400,
                message="Cannot truncate prompt with n_keep (4472) >= n_ctx (4096)",
                error_type="invalid_request_error",
            )
        ],
        calls=[],
    )
    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key=None),
        capability=_capability(requires_api_key=False),
        client=client,
    )

    with pytest.raises(HyperpriorsContextBudgetExceededError, match="n_ctx"):
        adapter.generate_structured(
            request=_request(),
            response_schema={"type": "object"},
        )


def test_sdk_client_omits_max_tokens_when_output_budget_is_unset() -> None:
    fake_completions = _FakeChatCompletionsAPI(calls=[])
    sdk_client = SDKOpenAIClient.__new__(SDKOpenAIClient)
    sdk_client._client = _FakeSDKClient(chat=_FakeChatAPI(completions=fake_completions))

    _ = sdk_client.create_chat_completion(
        model="stub-model",
        messages=[{"role": "system", "content": "sys"}],
        temperature=0.0,
        max_output_tokens=None,
        response_format=None,
        seed=None,
        metadata={},
        timeout_s=5.0,
        request_overrides=None,
    )

    assert len(fake_completions.calls) == 1
    payload = fake_completions.calls[0]
    assert "max_tokens" not in payload


def test_sdk_client_routes_provider_specific_overrides_via_extra_body() -> None:
    fake_completions = _FakeChatCompletionsAPI(calls=[])
    sdk_client = SDKOpenAIClient.__new__(SDKOpenAIClient)
    sdk_client._client = _FakeSDKClient(chat=_FakeChatAPI(completions=fake_completions))

    _ = sdk_client.create_chat_completion(
        model="stub-model",
        messages=[{"role": "system", "content": "sys"}],
        temperature=0.0,
        max_output_tokens=128,
        response_format={"type": "json_object"},
        seed=7,
        metadata={"run_id": "r1"},
        timeout_s=5.0,
        request_overrides={"context_length_exceeded_behavior": "error"},
    )

    assert len(fake_completions.calls) == 1
    payload = fake_completions.calls[0]
    assert payload["extra_body"] == {"context_length_exceeded_behavior": "error"}
    assert "context_length_exceeded_behavior" not in payload


def test_openai_adapter_capability_discovery_works_with_sdk_wrapped_models_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeSDKModelsAPI:
        def retrieve(self, model_id: str) -> object:
            _ = model_id
            return {"id": "mistral-local", "contextLength": 16384}

    class _FakeSDKClientWithModels:
        def __init__(self) -> None:
            self.models = _FakeSDKModelsAPI()
            self.chat = _FakeChatAPI(completions=_FakeChatCompletionsAPI(calls=[]))

    class _FakeOpenAIModule:
        @staticmethod
        def OpenAI(**kwargs: object) -> object:
            _ = kwargs
            return _FakeSDKClientWithModels()

    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.llm.providers.openai_compatible._import_openai",
        lambda: _FakeOpenAIModule(),
    )

    adapter = OpenAICompatibleAdapter(
        runtime_config=_runtime_config(api_key="secret", provider_profile="fireworks"),
        capability=_capability(requires_api_key=True),
    )

    capability = adapter.capability_profile()

    assert capability.max_context_chars == 16384


def _runtime_config(
    *,
    api_key: str | None,
    max_retries: int = 0,
    provider_profile: str = "openai",
    api_keys: tuple[str, ...] = (),
    configured_api_key_envs: tuple[str, ...] = (),
    api_key_pool_start_index: int = 0,
    rate_limit_cooldown_s: float = 60.0,
    rate_limit_max_wait_s: float = 43200.0,
) -> HyperpriorsLLMRuntimeConfig:
    return HyperpriorsLLMRuntimeConfig(
        endpoint_url="http://127.0.0.1:1234/v1",
        model="mistral-local",
        provider_profile=provider_profile,
        timeout_s=30.0,
        max_retries=max_retries,
        require_structured_outputs=True,
        require_json_schema=True,
        api_key=api_key,
        api_key_source="env_pool" if api_keys else ("env" if api_key else "none"),
        configured_api_key_env=(
            configured_api_key_envs[api_key_pool_start_index]
            if api_keys and configured_api_key_envs
            else ("API_KEY" if api_key else None)
        ),
        configured_api_key_keyring=None,
        credential_lookup_error=None,
        api_keys=api_keys,
        configured_api_key_envs=configured_api_key_envs,
        api_key_pool_start_index=api_key_pool_start_index,
        rate_limit_cooldown_s=rate_limit_cooldown_s,
        rate_limit_max_wait_s=rate_limit_max_wait_s,
    )


def _capability(*, requires_api_key: bool) -> CapabilityProfile:
    return CapabilityProfile(
        supports_structured_outputs=True,
        supports_json_schema=True,
        requires_api_key=requires_api_key,
        backend_name="openai_compatible",
    )


def _request() -> LLMRequest:
    return LLMRequest(
        run_id="r1",
        generation=0,
        model="mistral-local",
        system_prompt="sys",
        user_prompt="user",
        max_output_tokens=128,
        temperature=0.0,
        seed=7,
        timeout_s=3.0,
    )


def _success_completion() -> _FakeCompletion:
    return _FakeCompletion(
        id="chatcmpl-local",
        choices=[
            _FakeChoice(
                finish_reason="stop",
                message=_FakeMessage(
                    content='{"schema_version":"hyperpriors.action_envelope.tier1","run_id":"r1","generation":0,"actions":[],"constraints":[],"notes":null}'
                ),
            )
        ],
    )


def _slot_client_factory(
    slot_clients: dict[int, _FakeOpenAIClient],
) -> tuple[
    Callable[[str, int | None], _FakeOpenAIClient], list[tuple[int | None, str]]
]:
    build_calls: list[tuple[int | None, str]] = []

    def _factory(api_key: str, credential_slot: int | None) -> _FakeOpenAIClient:
        build_calls.append((credential_slot, api_key))
        assert credential_slot is not None
        return slot_clients[credential_slot]

    return _factory, build_calls


def _contains_schema_key(node: object, key: str) -> bool:
    if isinstance(node, list):
        return any(_contains_schema_key(item, key) for item in node)
    if not isinstance(node, dict):
        return False
    if key in node:
        return True
    return any(_contains_schema_key(value, key) for value in node.values())


def _contains_schema_ref_value(node: object, ref_prefix: str) -> bool:
    if isinstance(node, list):
        return any(_contains_schema_ref_value(item, ref_prefix) for item in node)
    if not isinstance(node, dict):
        return False
    ref_value = node.get("$ref")
    if isinstance(ref_value, str) and ref_value.startswith(ref_prefix):
        return True
    return any(_contains_schema_ref_value(value, ref_prefix) for value in node.values())
