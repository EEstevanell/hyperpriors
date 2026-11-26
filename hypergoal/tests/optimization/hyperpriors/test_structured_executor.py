from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsCapabilityMismatchError,
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.llm.types import (
    CapabilityProfile,
    LLMRequest,
    LLMResponse,
)

pytest.importorskip("jsonschema")


@dataclass
class _FakeGateway:
    capability: CapabilityProfile
    responses: list[dict[str, object]]
    requests: list[LLMRequest] = field(default_factory=list)

    def capability_profile(self) -> CapabilityProfile:
        return self.capability

    def generate_structured(
        self,
        request: LLMRequest,
        response_schema: dict[str, object],
    ) -> LLMResponse:
        _ = response_schema
        self.requests.append(request)
        payload = self.responses.pop(0)
        return LLMResponse(
            content_json=payload,
            finish_reason="stop",
        )


def test_executor_fails_on_capability_mismatch() -> None:
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=False,
        ),
        responses=[],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=500,
    )

    with pytest.raises(HyperpriorsCapabilityMismatchError, match="JSON Schema"):
        executor.generate(request=_request(), response_schema={"type": "object"})


def test_executor_does_not_apply_local_char_preflight_budget() -> None:
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
            max_context_chars=1,
        ),
        responses=[{"value": 1}],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1,
    )
    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
    )

    assert result.response.content_json["value"] == 1
    assert len(gateway.requests) == 1


def test_executor_repairs_once_then_succeeds() -> None:
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        responses=[
            {"value": "bad"},
            {"value": 3},
        ],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=1,
    )
    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
    )

    assert result.repair_attempts == 1
    assert result.response.content_json["value"] == 3
    assert len(gateway.requests) == 2
    assert "repair_attempt" in gateway.requests[1].metadata
    assert "Repair attempt 1" in gateway.requests[1].user_prompt
    assert gateway.requests[1].prompt_id == "hyperpriors.single_chunk"
    assert gateway.requests[1].prompt_version == "actions"


def test_executor_repairs_once_when_post_schema_validator_fails() -> None:
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        responses=[
            {"value": 1},
            {"value": 2},
        ],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=1,
    )

    attempts = {"count": 0}

    def post_schema_validator(payload: dict[str, object]) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise HyperpriorsSchemaValidationError(
                "semantic validation failed: value must be even and >= 2.",
            )
        assert payload["value"] == 2

    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
        post_schema_validator=post_schema_validator,
    )

    assert result.repair_attempts == 1
    assert result.response.content_json["value"] == 2
    assert len(gateway.requests) == 2
    assert "Repair attempt 1" in gateway.requests[1].user_prompt
    assert "semantic validation failed" in gateway.requests[1].user_prompt


def test_executor_returns_final_response_when_partial_acceptance_safe_semantic_error_persists() -> (
    None
):
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        responses=[{"value": 1}],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=0,
    )

    def post_schema_validator(payload: dict[str, object]) -> None:
        _ = payload
        raise HyperpriorsSchemaValidationError(
            "semantic validation failed: one entry is invalid but partial acceptance is safe.",
            details={"partial_acceptance_safe": True},
        )

    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
        post_schema_validator=post_schema_validator,
    )

    assert result.repair_attempts == 0
    assert result.response.content_json["value"] == 1
    assert len(gateway.requests) == 1


def test_executor_repairs_when_gateway_raises_schema_error() -> None:
    @dataclass
    class _FailOnceGateway:
        capability: CapabilityProfile
        response: dict[str, object]
        requests: list[LLMRequest] = field(default_factory=list)
        failed: bool = False

        def capability_profile(self) -> CapabilityProfile:
            return self.capability

        def generate_structured(
            self,
            request: LLMRequest,
            response_schema: dict[str, object],
        ) -> LLMResponse:
            _ = response_schema
            self.requests.append(request)
            if not self.failed:
                self.failed = True
                raise HyperpriorsSchemaValidationError(
                    "LLM response content is not valid JSON.",
                    details={"content_excerpt": "{broken"},
                )
            return LLMResponse(content_json=self.response, finish_reason="stop")

    gateway = _FailOnceGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        response={"value": 3},
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=1,
    )

    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
    )

    assert result.repair_attempts == 1
    assert result.response.content_json["value"] == 3
    assert len(gateway.requests) == 2
    assert "repair_attempt" in gateway.requests[1].metadata


def test_executor_uses_truncation_specific_repair_instruction() -> None:
    @dataclass
    class _FailOnceGateway:
        capability: CapabilityProfile
        response: dict[str, object]
        requests: list[LLMRequest] = field(default_factory=list)
        failed: bool = False

        def capability_profile(self) -> CapabilityProfile:
            return self.capability

        def generate_structured(
            self,
            request: LLMRequest,
            response_schema: dict[str, object],
        ) -> LLMResponse:
            _ = response_schema
            self.requests.append(request)
            if not self.failed:
                self.failed = True
                raise HyperpriorsSchemaValidationError(
                    "LLM response content is not valid JSON.",
                    details={
                        "content_excerpt": "{broken",
                        "likely_truncated": True,
                    },
                )
            return LLMResponse(content_json=self.response, finish_reason="stop")

    gateway = _FailOnceGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        response={"value": 5},
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=1,
    )

    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
    )

    assert result.repair_attempts == 1
    assert result.response.content_json["value"] == 5
    assert len(gateway.requests) == 2
    assert "appears truncated or incomplete" in gateway.requests[1].user_prompt


def test_executor_repairs_up_to_limit_from_original_request() -> None:
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        responses=[
            {"value": "bad-1"},
            {"value": "bad-2"},
            {"value": "bad-3"},
            {"value": 7},
        ],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=3,
    )
    result = executor.generate(
        request=_request(),
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
    )

    assert result.repair_attempts == 3
    assert result.response.content_json["value"] == 7
    assert len(gateway.requests) == 4
    for attempt, repair_request in enumerate(gateway.requests[1:], start=1):
        assert repair_request.user_prompt.startswith("user prompt\n\n")
        assert repair_request.user_prompt.count("Repair attempt") == 1
        assert f"Repair attempt {attempt}." in repair_request.user_prompt
        assert repair_request.metadata["repair_attempt"] == str(attempt)


def test_executor_raises_schema_error_when_repairs_exhausted() -> None:
    gateway = _FakeGateway(
        capability=CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
        ),
        responses=[{"value": "still-bad"}],
    )
    executor = StructuredOutputExecutor(
        gateway=gateway,
        require_structured_outputs=True,
        require_json_schema=True,
        max_prompt_chars=1000,
        max_repair_attempts=0,
    )

    with pytest.raises(HyperpriorsSchemaValidationError) as exc:
        executor.generate(
            request=_request(),
            response_schema={
                "type": "object",
                "required": ["value"],
                "properties": {"value": {"type": "integer"}},
            },
        )
    assert "validation_errors" in exc.value.details


def _request() -> LLMRequest:
    return LLMRequest(
        run_id="r1",
        generation=0,
        model="mistral",
        system_prompt="sys",
        user_prompt="user prompt",
        max_output_tokens=32,
        temperature=0.0,
        seed=42,
        timeout_s=5.0,
        prompt_id="hyperpriors.single_chunk",
        prompt_version="actions",
    )
