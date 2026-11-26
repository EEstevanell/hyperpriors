"""Strategy-agnostic structured output execution for Hyperpriors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import json

from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsCapabilityMismatchError,
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.llm.types import (
    LLMGateway,
    LLMRequest,
    LLMResponse,
)


@dataclass(frozen=True, slots=True)
class StructuredExecutionResult:
    """Successful structured execution payload."""

    response: LLMResponse
    repair_attempts: int


class StructuredOutputExecutor:
    """Enforces capability and strict schema validation."""

    def __init__(
        self,
        *,
        gateway: LLMGateway,
        require_structured_outputs: bool,
        require_json_schema: bool,
        max_prompt_chars: int | None,
        max_repair_attempts: int = 1,
    ) -> None:
        if max_repair_attempts < 0:
            raise ValueError("max_repair_attempts must be >= 0.")
        self._gateway = gateway
        self._require_structured_outputs = require_structured_outputs
        self._require_json_schema = require_json_schema
        self._max_prompt_chars = max_prompt_chars
        self._max_repair_attempts = max_repair_attempts

    def generate(
        self,
        *,
        request: LLMRequest,
        response_schema: dict[str, object],
        post_schema_validator: Callable[[dict[str, object]], None] | None = None,
    ) -> StructuredExecutionResult:
        """Generate one schema-validated structured response."""

        self._validate_capabilities()

        # Each repair re-sends the original request plus only the latest error,
        # so the prompt does not grow with every attempt.
        current_request = request
        for repair_attempt in range(self._max_repair_attempts + 1):
            try:
                response = self._gateway.generate_structured(
                    current_request, response_schema
                )
            except HyperpriorsSchemaValidationError as exc:
                _ensure_schema_error_excerpt(exc, fallback=exc.raw_content)
                if repair_attempt >= self._max_repair_attempts:
                    raise
                current_request = _build_repair_request(
                    request=request,
                    validation_error=exc,
                    repair_attempt=repair_attempt + 1,
                )
                continue
            try:
                validate_payload_against_schema(
                    payload=response.content_json,
                    schema=response_schema,
                )
            except HyperpriorsSchemaValidationError as exc:
                if exc.raw_content is None:
                    exc.raw_content = response.raw_content or json.dumps(
                        response.content_json, sort_keys=True
                    )
                _ensure_schema_error_excerpt(exc, fallback=exc.raw_content)
                if repair_attempt >= self._max_repair_attempts:
                    raise
                current_request = _build_repair_request(
                    request=request,
                    validation_error=exc,
                    repair_attempt=repair_attempt + 1,
                )
                continue
            if post_schema_validator is not None:
                try:
                    post_schema_validator(response.content_json)
                except HyperpriorsSchemaValidationError as exc:
                    if exc.raw_content is None:
                        exc.raw_content = response.raw_content or json.dumps(
                            response.content_json, sort_keys=True
                        )
                    _ensure_schema_error_excerpt(exc, fallback=exc.raw_content)
                    if repair_attempt >= self._max_repair_attempts:
                        if _can_return_response_after_post_schema_validation_failure(
                            exc
                        ):
                            return StructuredExecutionResult(
                                response=response,
                                repair_attempts=repair_attempt,
                            )
                        raise
                    current_request = _build_repair_request(
                        request=request,
                        validation_error=exc,
                        repair_attempt=repair_attempt + 1,
                    )
                    continue
            return StructuredExecutionResult(
                response=response,
                repair_attempts=repair_attempt,
            )

        raise RuntimeError("Unreachable: loop exits via return or raise.")

    def _validate_capabilities(self) -> None:
        capability = self._gateway.capability_profile()
        if (
            self._require_structured_outputs
            and not capability.supports_structured_outputs
        ):
            raise HyperpriorsCapabilityMismatchError(
                "Endpoint/model does not support structured outputs but "
                "`llm.require_structured_outputs=true`.",
                details={
                    "supports_structured_outputs": capability.supports_structured_outputs,
                    "backend_name": capability.backend_name,
                },
            )
        if self._require_json_schema and not capability.supports_json_schema:
            raise HyperpriorsCapabilityMismatchError(
                "Endpoint/model does not support JSON Schema but "
                "`llm.require_json_schema=true`.",
                details={
                    "supports_json_schema": capability.supports_json_schema,
                    "backend_name": capability.backend_name,
                },
            )


def _build_repair_request(
    *,
    request: LLMRequest,
    validation_error: HyperpriorsSchemaValidationError,
    repair_attempt: int,
) -> LLMRequest:
    validation_errors = validation_error.details.get("validation_errors")
    first_error_message = "unknown_schema_validation_error"
    if isinstance(validation_errors, list) and len(validation_errors) > 0:
        first_error = validation_errors[0]
        if isinstance(first_error, dict):
            raw_message = first_error.get("message")
            if isinstance(raw_message, str) and raw_message.strip():
                first_error_message = raw_message.strip()
    elif str(validation_error).strip():
        first_error_message = str(validation_error).strip()

    if _is_truncation_like_validation_error(validation_error):
        repair_instruction = (
            "\n\nThe previous JSON output appears truncated or incomplete. "
            f"Repair attempt {repair_attempt}. "
            f"First validation error: {first_error_message}. "
            "Re-emit the complete JSON object from scratch, ensuring all strings, "
            "arrays, and objects are fully closed. "
            "Return only one JSON object that strictly satisfies the schema."
        )
    else:
        repair_instruction = (
            "\n\nThe previous JSON output failed schema validation. "
            f"Repair attempt {repair_attempt}. "
            f"First validation error: {first_error_message}. "
            "Return only one JSON object that strictly satisfies the schema."
        )
    excerpt = validation_error.details.get("content_excerpt")
    if isinstance(excerpt, str) and excerpt.strip():
        excerpt_short = excerpt.strip()
        if len(excerpt_short) > 400:
            excerpt_short = excerpt_short[:400]
        repair_instruction += f" Previous output excerpt: {excerpt_short!r}."
    metadata = dict(request.metadata)
    metadata["repair_attempt"] = str(repair_attempt)
    return LLMRequest(
        run_id=request.run_id,
        generation=request.generation,
        model=request.model,
        system_prompt=request.system_prompt,
        user_prompt=request.user_prompt + repair_instruction,
        max_output_tokens=request.max_output_tokens,
        temperature=request.temperature,
        seed=request.seed,
        timeout_s=request.timeout_s,
        prompt_id=request.prompt_id,
        prompt_version=request.prompt_version,
        metadata=metadata,
        reasoning_effort=request.reasoning_effort,
    )


def _ensure_schema_error_excerpt(
    error: HyperpriorsSchemaValidationError, *, fallback: str | None
) -> None:
    excerpt = error.details.get("content_excerpt")
    if isinstance(excerpt, str) and excerpt.strip():
        return
    if not isinstance(fallback, str) or not fallback.strip():
        return
    trimmed = fallback.strip()
    if len(trimmed) > 400:
        trimmed = trimmed[:400]
    error.details["content_excerpt"] = trimmed


def _is_truncation_like_validation_error(
    error: HyperpriorsSchemaValidationError,
) -> bool:
    likely_truncated = error.details.get("likely_truncated")
    if isinstance(likely_truncated, bool):
        return likely_truncated
    return False


def _can_return_response_after_post_schema_validation_failure(
    error: HyperpriorsSchemaValidationError,
) -> bool:
    partial_acceptance_safe = error.details.get("partial_acceptance_safe")
    return isinstance(partial_acceptance_safe, bool) and partial_acceptance_safe
