"""OpenAI-compatible adapter for Hyperpriors shared LLM gateway."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import importlib
import json
import re
import time
from typing import Protocol, cast

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsAuthenticationError,
    HyperpriorsCapabilityMismatchError,
    HyperpriorsContextBudgetExceededError,
    HyperpriorsLLMError,
    HyperpriorsSchemaValidationError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    TransportRecoveryAction,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.registry import (
    get_provider_profile,
)
from hypergoal.optimization.hyperpriors.llm.types import (
    CapabilityProfile,
    LLMGateway,
    LLMRequest,
    LLMResponse,
)

_NO_AUTH_API_KEY_SENTINEL = "hypergoal-no-auth"
_MALFORMED_RESPONSE_ENVELOPE_KIND = "malformed_response_envelope"
_FIREWORKS_UNKNOWN_TRANSPORT_RETRY_REASON = "fireworks_unknown_transport_default"
_AUTH_ERROR_TYPES = frozenset(
    {
        "authentication_error",
        "invalid_api_key",
        "permission_denied",
        "permission_denied_error",
        "unauthorized",
    }
)
_INVALID_REQUEST_ERROR_TYPES = frozenset(
    {
        "bad_request",
        "bad_request_error",
        "invalid_request",
        "invalid_request_error",
    }
)
_PROVIDER_LIMIT_ERROR_TYPES = frozenset(
    {
        "account_deactivated",
        "account_disabled",
        "account_suspended",
        "billing_hard_limit_reached",
        "insufficient_credits",
        "insufficient_quota",
        "out_of_credits",
        "payment_required",
        "quota_exhausted",
    }
)
_PROVIDER_LIMIT_MARKERS = (
    "account deactivated",
    "account disabled",
    "account suspended",
    "billing hard limit",
    "billing limit",
    "credits exhausted",
    "exceeded your current quota",
    "failure to pay",
    "insufficient credits",
    "is suspended",
    "out of credits",
    "please check your plan and billing",
    "quota exhausted",
    "quota exceeded",
    "spending limit",
)
_MARKDOWN_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n(?P<body>[\s\S]*?)\n```\s*$",
    flags=re.IGNORECASE,
)


class OpenAIClient(Protocol):
    """Protocol boundary used to keep adapter tests network-free."""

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
        """Execute one OpenAI-compatible chat-completions request."""


@dataclass(frozen=True, slots=True)
class _MappedErrorDetails:
    message: str
    error_type: str
    status_code: int | None
    retryable: bool
    exception_type: str
    retry_after_s: float | None


@dataclass(frozen=True, slots=True)
class _RecoverableTransportError(Exception):
    error: HyperpriorsLLMError
    recovery_action: TransportRecoveryAction


@dataclass(slots=True)
class _RequestAttemptState:
    initial_credential_slot: int | None
    tried_credential_slots: list[int] = field(default_factory=list)
    credential_rotation_count: int = 0
    pool_retry_cycle_count: int = 0
    rate_limit_wait_count: int = 0
    rate_limit_wait_seconds_total: float = 0.0

    def record_attempt(self, credential_slot: int | None) -> None:
        if credential_slot is not None:
            self.tried_credential_slots.append(credential_slot)

    def record_rotation(self) -> None:
        self.credential_rotation_count += 1

    def record_wait(self, seconds: float) -> None:
        self.rate_limit_wait_count += 1
        self.rate_limit_wait_seconds_total += seconds

    def next_cycle(self) -> None:
        self.pool_retry_cycle_count += 1


ClientFactory = Callable[[str, int | None], OpenAIClient]
SleepFn = Callable[[float], None]


class SDKOpenAIClient(OpenAIClient):
    """Official OpenAI SDK-backed client path for OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
        api_key: str,
    ) -> None:
        openai_module = _import_openai()
        openai_factory = getattr(openai_module, "OpenAI", None)
        if not callable(openai_factory):
            raise HyperpriorsTransportError(
                "OpenAI SDK does not expose a callable `OpenAI` client.",
            )
        self._client = openai_factory(
            api_key=api_key,
            base_url=runtime_config.endpoint_url,
            max_retries=0,
            timeout=runtime_config.timeout_s,
        )

    @property
    def models(self) -> object | None:
        """Expose SDK models API for provider capability discovery paths."""

        return getattr(self._client, "models", None)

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
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens
        if isinstance(request_overrides, Mapping) and request_overrides:
            # OpenAI SDK chat.completions.create validates top-level kwargs; provider-
            # specific fields must be sent via `extra_body`.
            payload["extra_body"] = dict(request_overrides)
        if isinstance(response_format, dict):
            payload["response_format"] = response_format
        if seed is not None:
            payload["seed"] = seed
        if metadata:
            payload["metadata"] = dict(metadata)
        return self._client.chat.completions.create(
            timeout=timeout_s,
            **payload,
        )


class OpenAICompatibleAdapter(LLMGateway):
    """Schema-constrained OpenAI-compatible gateway implementation."""

    def __init__(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
        capability: CapabilityProfile,
        client: OpenAIClient | None = None,
        client_factory: ClientFactory | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        self._runtime_config = runtime_config
        self._capability = capability
        self._profile = get_provider_profile(runtime_config.provider_profile)
        self._resolved_capability: CapabilityProfile = capability
        self._client_factory = (
            client_factory if client_factory is not None else self._build_sdk_client
        )
        self._active_credential_slot = runtime_config.initial_credential_slot()
        self._clients_by_slot: dict[int | None, OpenAIClient] = {}
        self._sleep_fn: SleepFn = sleep_fn if sleep_fn is not None else time.sleep
        if client is not None:
            self._clients_by_slot[self._active_credential_slot] = client

    def capability_profile(self) -> CapabilityProfile:
        """Return static adapter capability profile."""
        resolved_capability = self._resolved_capability
        if resolved_capability.max_context_chars is not None:
            return resolved_capability

        discovered_context_chars = self._discover_model_context_chars()
        updated_capability = _replace_capability_context_chars(
            capability=resolved_capability,
            max_context_chars=discovered_context_chars,
        )
        self._resolved_capability = updated_capability
        return updated_capability

    def generate_structured(
        self,
        request: LLMRequest,
        response_schema: dict[str, object],
    ) -> LLMResponse:
        """Send one strict JSON-schema constrained request."""

        attempt_state = _RequestAttemptState(
            initial_credential_slot=self._active_credential_slot
        )
        cycle_start_slot = self._active_credential_slot

        while True:
            slot_order = self._runtime_config.credential_slot_order(
                active_slot=cycle_start_slot
            )
            last_recoverable_error: HyperpriorsLLMError | None = None
            cycle_recoverable_errors: list[HyperpriorsLLMError] = []
            cycle_can_wait_and_retry = False

            for index, credential_slot in enumerate(slot_order):
                attempt_state.record_attempt(credential_slot)
                try:
                    response = self._generate_with_retry_policy(
                        request=request,
                        response_schema=response_schema,
                        credential_slot=credential_slot,
                    )
                except _RecoverableTransportError as exc:
                    last_recoverable_error = exc.error
                    cycle_recoverable_errors.append(exc.error)
                    if exc.recovery_action == "wait_and_retry_pool":
                        cycle_can_wait_and_retry = True
                    if index + 1 < len(slot_order):
                        attempt_state.record_rotation()
                        continue
                    break
                except HyperpriorsLLMError as exc:
                    raise _finalize_request_error(
                        error=exc,
                        attempt_state=attempt_state,
                        active_credential_slot=credential_slot,
                    ) from exc

                if credential_slot is not None:
                    self._active_credential_slot = credential_slot
                return _annotate_response_with_request_metadata(
                    response=response,
                    credential_slot=credential_slot,
                    attempt_state=attempt_state,
                )

            if last_recoverable_error is None:
                error = HyperpriorsTransportError(
                    "LLM request failed before any credential slot could be attempted.",
                    details={"provider_profile": self._runtime_config.provider_profile},
                )
                raise _finalize_request_error(
                    error=error,
                    attempt_state=attempt_state,
                    active_credential_slot=cycle_start_slot,
                )

            if not cycle_can_wait_and_retry:
                # Every credential slot failed with an error that waiting
                # cannot recover (suspension, quota, arbitrary API failure):
                # the pool is exhausted, so surface the last failure.
                raise _finalize_request_error(
                    error=last_recoverable_error,
                    attempt_state=attempt_state,
                    active_credential_slot=slot_order[-1],
                    pool_exhausted=True,
                )

            cooldown_s = _determine_cooldown_seconds(
                errors=cycle_recoverable_errors,
                fallback_seconds=self._runtime_config.rate_limit_cooldown_s,
            )
            total_wait = attempt_state.rate_limit_wait_seconds_total + cooldown_s
            if total_wait > self._runtime_config.rate_limit_max_wait_s:
                raise _build_max_wait_exhausted_error(
                    error=last_recoverable_error,
                    attempt_state=attempt_state,
                    active_credential_slot=slot_order[-1],
                    attempted_cooldown_s=cooldown_s,
                ) from last_recoverable_error

            self._sleep_fn(cooldown_s)
            attempt_state.record_wait(cooldown_s)
            attempt_state.next_cycle()
            cycle_start_slot = self._runtime_config.initial_credential_slot()

    def _generate_with_retry_policy(
        self,
        *,
        request: LLMRequest,
        response_schema: dict[str, object],
        credential_slot: int | None,
    ) -> LLMResponse:
        attempts = self._runtime_config.max_retries + 1

        for attempt in range(attempts):
            try:
                return self._generate_once(
                    request=request,
                    response_schema=response_schema,
                    credential_slot=credential_slot,
                )
            except HyperpriorsAuthenticationError as exc:
                # A rejected credential cannot succeed on retry with the same
                # key: hand the slot back so the pool rotates to the next one.
                raise _RecoverableTransportError(
                    error=exc,
                    recovery_action="rotate_credential",
                ) from exc
            except HyperpriorsTransportError as exc:
                recovery_action = self._profile.classify_transport_error(
                    error=exc,
                    runtime_config=self._runtime_config,
                )
                if recovery_action == "wait_and_retry_pool":
                    raise _RecoverableTransportError(
                        error=exc,
                        recovery_action=recovery_action,
                    ) from exc
                retryable = bool(exc.details.get("retryable", False))
                if retryable and attempt + 1 < attempts:
                    continue
                final_error: HyperpriorsTransportError = exc
                if retryable:
                    details = dict(exc.details)
                    details["attempts"] = int(attempts)
                    details["exhausted_retries"] = True
                    final_error = HyperpriorsTransportError(
                        f"LLM request failed after {attempts} attempts: {exc}",
                        details=details,
                        raw_content=exc.raw_content,
                    )
                if recovery_action == "rotate_credential":
                    raise _RecoverableTransportError(
                        error=final_error,
                        recovery_action=recovery_action,
                    ) from exc
                if final_error is exc:
                    raise
                raise final_error from exc
            except HyperpriorsLLMError:
                raise

        raise AssertionError("Unreachable: attempts loop exits via return or raise.")

    def _generate_once(
        self,
        *,
        request: LLMRequest,
        response_schema: dict[str, object],
        credential_slot: int | None,
    ) -> LLMResponse:
        response_format: dict[str, object] | None = None
        if self._runtime_config.require_structured_outputs:
            schema_for_response_format = response_schema
            if self._runtime_config.require_json_schema:
                schema_for_response_format = (
                    self._profile.normalize_schema_for_response_format(
                        schema=response_schema
                    )
                )
            response_format = _build_response_format(
                response_schema=schema_for_response_format,
                require_json_schema=self._runtime_config.require_json_schema,
            )
            if (
                response_format.get("type") == "json_object"
                and self._runtime_config.provider_profile == "lmstudio"
            ):
                # LM Studio's OpenAI endpoint expects `json_schema` or `text`.
                response_format = {"type": "text"}

        request_overrides = self._profile.request_payload_overrides(
            runtime_config=self._runtime_config
        )
        if request.reasoning_effort is not None:
            # Sent through `extra_body` like the profile overrides; a provider that
            # does not accept it rejects the request rather than ignoring it.
            request_overrides = {
                **request_overrides,
                "reasoning_effort": request.reasoning_effort,
            }

        client_api_key = _resolve_client_api_key(
            runtime_config=self._runtime_config,
            capability=self._capability,
            credential_slot=credential_slot,
        )
        client = self._client_for_request(
            client_api_key=client_api_key,
            credential_slot=credential_slot,
        )

        try:
            raw_response = client.create_chat_completion(
                model=request.model,
                messages=[
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": request.user_prompt},
                ],
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
                response_format=response_format,
                seed=request.seed,
                metadata=request.metadata,
                timeout_s=request.timeout_s,
                request_overrides=request_overrides,
            )
        except HyperpriorsLLMError:
            raise
        except Exception as exc:
            raise _map_sdk_exception(
                exc,
                provider_profile=self._runtime_config.provider_profile,
            ) from exc

        return _parse_openai_response(
            raw_response,
            provider_profile=self._runtime_config.provider_profile,
        )

    def _client_for_request(
        self,
        *,
        client_api_key: str,
        credential_slot: int | None,
    ) -> OpenAIClient:
        cached_client = self._clients_by_slot.get(credential_slot)
        if cached_client is not None:
            return cached_client
        client = self._client_factory(client_api_key, credential_slot)
        self._clients_by_slot[credential_slot] = client
        return client

    def _build_sdk_client(
        self, api_key: str, credential_slot: int | None
    ) -> OpenAIClient:
        _ = credential_slot
        return SDKOpenAIClient(
            runtime_config=self._runtime_config,
            api_key=api_key,
        )

    def _discover_model_context_chars(self) -> int:
        """Discover context limit using explicit provider profile rules.

        Discovery issues real provider API calls, so it follows the same
        credential-rotation contract as generation: any API error rotates to
        the next key, and the typed last error is raised only after every
        slot has been tried.
        """
        slot_order = self._runtime_config.credential_slot_order(
            active_slot=self._active_credential_slot
        )
        last_error: HyperpriorsLLMError | None = None
        tried_slots: list[int | None] = []

        for credential_slot in slot_order:
            tried_slots.append(credential_slot)
            client_api_key = _resolve_client_api_key(
                runtime_config=self._runtime_config,
                capability=self._capability,
                credential_slot=credential_slot,
            )
            client = self._client_for_request(
                client_api_key=client_api_key,
                credential_slot=credential_slot,
            )
            try:
                context_chars = self._profile.discover_context_chars(
                    client=client,
                    runtime_config=self._runtime_config,
                )
            except HyperpriorsLLMError as exc:
                last_error = exc
                continue
            except Exception as exc:
                last_error = _map_sdk_exception(
                    exc,
                    provider_profile=self._runtime_config.provider_profile,
                )
                continue
            if credential_slot is not None:
                self._active_credential_slot = credential_slot
            return context_chars

        assert last_error is not None
        last_error.details.setdefault("discovery_stage", "context_discovery")
        last_error.details["tried_credential_slots"] = list(tried_slots)
        last_error.details["pool_exhausted"] = True
        raise last_error


def _replace_capability_context_chars(
    *,
    capability: CapabilityProfile,
    max_context_chars: int,
) -> CapabilityProfile:
    return CapabilityProfile(
        supports_structured_outputs=capability.supports_structured_outputs,
        supports_json_schema=capability.supports_json_schema,
        requires_api_key=capability.requires_api_key,
        max_context_chars=max_context_chars,
        backend_name=capability.backend_name,
    )


def _resolve_client_api_key(
    *,
    runtime_config: HyperpriorsLLMRuntimeConfig,
    capability: CapabilityProfile,
    credential_slot: int | None,
) -> str:
    resolved_api_key = runtime_config.resolve_api_key_for_slot(
        credential_slot=credential_slot
    )
    if isinstance(resolved_api_key, str) and resolved_api_key.strip():
        return resolved_api_key

    if capability.requires_api_key:
        return runtime_config.require_credentials()

    # The OpenAI SDK requires an API key value even for local no-auth endpoints.
    return _NO_AUTH_API_KEY_SENTINEL


def _annotate_response_with_request_metadata(
    *,
    response: LLMResponse,
    credential_slot: int | None,
    attempt_state: _RequestAttemptState,
) -> LLMResponse:
    return LLMResponse(
        content_json=response.content_json,
        finish_reason=response.finish_reason,
        usage=response.usage,
        raw_id=response.raw_id,
        raw_content=response.raw_content,
        credential_slot=credential_slot,
        credential_rotation_count=attempt_state.credential_rotation_count,
        tried_credential_slots=tuple(attempt_state.tried_credential_slots),
        rate_limit_wait_count=attempt_state.rate_limit_wait_count,
        rate_limit_wait_seconds_total=attempt_state.rate_limit_wait_seconds_total,
        pool_retry_cycle_count=attempt_state.pool_retry_cycle_count,
    )


def _build_max_wait_exhausted_error(
    *,
    error: HyperpriorsLLMError,
    attempt_state: _RequestAttemptState,
    active_credential_slot: int | None,
    attempted_cooldown_s: float,
) -> HyperpriorsTransportError:
    max_wait_error = HyperpriorsTransportError(
        (
            "LLM request exceeded the configured rate-limit wait budget after "
            f"{len(attempt_state.tried_credential_slots)} attempts: {error}"
        ),
        details=dict(error.details),
        raw_content=getattr(error, "raw_content", None),
    )
    max_wait_error.details["attempted_cooldown_s"] = attempted_cooldown_s
    return cast(
        HyperpriorsTransportError,
        _finalize_request_error(
            error=max_wait_error,
            attempt_state=attempt_state,
            active_credential_slot=active_credential_slot,
            pool_exhausted=True,
            max_wait_exhausted=True,
        ),
    )


def _finalize_request_error(
    *,
    error: HyperpriorsLLMError,
    attempt_state: _RequestAttemptState,
    active_credential_slot: int | None,
    pool_exhausted: bool = False,
    max_wait_exhausted: bool = False,
) -> HyperpriorsLLMError:
    error.details["initial_credential_slot"] = attempt_state.initial_credential_slot
    error.details["active_credential_slot"] = active_credential_slot
    error.details["tried_credential_slots"] = list(attempt_state.tried_credential_slots)
    error.details["credential_rotation_count"] = attempt_state.credential_rotation_count
    error.details["pool_retry_cycle_count"] = attempt_state.pool_retry_cycle_count
    error.details["rate_limit_wait_count"] = attempt_state.rate_limit_wait_count
    error.details["rate_limit_wait_seconds_total"] = (
        attempt_state.rate_limit_wait_seconds_total
    )
    error.details["pool_exhausted"] = pool_exhausted
    error.details["max_wait_exhausted"] = max_wait_exhausted
    error.details.setdefault(
        "attempts",
        len(attempt_state.tried_credential_slots),
    )
    return error


def _determine_cooldown_seconds(
    *,
    errors: list[HyperpriorsLLMError],
    fallback_seconds: float,
) -> float:
    retry_after_candidates: list[float] = []
    for error in errors:
        retry_after = error.details.get("retry_after_s")
        if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool):
            if retry_after > 0:
                retry_after_candidates.append(float(retry_after))
    if retry_after_candidates:
        return max(retry_after_candidates)
    return fallback_seconds


def _map_sdk_exception(exc: Exception, *, provider_profile: str) -> HyperpriorsLLMError:
    details = _extract_mapped_error_details(exc)
    mapped_details: dict[str, object] = {
        "status_code": details.status_code,
        "error_type": details.error_type,
        "retryable": details.retryable,
        "exception_type": details.exception_type,
        "provider_profile": provider_profile,
    }
    if details.retry_after_s is not None:
        mapped_details["retry_after_s"] = details.retry_after_s
    if _looks_like_authentication_failure(
        status_code=details.status_code,
        message=details.message,
        error_type=details.error_type,
        exception_type=details.exception_type,
    ):
        return HyperpriorsAuthenticationError(details.message, details=mapped_details)
    if _looks_like_context_overflow(
        message=details.message,
        error_type=details.error_type,
    ):
        return HyperpriorsContextBudgetExceededError(
            details.message, details=mapped_details
        )
    if details.status_code in {None, 400} and _looks_like_capability_mismatch(
        message=details.message,
        error_type=details.error_type,
    ):
        return HyperpriorsCapabilityMismatchError(
            details.message, details=mapped_details
        )
    if _is_fireworks_unknown_transport_default_retryable(
        provider_profile=provider_profile,
        details=details,
    ):
        mapped_details["retryable"] = True
        mapped_details["retryable_reason"] = _FIREWORKS_UNKNOWN_TRANSPORT_RETRY_REASON
    return HyperpriorsTransportError(details.message, details=mapped_details)


def _is_fireworks_unknown_transport_default_retryable(
    *,
    provider_profile: str,
    details: _MappedErrorDetails,
) -> bool:
    if provider_profile != "fireworks":
        return False
    if details.status_code is not None or details.retryable:
        return False
    if _looks_like_authentication_failure(
        status_code=details.status_code,
        message=details.message,
        error_type=details.error_type,
        exception_type=details.exception_type,
    ):
        return False
    if _looks_like_context_overflow(
        message=details.message,
        error_type=details.error_type,
    ):
        return False
    if _looks_like_capability_mismatch(
        message=details.message,
        error_type=details.error_type,
    ):
        return False
    if _looks_like_invalid_request_failure(
        message=details.message,
        error_type=details.error_type,
    ):
        return False
    if _looks_like_provider_limit_failure(
        message=details.message,
        error_type=details.error_type,
    ):
        return False
    return True


def _extract_mapped_error_details(exc: Exception) -> _MappedErrorDetails:
    status_code = _extract_status_code(exc)
    message = str(exc).strip() or "OpenAI SDK request failed."
    error_type = type(exc).__name__
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        error_payload = body.get("error")
        if isinstance(error_payload, Mapping):
            raw_message = error_payload.get("message")
            raw_type = error_payload.get("type")
            if isinstance(raw_message, str) and raw_message.strip():
                message = raw_message.strip()
            if isinstance(raw_type, str) and raw_type.strip():
                error_type = raw_type.strip()

    retryable = _is_retryable_exception(exc)
    if isinstance(status_code, int):
        retryable = retryable or _is_retryable_status(status_code)

    return _MappedErrorDetails(
        message=message,
        error_type=error_type,
        status_code=status_code,
        retryable=retryable,
        exception_type=type(exc).__name__,
        retry_after_s=_extract_retry_after_seconds(exc),
    )


def _is_retryable_exception(exc: Exception) -> bool:
    for candidate in _iter_exception_chain(exc):
        exception_name = type(candidate).__name__.lower()
        if exception_name in {"apiconnectionerror", "ratelimiterror"}:
            return True
        if "timeout" in exception_name:
            return True

        message = str(candidate).strip().lower()
        if "timed out" in message or "timeout" in message:
            return True
    return False


def _iter_exception_chain(exc: Exception) -> Iterator[BaseException]:
    seen_ids: set[int] = set()
    current: BaseException | None = exc
    while current is not None:
        current_id = id(current)
        if current_id in seen_ids:
            break
        seen_ids.add(current_id)
        yield current
        next_exc = current.__cause__
        if next_exc is None:
            next_exc = current.__context__
        current = next_exc


def _extract_status_code(exc: Exception) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    response = getattr(exc, "response", None)
    if response is not None:
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int):
            return response_status
    return None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw_value = _extract_header_value(getattr(response, "headers", None), "Retry-After")
    return _parse_retry_after_header(raw_value)


def _extract_header_value(headers: object, header_name: str) -> object | None:
    if isinstance(headers, Mapping):
        target = header_name.lower()
        for key, value in headers.items():
            if str(key).strip().lower() == target:
                return value
    return None


def _parse_retry_after_header(raw_value: object) -> float | None:
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        parsed_seconds = float(raw_value)
        return parsed_seconds if parsed_seconds >= 0 else None
    if not isinstance(raw_value, str):
        return None
    stripped = raw_value.strip()
    if not stripped:
        return None
    try:
        parsed_seconds = float(stripped)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(stripped)
        except (TypeError, ValueError, IndexError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
    return parsed_seconds if parsed_seconds >= 0 else None


def _parse_openai_response(
    raw_response: object,
    *,
    provider_profile: str,
) -> LLMResponse:
    if isinstance(raw_response, str):
        raise _build_malformed_response_envelope_error(
            raw_response=raw_response,
            provider_profile=provider_profile,
            message=(
                "LLM response envelope is malformed: provider returned a bare string."
            ),
        )

    choices = _normalize_choices(_read_field(raw_response, "choices"))
    if len(choices) == 0:
        raise _build_malformed_response_envelope_error(
            raw_response=raw_response,
            provider_profile=provider_profile,
            message=("LLM response envelope is malformed: missing or empty `choices`."),
        )

    first_choice = choices[0]
    message = _read_field(first_choice, "message")
    if message is None:
        raise HyperpriorsSchemaValidationError(
            "LLM response is missing `choices[0].message` object.",
        )

    raw_content = _read_field(message, "content")
    raw_finish_reason = _read_field(first_choice, "finish_reason")
    finish_reason = (
        raw_finish_reason.strip()
        if isinstance(raw_finish_reason, str) and raw_finish_reason.strip()
        else None
    )
    parsed_json = _decode_message_content(
        raw_content,
        finish_reason=finish_reason,
    )
    finish = finish_reason or "unknown"

    usage = _parse_usage(_read_field(raw_response, "usage"))
    raw_id = _read_field(raw_response, "id")

    raw_content_str = raw_content if isinstance(raw_content, str) else None
    return LLMResponse(
        content_json=parsed_json,
        finish_reason=finish,
        usage=usage,
        raw_id=raw_id if isinstance(raw_id, str) else None,
        raw_content=raw_content_str,
    )


def _build_malformed_response_envelope_error(
    *,
    raw_response: object,
    provider_profile: str,
    message: str,
) -> HyperpriorsTransportError:
    raw_content = _stringify_raw_response(raw_response)
    return HyperpriorsTransportError(
        message,
        details={
            "transport_error_kind": _MALFORMED_RESPONSE_ENVELOPE_KIND,
            "provider_profile": provider_profile,
            "response_type": type(raw_response).__name__,
            "content_excerpt": _content_excerpt(raw_content),
            "content_length": len(raw_content),
            "retryable": provider_profile == "fireworks",
        },
        raw_content=raw_content,
    )


def _content_excerpt(content: str, *, limit: int = 400) -> str:
    if len(content) <= limit:
        return content
    return content[:limit]


def _stringify_raw_response(raw_response: object) -> str:
    if isinstance(raw_response, str):
        return raw_response
    try:
        return json.dumps(_to_jsonable(raw_response), sort_keys=True)
    except (TypeError, ValueError):
        return repr(raw_response)


def _to_jsonable(value: object, *, depth: int = 6) -> object:
    if depth < 0:
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _to_jsonable(item, depth=depth - 1) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item, depth=depth - 1) for item in value]

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        return _to_jsonable(dumped, depth=depth - 1)

    dict_method = getattr(value, "dict", None)
    if callable(dict_method):
        dumped = dict_method()
        return _to_jsonable(dumped, depth=depth - 1)

    if hasattr(value, "__dict__"):
        return {
            str(key): _to_jsonable(item, depth=depth - 1)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    return repr(value)


def _normalize_choices(raw_choices: object) -> list[object]:
    if isinstance(raw_choices, list):
        return raw_choices
    if isinstance(raw_choices, tuple):
        return list(raw_choices)
    return []


def _read_field(container: object, name: str) -> object:
    if isinstance(container, Mapping):
        return container.get(name)
    return getattr(container, name, None)


def _decode_message_content(
    raw_content: object, *, finish_reason: str | None = None
) -> dict[str, object]:
    if isinstance(raw_content, dict):
        return cast(dict[str, object], raw_content)

    content_text: str
    if isinstance(raw_content, str):
        content_text = raw_content
    elif isinstance(raw_content, list):
        text_segments: list[str] = []
        for item in raw_content:
            maybe_text = _read_field(item, "text")
            if isinstance(maybe_text, str):
                text_segments.append(maybe_text)
        content_text = "".join(text_segments)
    else:
        raise HyperpriorsSchemaValidationError(
            "LLM response content is not JSON text.",
            details={"content_type": type(raw_content).__name__},
        )

    parse_text = content_text
    try:
        decoded = json.loads(parse_text)
    except json.JSONDecodeError as exc:
        parse_error = exc
        fence_unwrapped = _unwrap_markdown_json_fence(content_text)
        if fence_unwrapped is not None:
            parse_text = fence_unwrapped
            try:
                decoded = json.loads(parse_text)
            except json.JSONDecodeError as fenced_exc:
                parse_error = fenced_exc
            else:
                if isinstance(decoded, dict):
                    return cast(dict[str, object], decoded)
        excerpt = content_text
        if len(excerpt) > 400:
            excerpt = excerpt[:400]
        raise HyperpriorsSchemaValidationError(
            "LLM response content is not valid JSON.",
            details={
                "content_excerpt": excerpt,
                "content_length": len(content_text),
                "parse_error_message": parse_error.msg,
                "parse_error_pos": int(parse_error.pos),
                "finish_reason": finish_reason,
                "likely_truncated": _is_likely_truncated_parse_error(
                    parse_error=parse_error,
                    content_text=parse_text,
                    finish_reason=finish_reason,
                ),
            },
            raw_content=content_text,
        ) from exc

    if not isinstance(decoded, dict):
        excerpt = content_text
        if len(excerpt) > 400:
            excerpt = excerpt[:400]
        raise HyperpriorsSchemaValidationError(
            "LLM response JSON must be an object.",
            details={
                "decoded_type": type(decoded).__name__,
                "content_excerpt": excerpt,
                "content_length": len(content_text),
            },
            raw_content=content_text,
        )
    return cast(dict[str, object], decoded)


def _unwrap_markdown_json_fence(content_text: str) -> str | None:
    match = _MARKDOWN_JSON_FENCE_RE.match(content_text)
    if match is None:
        return None
    return match.group("body").strip()


def _is_likely_truncated_parse_error(
    *,
    parse_error: json.JSONDecodeError,
    content_text: str,
    finish_reason: str | None,
) -> bool:
    finish_reason_lower = (
        finish_reason.lower() if isinstance(finish_reason, str) else ""
    )
    if finish_reason_lower in {
        "length",
        "max_tokens",
        "max_output_tokens",
        "token_limit",
        "token_limit_exceeded",
    }:
        return True

    trimmed = content_text.rstrip()
    if not trimmed:
        return False

    message_lower = parse_error.msg.lower()
    near_end = parse_error.pos >= max(len(content_text) - 2, 0)
    if "unterminated" in message_lower:
        return True
    if trimmed.endswith(("{", "[", ",", ":", "\\")):
        return True
    if trimmed.count('"') % 2 == 1:
        return True
    if trimmed.count("{") > trimmed.count("}"):
        return True
    if trimmed.count("[") > trimmed.count("]"):
        return True
    if near_end and message_lower.startswith("expecting "):
        return True
    return False


def _parse_usage(raw_usage: object) -> dict[str, int] | None:
    if isinstance(raw_usage, Mapping):
        parsed: dict[str, int] = {}
        for key, value in raw_usage.items():
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            parsed[str(key)] = value
        return parsed or None

    parsed_from_attrs: dict[str, int] = {}
    for field_name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = _read_field(raw_usage, field_name)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        parsed_from_attrs[field_name] = value
    return parsed_from_attrs or None


def _build_response_format(
    *,
    response_schema: dict[str, object],
    require_json_schema: bool,
) -> dict[str, object]:
    if require_json_schema:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "hyperpriors_action_envelope",
                "strict": True,
                "schema": response_schema,
            },
        }
    return {"type": "json_object"}


def _is_retryable_status(status_code: int) -> bool:
    if status_code == 408:
        return True
    if status_code == 429:
        return True
    return status_code >= 500


def _looks_like_authentication_failure(
    *,
    status_code: int | None,
    message: str,
    error_type: str,
    exception_type: str,
) -> bool:
    if status_code in {401, 403}:
        return True
    if exception_type.lower() in {"authenticationerror", "permissiondeniederror"}:
        return True

    text = f"{message} {error_type}".lower()
    if error_type.strip().lower() in _AUTH_ERROR_TYPES:
        return True
    return any(
        phrase in text
        for phrase in (
            "invalid api key",
            "invalid_api_key",
            "permission denied",
            "unauthorized",
        )
    )


def _looks_like_invalid_request_failure(*, message: str, error_type: str) -> bool:
    text = f"{message} {error_type}".lower()
    if error_type.strip().lower() in _INVALID_REQUEST_ERROR_TYPES:
        return True
    return "invalid request" in text or "bad request" in text


def _looks_like_provider_limit_failure(*, message: str, error_type: str) -> bool:
    if error_type.strip().lower() in _PROVIDER_LIMIT_ERROR_TYPES:
        return True

    text = f"{message} {error_type}".lower()
    return any(marker in text for marker in _PROVIDER_LIMIT_MARKERS)


def _looks_like_capability_mismatch(*, message: str, error_type: str) -> bool:
    text = f"{message} {error_type}".lower()
    return any(
        phrase in text
        for phrase in (
            "response_format",
            "json_schema",
            "structured output",
            "unsupported",
            "not supported",
        )
    )


def _looks_like_context_overflow(*, message: str, error_type: str) -> bool:
    text = f"{message} {error_type}".lower()
    return any(
        phrase in text
        for phrase in (
            "context_length_exceeded",
            "context length exceeded",
            "prompt is too long",
            "n_keep",
            "n_ctx",
            "maximum context length",
        )
    )


def _import_openai() -> object:
    try:
        return importlib.import_module("openai")
    except ImportError as exc:
        raise HyperpriorsTransportError(
            "OpenAI-compatible transport requires optional dependency `openai`. "
            "Install with `pip install 'hypergoal[llm]'`.",
        ) from exc
