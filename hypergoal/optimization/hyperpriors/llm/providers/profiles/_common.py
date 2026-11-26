"""Shared helpers for provider profiles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsCapabilityMismatchError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    TransportRecoveryAction,
)

_PROVIDER_LIMIT_ERROR_TYPES = frozenset(
    {
        "insufficient_quota",
        "billing_hard_limit_reached",
        "insufficient_credits",
        "quota_exhausted",
        "out_of_credits",
        "account_disabled",
        "account_deactivated",
        "account_suspended",
        "payment_required",
    }
)
_PROVIDER_LIMIT_MARKERS = (
    "exceeded your current quota",
    "please check your plan and billing",
    "billing hard limit",
    "billing limit",
    "insufficient credits",
    "out of credits",
    "credits exhausted",
    "quota exhausted",
    "quota exceeded",
    "account disabled",
    "account deactivated",
    "account suspended",
    # Fireworks phrases account-level failures as e.g.
    # "Account <name> is suspended, possibly due to reaching the monthly
    # spending limit or failure to pay past invoices."
    "is suspended",
    "spending limit",
    "failure to pay",
)
_TRANSIENT_RATE_LIMIT_MARKERS = (
    "rate_limit",
    "rate limit",
    "too many requests",
    "retry after",
    "rate_limit_exceeded",
)
_TRANSIENT_CONNECTIVITY_MARKERS = (
    "timed out",
    "timeout",
    "connection error",
    "connection reset",
    "connection refused",
    "connection aborted",
)


def coerce_mapping(payload: object) -> Mapping[str, object] | None:
    """Best-effort conversion to mapping for SDK and dict payloads."""

    if isinstance(payload, Mapping):
        return payload
    as_dict = getattr(payload, "model_dump", None)
    if callable(as_dict):
        dumped = as_dict()
        if isinstance(dumped, Mapping):
            return dumped
    as_dict = getattr(payload, "dict", None)
    if callable(as_dict):
        dumped = as_dict()
        if isinstance(dumped, Mapping):
            return dumped
    if hasattr(payload, "__dict__"):
        return cast(Mapping[str, object], vars(payload))
    return None


def parse_positive_int(value: object) -> int | None:
    """Parse positive integer from common numeric payload forms."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value > 0.0 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


def extract_context_int(
    payload: object,
    *,
    keys: tuple[str, ...],
    max_depth: int = 2,
) -> int | None:
    """Extract context integer from nested payloads using explicit key set."""

    if max_depth < 0:
        return None
    coerced = coerce_mapping(payload)
    if coerced is not None:
        payload = coerced
    if isinstance(payload, Mapping):
        for key in keys:
            parsed = parse_positive_int(payload.get(key))
            if parsed is not None:
                return parsed
        if max_depth == 0:
            return None
        for value in payload.values():
            parsed = extract_context_int(value, keys=keys, max_depth=max_depth - 1)
            if parsed is not None:
                return parsed
    elif isinstance(payload, list):
        if max_depth == 0:
            return None
        for value in payload:
            parsed = extract_context_int(value, keys=keys, max_depth=max_depth - 1)
            if parsed is not None:
                return parsed
    return None


def models_from_list_payload(payload: object) -> list[object]:
    """Extract model list from common OpenAI-compatible list payloads."""

    mapping = coerce_mapping(payload)
    if mapping is None:
        return []
    data = mapping.get("data")
    if isinstance(data, list):
        return data
    models = mapping.get("models")
    if isinstance(models, list):
        return models
    return []


def capability_mismatch(
    *,
    message: str,
    provider_profile: str,
    model: str,
    endpoint_url: str,
    discovery_stage: str,
    extra_details: Mapping[str, object] | None = None,
) -> HyperpriorsCapabilityMismatchError:
    """Build consistent capability mismatch errors with diagnostics."""

    details: dict[str, object] = {
        "provider_profile": provider_profile,
        "model": model,
        "endpoint_url": endpoint_url,
        "discovery_stage": discovery_stage,
    }
    if extra_details:
        details.update(dict(extra_details))
    return HyperpriorsCapabilityMismatchError(message, details=details)


def classify_rate_limit_transport_error(
    error: HyperpriorsTransportError,
) -> TransportRecoveryAction:
    """Classify a transport error for hosted-provider credential recovery."""

    if _looks_like_provider_limit_transport_error(error):
        # Quota/billing/suspension failures are credential-scoped and do not
        # recover within a request's wait budget: try the other keys instead.
        return "rotate_credential"
    if _looks_like_transient_rate_limit_transport_error(error):
        return "wait_and_retry_pool"
    return "fail"


def _looks_like_provider_limit_transport_error(
    error: HyperpriorsTransportError,
) -> bool:
    if error.details.get("status_code") == 402:
        return True

    error_type = str(error.details.get("error_type", "")).strip().lower()
    if error_type in _PROVIDER_LIMIT_ERROR_TYPES:
        return True

    message = str(error).strip().lower()
    return any(marker in message for marker in _PROVIDER_LIMIT_MARKERS)


def looks_like_transient_connectivity_transport_error(
    error: HyperpriorsTransportError,
) -> bool:
    """Return whether one transport error is a timeout/connection-style failure.

    These are provider-congestion signals: as transient as 429 rate limits,
    so hosted profiles can map them to `wait_and_retry_pool` instead of
    failing the request after one pool rotation.
    """

    status_code = error.details.get("status_code")
    if status_code == 408:
        return True
    if isinstance(status_code, int) and status_code >= 500:
        return True

    exception_type = str(error.details.get("exception_type", "")).strip().lower()
    error_type = str(error.details.get("error_type", "")).strip().lower()
    for token in (exception_type, error_type):
        if "timeout" in token or "connection" in token:
            return True

    message = str(error).strip().lower()
    return any(marker in message for marker in _TRANSIENT_CONNECTIVITY_MARKERS)


def _looks_like_transient_rate_limit_transport_error(
    error: HyperpriorsTransportError,
) -> bool:
    status_code = error.details.get("status_code")
    if status_code == 429:
        return True

    error_type = str(error.details.get("error_type", "")).strip().lower()
    message = str(error).strip().lower()
    tokens = (
        error_type,
        message,
    )
    return any(
        any(marker in token for marker in _TRANSIENT_RATE_LIMIT_MARKERS)
        for token in tokens
    )
