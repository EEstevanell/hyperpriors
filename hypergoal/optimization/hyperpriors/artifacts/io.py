"""Scrubbed Hyperpriors LLM audit artifact helpers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Literal

from hypergoal.optimization.hyperpriors.artifacts.scrub import scrub_sensitive_payload
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsLLMError,
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.llm.types import LLMRequest, LLMResponse

ErrorStage = Literal[
    "context_build",
    "gateway_call",
    "schema_validate",
    "action_validate",
    "apply_overlays",
    "write_artifacts",
]

_RAW_TEXT_CAP_CHARS = 200_000
_TRUNCATION_SENTINEL = "\n...[truncated]\n"


def build_llm_request_artifact(
    *,
    request: LLMRequest,
    created_at_utc: str | None = None,
    excerpt_chars: int = 0,
) -> dict[str, object]:
    """Build a scrubbed `llm_request.json` payload."""

    if excerpt_chars < 0:
        raise ValueError("excerpt_chars must be >= 0.")
    return {
        "schema_version": "hyperpriors.llm_request",
        "run_id": request.run_id,
        "generation": request.generation,
        "created_at_utc": _timestamp_now(created_at_utc),
        "model": request.model,
        "temperature": request.temperature,
        "max_output_tokens": request.max_output_tokens,
        "reasoning_effort": request.reasoning_effort,
        "seed": request.seed,
        "prompt_id": request.prompt_id,
        "prompt_version": request.prompt_version,
        "system_prompt_sha256": _sha256(request.system_prompt),
        "user_prompt_sha256": _sha256(request.user_prompt),
        "system_prompt_excerpt": _excerpt(request.system_prompt, excerpt_chars),
        "user_prompt_excerpt": _excerpt(request.user_prompt, excerpt_chars),
        "metadata": dict(request.metadata),
    }


def build_error_report_artifact(
    *,
    run_id: str,
    generation: int,
    backend: str,
    stage: ErrorStage,
    error: Exception,
    details: Mapping[str, object] | None = None,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Build a scrubbed `error_report.json` payload."""

    payload_details: dict[str, object] = {}
    if details is not None:
        payload_details.update(details)
    if isinstance(error, HyperpriorsLLMError):
        payload_details.setdefault("typed_error_details", dict(error.details))
    scrubbed_details = scrub_sensitive_payload(payload_details)

    return {
        "schema_version": "hyperpriors.error_report",
        "run_id": run_id,
        "generation": generation,
        "created_at_utc": _timestamp_now(created_at_utc),
        "backend": backend,
        "stage": stage,
        "error_type": type(error).__name__,
        "message": str(error),
        "details": scrubbed_details,
    }


def write_artifact_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    sort_keys: bool = True,
) -> None:
    """Write one deterministic JSON artifact payload."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=sort_keys, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _timestamp_now(maybe_timestamp: str | None) -> str:
    if isinstance(maybe_timestamp, str) and maybe_timestamp.strip():
        return maybe_timestamp
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _excerpt(value: str, max_chars: int) -> str | None:
    if max_chars == 0:
        return None
    if len(value) <= max_chars:
        return value
    return value[:max_chars]


def cap_text_for_artifact(
    text: str, *, max_chars: int = _RAW_TEXT_CAP_CHARS
) -> tuple[str, bool]:
    """Cap a text blob for artifact persistence with a truncation sentinel."""

    if max_chars <= 0:
        raise ValueError("max_chars must be >= 1.")
    if len(text) <= max_chars:
        return text, False
    # Ensure the sentinel is always present even at exact cap boundaries.
    capped = (
        text[: max(0, max_chars - len(_TRUNCATION_SENTINEL))] + _TRUNCATION_SENTINEL
    )
    return capped, True


def build_llm_response_meta_payload(
    *,
    request: LLMRequest,
    response: LLMResponse,
    repair_attempts: int,
    created_at_utc: str,
    request_count: int | None = None,
    retry_count: int | None = None,
    parse_success: bool | None = None,
    validation_success: bool | None = None,
    provider_error_count: int | None = None,
    latency_ms: float | None = None,
) -> dict[str, object]:
    """Build `llm_response_meta.json` payload (schema-validated debug artifact)."""

    return {
        "schema_version": "hyperpriors.llm_response_meta",
        "run_id": request.run_id,
        "generation": int(request.generation),
        "created_at_utc": created_at_utc,
        "finish_reason": response.finish_reason,
        "raw_id": response.raw_id,
        "usage": response.usage,
        "repair_attempts": int(repair_attempts),
        "request_count": request_count,
        "retry_count": retry_count,
        "parse_success": parse_success,
        "validation_success": validation_success,
        "provider_error_count": provider_error_count,
        "latency_ms": latency_ms,
        "credential_slot": response.credential_slot,
        "credential_rotation_count": response.credential_rotation_count,
        "tried_credential_slots": (
            list(response.tried_credential_slots)
            if isinstance(response.tried_credential_slots, tuple)
            else None
        ),
        "rate_limit_wait_count": response.rate_limit_wait_count,
        "rate_limit_wait_seconds_total": response.rate_limit_wait_seconds_total,
        "pool_retry_cycle_count": response.pool_retry_cycle_count,
    }


def build_llm_parse_error_payload(
    *,
    run_id: str,
    generation: int,
    created_at_utc: str,
    error: HyperpriorsSchemaValidationError,
    truncated: bool,
    response_path: str = "llm_response_raw.txt",
) -> dict[str, object]:
    """Build `llm_parse_error.json` payload (schema-validated debug artifact).

    `truncated` reflects artifact-writer truncation only (not model-side inference).
    Model-side parse diagnostics are stored under `parse_diagnostics`.
    """

    length = error.details.get("content_length")
    content_length: int | None = None
    if isinstance(length, bool):
        content_length = None
    elif isinstance(length, int) and length >= 0:
        content_length = int(length)

    parse_error_message = _string_or_none(error.details.get("parse_error_message"))
    parse_error_pos = _non_negative_int_or_none(error.details.get("parse_error_pos"))
    finish_reason = _string_or_none(error.details.get("finish_reason"))
    likely_truncated = _bool_or_none(error.details.get("likely_truncated"))

    return {
        "schema_version": "hyperpriors.llm_parse_error",
        "run_id": run_id,
        "generation": int(generation),
        "created_at_utc": created_at_utc,
        "error_type": type(error).__name__,
        "message": str(error),
        "content_length": content_length,
        "truncated": bool(truncated),
        "response_path": str(response_path),
        "parse_diagnostics": {
            "parse_error_message": parse_error_message,
            "parse_error_pos": parse_error_pos,
            "finish_reason": finish_reason,
            "likely_truncated": likely_truncated,
        },
    }


def _string_or_none(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _non_negative_int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _bool_or_none(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    return None
