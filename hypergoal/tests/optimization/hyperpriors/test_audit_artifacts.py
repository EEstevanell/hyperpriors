from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergoal.optimization.hyperpriors.artifacts.io import (
    build_error_report_artifact,
    build_llm_parse_error_payload,
    build_llm_request_artifact,
    write_artifact_json,
)
from hypergoal.optimization.hyperpriors.artifacts.scrub import scrub_sensitive_payload
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.llm.types import LLMRequest

pytest.importorskip("jsonschema")


def test_llm_request_artifact_matches_schema_and_is_scrubbed() -> None:
    request = LLMRequest(
        run_id="run-x",
        generation=7,
        model="mistral",
        system_prompt="system prompt text",
        user_prompt="user prompt text",
        max_output_tokens=128,
        temperature=0.0,
        seed=123,
        prompt_id="hyperpriors.single_chunk",
        prompt_version="actions",
        reasoning_effort="low",
    )
    payload = build_llm_request_artifact(
        request=request,
        created_at_utc="2026-01-01T00:00:00Z",
        excerpt_chars=8,
    )
    assert payload["schema_version"] == "hyperpriors.llm_request"
    assert payload["system_prompt_excerpt"] == "system p"
    assert payload["user_prompt_excerpt"] == "user pro"
    assert payload["prompt_id"] == "hyperpriors.single_chunk"
    assert payload["prompt_version"] == "actions"
    assert payload["reasoning_effort"] == "low"
    assert len(str(payload["system_prompt_sha256"])) == 64
    assert "system_prompt" not in payload
    assert "user_prompt" not in payload

    schema = load_schema("llm_request.schema.json")
    validate_payload_against_schema(payload=payload, schema=schema)


def test_llm_request_artifact_defaults_to_no_prompt_excerpt() -> None:
    request = LLMRequest(
        run_id="run-x",
        generation=1,
        model="m",
        system_prompt="secret prompt",
        user_prompt="secret user prompt",
        max_output_tokens=None,
    )
    payload = build_llm_request_artifact(
        request=request,
        created_at_utc="2026-01-01T00:00:00Z",
    )
    assert payload["prompt_id"] is None
    assert payload["prompt_version"] is None
    assert payload["max_output_tokens"] is None
    assert payload["system_prompt_excerpt"] is None
    assert payload["user_prompt_excerpt"] is None

    schema = load_schema("llm_request.schema.json")
    validate_payload_against_schema(payload=payload, schema=schema)


def test_error_report_artifact_scrubs_sensitive_values() -> None:
    error = HyperpriorsTransportError(
        "failed",
        details={"authorization": "Bearer abc", "safe": "ok"},
    )
    payload = build_error_report_artifact(
        run_id="run-x",
        generation=2,
        backend="llm",
        stage="gateway_call",
        error=error,
        details={"api_key": "secret", "context": {"token": "x", "safe": True}},
        created_at_utc="2026-01-01T00:00:00Z",
    )
    details = payload["details"]
    assert isinstance(details, dict)
    assert details["api_key"] == "***REDACTED***"
    assert details["context"]["token"] == "***REDACTED***"
    assert details["typed_error_details"]["authorization"] == "***REDACTED***"
    assert details["typed_error_details"]["safe"] == "ok"

    schema = load_schema("error_report.schema.json")
    validate_payload_against_schema(payload=payload, schema=schema)


def test_llm_parse_error_payload_includes_parse_diagnostics() -> None:
    payload = build_llm_parse_error_payload(
        run_id="run-x",
        generation=3,
        created_at_utc="2026-01-01T00:00:00Z",
        error=HyperpriorsSchemaValidationError(
            "LLM response content is not valid JSON.",
            details={
                "content_length": 250000,
                "parse_error_message": "Unterminated string starting at",
                "parse_error_pos": 129,
                "finish_reason": "length",
                "likely_truncated": True,
            },
        ),
        truncated=False,
        response_path="llm_response_raw.analysis.txt",
    )
    assert payload["truncated"] is False
    parse_diagnostics = payload["parse_diagnostics"]
    assert isinstance(parse_diagnostics, dict)
    assert parse_diagnostics["parse_error_message"] == "Unterminated string starting at"
    assert parse_diagnostics["parse_error_pos"] == 129
    assert parse_diagnostics["finish_reason"] == "length"
    assert parse_diagnostics["likely_truncated"] is True

    schema = load_schema("llm_parse_error.schema.json")
    validate_payload_against_schema(payload=payload, schema=schema)


def test_write_artifact_json_is_deterministic(tmp_path: Path) -> None:
    artifact_path = tmp_path / "artifact.json"
    payload = {"z": 2, "a": 1}
    write_artifact_json(artifact_path, payload)
    text = artifact_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.startswith('{\n  "a"')
    loaded = json.loads(text)
    assert loaded == payload


def test_write_artifact_json_can_preserve_insertion_order(tmp_path: Path) -> None:
    artifact_path = tmp_path / "artifact.json"
    payload = {"reasoning": "first", "summary": "second", "confidence": 0.5}
    write_artifact_json(artifact_path, payload, sort_keys=False)
    text = artifact_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.startswith('{\n  "reasoning"')
    loaded = json.loads(text)
    assert loaded == payload


def test_scrub_sensitive_payload_recurses() -> None:
    scrubbed = scrub_sensitive_payload(
        {
            "authorization": "bearer x",
            "nested": {"api_key": "secret", "ok": 3},
            "items": [{"token": "secret"}],
        }
    )
    assert scrubbed["authorization"] == "***REDACTED***"
    assert scrubbed["nested"]["api_key"] == "***REDACTED***"
    assert scrubbed["nested"]["ok"] == 3
    assert scrubbed["items"][0]["token"] == "***REDACTED***"
