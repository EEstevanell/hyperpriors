"""Secret scrubbing utilities for Hyperpriors audit artifacts."""

from __future__ import annotations

from collections.abc import Mapping

_SENSITIVE_FIELD_SNIPPETS = (
    "secret",
    "token",
    "api_key",
    "authorization",
    "password",
)
_REDACTION = "***REDACTED***"


def scrub_sensitive_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """Return a recursively scrubbed copy of one JSON-like payload."""

    scrubbed: dict[str, object] = {}
    for key, value in payload.items():
        normalized = key.lower()
        if any(snippet in normalized for snippet in _SENSITIVE_FIELD_SNIPPETS):
            scrubbed[key] = _REDACTION
            continue
        scrubbed[key] = _scrub_value(value)
    return scrubbed


def _scrub_value(value: object) -> object:
    if isinstance(value, Mapping):
        return scrub_sensitive_payload(value)
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    return value
