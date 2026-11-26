"""Shared type contracts for Hyperpriors LLM integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, slots=True)
class CapabilityProfile:
    """Capability declaration for one endpoint/model pair."""

    supports_structured_outputs: bool
    supports_json_schema: bool
    requires_api_key: bool = False
    max_context_chars: int | None = None
    backend_name: str = "openai_compatible"


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """A provider-agnostic structured generation request."""

    run_id: str
    generation: int
    model: str
    system_prompt: str
    user_prompt: str
    max_output_tokens: int | None
    temperature: float = 0.0
    seed: int | None = None
    timeout_s: float = 30.0
    prompt_id: str | None = None
    prompt_version: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    # Provider reasoning budget (`low`/`medium`/`high`); `None` sends nothing and
    # leaves the provider default.
    reasoning_effort: str | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """A provider-agnostic structured generation response."""

    content_json: dict[str, object]
    finish_reason: str
    usage: dict[str, int] | None = None
    raw_id: str | None = None
    raw_content: str | None = None
    credential_slot: int | None = None
    credential_rotation_count: int | None = None
    tried_credential_slots: tuple[int, ...] | None = None
    rate_limit_wait_count: int | None = None
    rate_limit_wait_seconds_total: float | None = None
    pool_retry_cycle_count: int | None = None


class LLMGateway(Protocol):
    """Shared gateway contract used by Hyperpriors strategies."""

    def capability_profile(self) -> CapabilityProfile:
        """Return endpoint/model capabilities."""

    def generate_structured(
        self,
        request: LLMRequest,
        response_schema: dict[str, object],
    ) -> LLMResponse:
        """Generate one schema-constrained JSON response."""
