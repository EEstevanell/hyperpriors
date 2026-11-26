"""Profile contract for provider-specific OpenAI-compatible behavior."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol, TypeAlias

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsTransportError
from hypergoal.optimization.hyperpriors.llm.types import CapabilityProfile

TransportRecoveryAction: TypeAlias = Literal[
    "fail",
    "rotate_credential",
    "wait_and_retry_pool",
]


class ProviderProfile(Protocol):
    """Provider-specific hooks used by the shared OpenAI-compatible adapter."""

    name: str

    def discover_context_chars(
        self,
        *,
        client: object,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> int:
        """Return the model context limit or raise a typed error."""

    def request_payload_overrides(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> Mapping[str, object]:
        """Return provider-specific request payload fields."""

    def capability_profile(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> CapabilityProfile:
        """Return provider-specific capability policy defaults."""

    def normalize_schema_for_response_format(
        self,
        *,
        schema: dict[str, object],
    ) -> dict[str, object]:
        """Return schema adapted for provider response-format parser compatibility."""

    def classify_transport_error(
        self,
        *,
        error: HyperpriorsTransportError,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> TransportRecoveryAction:
        """Return how the adapter should recover from one transport error."""
