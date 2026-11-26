"""OpenAI provider profile for shared OpenAI-compatible adapter."""

from __future__ import annotations

from collections.abc import Mapping
import copy

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsTransportError
from hypergoal.optimization.hyperpriors.llm.types import CapabilityProfile
from hypergoal.optimization.hyperpriors.llm.providers.profiles._common import (
    capability_mismatch,
    classify_rate_limit_transport_error,
    coerce_mapping,
    extract_context_int,
    models_from_list_payload,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    TransportRecoveryAction,
)

_OPENAI_CONTEXT_KEYS = (
    "context_window",
    "context_length",
    "max_context_length",
    "max_context_tokens",
    "max_input_tokens",
    "n_ctx",
)


class OpenAIProfile:
    """Provider profile for OpenAI-hosted endpoints."""

    name = "openai"

    def discover_context_chars(
        self,
        *,
        client: object,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> int:
        models_api = getattr(client, "models", None)
        if models_api is None:
            raise capability_mismatch(
                message="OpenAI SDK client does not expose `models` API.",
                provider_profile=self.name,
                model=runtime_config.model,
                endpoint_url=runtime_config.endpoint_url,
                discovery_stage="models_api_missing",
            )

        retrieve_error: str | None = None
        retrieve = getattr(models_api, "retrieve", None)
        if callable(retrieve):
            try:
                payload = retrieve(runtime_config.model)
            except Exception as exc:
                retrieve_error = str(exc)
            else:
                context = extract_context_int(payload, keys=_OPENAI_CONTEXT_KEYS)
                if context is not None:
                    return context

        list_models = getattr(models_api, "list", None)
        if not callable(list_models):
            raise capability_mismatch(
                message="Provider `models.list` API is not available.",
                provider_profile=self.name,
                model=runtime_config.model,
                endpoint_url=runtime_config.endpoint_url,
                discovery_stage="models_list_missing",
                extra_details={"retrieve_error": retrieve_error},
            )

        list_payload = list_models()
        for raw_candidate in models_from_list_payload(list_payload):
            candidate = coerce_mapping(raw_candidate)
            if candidate is None:
                continue
            candidate_id = candidate.get("id")
            if isinstance(candidate_id, str) and candidate_id != runtime_config.model:
                continue
            context = extract_context_int(candidate, keys=_OPENAI_CONTEXT_KEYS)
            if context is not None:
                return context

        payload_context = extract_context_int(list_payload, keys=_OPENAI_CONTEXT_KEYS)
        if payload_context is not None:
            return payload_context

        raise capability_mismatch(
            message=(
                "Could not determine model context limit from OpenAI metadata. "
                "Hyperpriors LLM backend requires explicit context capability discovery."
            ),
            provider_profile=self.name,
            model=runtime_config.model,
            endpoint_url=runtime_config.endpoint_url,
            discovery_stage="context_not_found",
            extra_details={"retrieve_error": retrieve_error},
        )

    def request_payload_overrides(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> Mapping[str, object]:
        _ = runtime_config
        return {}

    def capability_profile(
        self,
        *,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> CapabilityProfile:
        _ = runtime_config
        return CapabilityProfile(
            supports_structured_outputs=True,
            supports_json_schema=True,
            requires_api_key=True,
            backend_name="openai_compatible",
        )

    def normalize_schema_for_response_format(
        self,
        *,
        schema: dict[str, object],
    ) -> dict[str, object]:
        return copy.deepcopy(schema)

    def classify_transport_error(
        self,
        *,
        error: HyperpriorsTransportError,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> TransportRecoveryAction:
        _ = runtime_config
        return classify_rate_limit_transport_error(error)
