"""Fireworks provider profile for shared OpenAI-compatible adapter."""

from __future__ import annotations

from collections.abc import Mapping

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsProviderSchemaCompatibilityError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.schema_compat import (
    find_schema_keyword_paths,
    has_unresolved_local_refs,
    inline_local_defs,
    rewrite_nullable_enums_as_anyof,
    strip_schema_keywords,
)
from hypergoal.optimization.hyperpriors.llm.types import CapabilityProfile
from hypergoal.optimization.hyperpriors.llm.providers.profiles._common import (
    capability_mismatch,
    classify_rate_limit_transport_error,
    coerce_mapping,
    extract_context_int,
    looks_like_transient_connectivity_transport_error,
    models_from_list_payload,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    TransportRecoveryAction,
)

_FIREWORKS_CONTEXT_KEYS = (
    "contextLength",
    "context_length",
    "max_context_length",
    "max_context_chars",
    "n_ctx",
)

_FIREWORKS_UNSUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {"minLength", "maxLength", "minItems", "maxItems", "pattern"}
)


class FireworksProfile:
    """Provider profile for Fireworks hosted endpoints."""

    name = "fireworks"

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
                context = extract_context_int(payload, keys=_FIREWORKS_CONTEXT_KEYS)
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
            context = extract_context_int(candidate, keys=_FIREWORKS_CONTEXT_KEYS)
            if context is not None:
                return context

        payload_context = extract_context_int(
            list_payload, keys=_FIREWORKS_CONTEXT_KEYS
        )
        if payload_context is not None:
            return payload_context

        raise capability_mismatch(
            message=(
                "Could not determine model context limit from Fireworks metadata. "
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
        return {"context_length_exceeded_behavior": "error"}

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
        normalized = inline_local_defs(schema)
        normalized = rewrite_nullable_enums_as_anyof(normalized)
        normalized = strip_schema_keywords(
            normalized,
            keywords=_FIREWORKS_UNSUPPORTED_SCHEMA_KEYWORDS,
        )
        unsupported_paths = find_schema_keyword_paths(
            normalized,
            keywords=("oneOf",),
        )
        if len(unsupported_paths) > 0:
            raise HyperpriorsProviderSchemaCompatibilityError(
                "Fireworks response-format schema contains unsupported `oneOf`.",
                details={
                    "provider_profile": self.name,
                    "unsupported_keyword": "oneOf",
                    "keyword_paths": list(unsupported_paths),
                },
            )
        if has_unresolved_local_refs(normalized):
            raise HyperpriorsProviderSchemaCompatibilityError(
                "Fireworks response-format schema still contains unresolved local `$ref` entries.",
                details={
                    "provider_profile": self.name,
                    "unsupported_keyword": "$ref",
                },
            )
        return normalized

    def classify_transport_error(
        self,
        *,
        error: HyperpriorsTransportError,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> TransportRecoveryAction:
        _ = runtime_config
        action = classify_rate_limit_transport_error(error)
        if action != "fail":
            return action
        if looks_like_transient_connectivity_transport_error(error):
            # Timeouts, connection failures, and 5xx storms are provider
            # congestion, not credential problems: rotate the pool, cool
            # down, and retry within the wait budget instead of failing the
            # request after one rotation.
            return "wait_and_retry_pool"
        # Other Fireworks account/endpoint failures (suspension, model
        # unavailable, arbitrary 4xx) are treated as credential-scoped: every
        # API error rotates through the key pool before the request fails.
        return "rotate_credential"
