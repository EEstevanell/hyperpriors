"""LM Studio provider profile for the shared OpenAI-compatible adapter."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import json
from urllib.parse import SplitResult, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.types import CapabilityProfile
from hypergoal.optimization.hyperpriors.llm.providers.profiles._common import (
    capability_mismatch,
    coerce_mapping,
    parse_positive_int,
)
from hypergoal.optimization.hyperpriors.llm.providers.profiles.base import (
    TransportRecoveryAction,
)


class LMStudioProfile:
    """Provider profile for LM Studio local runtime behavior."""

    name = "lmstudio"

    def discover_context_chars(
        self,
        *,
        client: object,
        runtime_config: HyperpriorsLLMRuntimeConfig,
    ) -> int:
        _ = client
        models_url = _lmstudio_models_url(endpoint_url=runtime_config.endpoint_url)
        payload = _fetch_json(
            url=models_url,
            timeout_s=runtime_config.timeout_s,
            api_key=runtime_config.api_key,
        )
        mapping = coerce_mapping(payload)
        if mapping is None:
            raise capability_mismatch(
                message="LM Studio models endpoint returned a non-object payload.",
                provider_profile=self.name,
                model=runtime_config.model,
                endpoint_url=runtime_config.endpoint_url,
                discovery_stage="lmstudio_models_payload_invalid",
            )
        models = mapping.get("models")
        if not isinstance(models, list):
            raise capability_mismatch(
                message="LM Studio models payload does not include a `models` list.",
                provider_profile=self.name,
                model=runtime_config.model,
                endpoint_url=runtime_config.endpoint_url,
                discovery_stage="lmstudio_models_missing_list",
            )

        selected: Mapping[str, object] | None = None
        for raw_model in models:
            model_mapping = coerce_mapping(raw_model)
            if model_mapping is None:
                continue
            model_key = model_mapping.get("key")
            if isinstance(model_key, str) and model_key == runtime_config.model:
                selected = model_mapping
                break
        if selected is None:
            raise capability_mismatch(
                message=(
                    "Configured model is not listed by LM Studio `/api/v1/models`."
                ),
                provider_profile=self.name,
                model=runtime_config.model,
                endpoint_url=runtime_config.endpoint_url,
                discovery_stage="lmstudio_model_not_found",
            )

        loaded_instances = selected.get("loaded_instances")
        if not isinstance(loaded_instances, list) or len(loaded_instances) == 0:
            raise capability_mismatch(
                message=(
                    "LM Studio model is not loaded. Load the model before running "
                    "Hyperpriors LLM backend."
                ),
                provider_profile=self.name,
                model=runtime_config.model,
                endpoint_url=runtime_config.endpoint_url,
                discovery_stage="lmstudio_model_not_loaded",
            )

        for instance in loaded_instances:
            instance_mapping = coerce_mapping(instance)
            if instance_mapping is None:
                continue
            config_payload = instance_mapping.get("config")
            context_length = None
            if isinstance(config_payload, Mapping):
                context_length = parse_positive_int(
                    config_payload.get("context_length")
                )
            if context_length is not None:
                return context_length

        raise capability_mismatch(
            message=(
                "LM Studio loaded model metadata does not include a positive "
                "`context_length` value."
            ),
            provider_profile=self.name,
            model=runtime_config.model,
            endpoint_url=runtime_config.endpoint_url,
            discovery_stage="lmstudio_context_missing",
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
            requires_api_key=False,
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
        _ = error
        _ = runtime_config
        return "fail"


def _lmstudio_models_url(*, endpoint_url: str) -> str:
    parsed = urlsplit(endpoint_url)
    path = parsed.path.rstrip("/")
    base_prefix = path[:-3] if path.endswith("/v1") else path
    models_path = f"{base_prefix}/api/v1/models"
    if not models_path.startswith("/"):
        models_path = f"/{models_path}"
    rebuilt = SplitResult(
        scheme=parsed.scheme,
        netloc=parsed.netloc,
        path=models_path,
        query="",
        fragment="",
    )
    return urlunsplit(rebuilt)


def _fetch_json(*, url: str, timeout_s: float, api_key: str | None) -> object:
    headers = {"Accept": "application/json"}
    if isinstance(api_key, str) and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = Request(url=url, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=timeout_s) as response:
            raw = response.read().decode("utf-8")
    except Exception as exc:
        raise HyperpriorsTransportError(
            "Failed to query LM Studio native model metadata endpoint.",
            details={"url": url},
        ) from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HyperpriorsTransportError(
            "LM Studio native model metadata endpoint returned invalid JSON.",
            details={"url": url},
        ) from exc
