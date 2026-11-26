"""Typed runtime config normalization for Hyperpriors LLM backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import os
from urllib.parse import urlsplit

from hypergoal.config.resolver import ResolvedConfig
from hypergoal.config.secrets import (
    SecretBackendRuntimeError,
    SecretBackendUnavailableError,
    get_secret,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsAuthenticationError,
    HyperpriorsConfigError,
)
from hypergoal.optimization.hyperpriors.llm.encodings import available_prompt_encoders

_OPENAI_API_BASE_PATH = "/v1"
_VALID_PROVIDER_PROFILES = {"lmstudio", "fireworks", "openai"}


@dataclass(frozen=True, slots=True)
class HyperpriorsLLMRuntimeConfig:
    """Resolved, typed LLM runtime configuration for Hyperpriors."""

    endpoint_url: str
    model: str
    provider_profile: str
    timeout_s: float
    max_retries: int
    require_structured_outputs: bool
    require_json_schema: bool
    api_key: str | None
    api_key_source: str
    configured_api_key_env: str | None
    configured_api_key_keyring: str | None
    credential_lookup_error: str | None
    api_keys: tuple[str, ...] = ()
    configured_api_key_envs: tuple[str, ...] = ()
    api_key_pool_start_index: int = 0
    rate_limit_cooldown_s: float = 60.0
    rate_limit_max_wait_s: float = 43200.0
    prompt_encodings: tuple[str, ...] = ("hscn_v4", "toons")
    dataset_description: str | None = None
    temperature: float = 0.0
    max_output_tokens: int | None = None
    max_repair_attempts: int = 3
    reasoning_effort: str | None = None

    def require_credentials(self) -> str:
        """Return an API key or raise a typed authentication error."""

        api_key = self.api_key
        if isinstance(api_key, str) and api_key.strip():
            return api_key
        details: dict[str, object] = {
            "configured_api_key_env": self.configured_api_key_env,
            "configured_api_key_envs": self.configured_api_key_envs,
            "configured_api_key_keyring": self.configured_api_key_keyring,
            "credential_lookup_error": self.credential_lookup_error,
        }
        raise HyperpriorsAuthenticationError(
            "This endpoint requires credentials but no API key could be resolved. "
            "Fix: set `llm.api_key_envs` to a list of env-var names for env-based "
            "credentials, "
            "or configure `llm.api_key_keyring` with a stored keyring secret reference.",
            details=details,
        )

    def uses_api_key_pool(self) -> bool:
        """Return whether this runtime is configured with pooled API keys."""

        return len(self.api_keys) > 0

    def initial_credential_slot(self) -> int | None:
        """Return the starting credential slot for request execution."""

        if not self.uses_api_key_pool():
            return None
        return self.api_key_pool_start_index

    def credential_slot_order(
        self,
        *,
        active_slot: int | None = None,
    ) -> tuple[int | None, ...]:
        """Return the ordered credential slots for one logical request."""

        if not self.uses_api_key_pool():
            return (None,)
        selected_slot = (
            self.api_key_pool_start_index if active_slot is None else active_slot
        )
        trailing_slots = tuple(
            slot for slot in range(len(self.api_keys)) if slot != selected_slot
        )
        return (selected_slot, *trailing_slots)

    def resolve_api_key_for_slot(
        self,
        *,
        credential_slot: int | None,
    ) -> str | None:
        """Return the API key for one credential slot, if configured."""

        if credential_slot is not None and 0 <= credential_slot < len(self.api_keys):
            return self.api_keys[credential_slot]
        api_key = self.api_key
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
        return None


def resolve_hyperpriors_llm_runtime_config(
    *,
    resolved: ResolvedConfig,
    environ: Mapping[str, str] | None = None,
    secret_getter: Callable[[str], str | None] = get_secret,
) -> HyperpriorsLLMRuntimeConfig:
    """Normalize resolved config into a typed Hyperpriors runtime config."""

    endpoint_url = _required_string(
        resolved.entries["llm.endpoint_url"].value,
        key="llm.endpoint_url",
        fix="hypergoal config set llm.endpoint_url http://127.0.0.1:1234 --scope project",
    )
    model = _required_string(
        resolved.entries["llm.model"].value,
        key="llm.model",
        fix="hypergoal config set llm.model <model-id> --scope project",
    )
    provider_profile = _required_string(
        resolved.entries["llm.provider_profile"].value,
        key="llm.provider_profile",
        fix="hypergoal config set llm.provider_profile lmstudio --scope project",
    ).lower()
    if provider_profile not in _VALID_PROVIDER_PROFILES:
        raise HyperpriorsConfigError(
            "Invalid `llm.provider_profile`: supported values are "
            "`lmstudio`, `fireworks`, `openai`.",
            details={
                "llm.provider_profile": provider_profile,
                "supported": sorted(_VALID_PROVIDER_PROFILES),
            },
        )

    timeout_s = _required_float(
        resolved.entries["llm.timeout_s"].value, key="llm.timeout_s"
    )
    max_retries = _required_int(
        resolved.entries["llm.max_retries"].value,
        key="llm.max_retries",
    )
    max_repair_attempts = _required_int(
        resolved.entries["llm.max_repair_attempts"].value,
        key="llm.max_repair_attempts",
    )
    temperature = _required_float(
        resolved.entries["llm.temperature"].value, key="llm.temperature"
    )
    max_output_tokens_value = resolved.entries["llm.max_output_tokens"].value
    max_output_tokens = (
        None
        if max_output_tokens_value is None
        else _required_int(max_output_tokens_value, key="llm.max_output_tokens")
    )
    reasoning_effort = _optional_string(resolved.entries["llm.reasoning_effort"].value)
    require_structured_outputs = _required_bool(
        resolved.entries["llm.require_structured_outputs"].value,
        key="llm.require_structured_outputs",
    )
    require_json_schema = _required_bool(
        resolved.entries["llm.require_json_schema"].value,
        key="llm.require_json_schema",
    )
    prompt_encodings = _parse_prompt_encodings(
        resolved.entries["llm.prompt_encodings"].value
    )
    dataset_description = _optional_string(
        resolved.entries["llm.dataset_description"].value
    )

    endpoint_base_url = normalize_openai_compatible_endpoint(endpoint_url)
    configured_api_key_envs = _optional_string_list(
        resolved.entries["llm.api_key_envs"].value
    )
    configured_api_key_keyring = _optional_string(
        resolved.entries["llm.api_key_keyring"].value
    )
    api_key_pool_start_index = _required_int(
        resolved.entries["llm.api_key_pool_start_index"].value,
        key="llm.api_key_pool_start_index",
    )
    rate_limit_cooldown_s = _required_float(
        resolved.entries["llm.rate_limit_cooldown_s"].value,
        key="llm.rate_limit_cooldown_s",
    )
    rate_limit_max_wait_s = _required_float(
        resolved.entries["llm.rate_limit_max_wait_s"].value,
        key="llm.rate_limit_max_wait_s",
    )
    auth = _resolve_auth_reference(
        configured_api_key_envs=configured_api_key_envs,
        configured_api_key_keyring=configured_api_key_keyring,
        api_key_pool_start_index=api_key_pool_start_index,
        environ=os.environ if environ is None else environ,
        secret_getter=secret_getter,
    )

    return HyperpriorsLLMRuntimeConfig(
        endpoint_url=endpoint_base_url,
        model=model,
        provider_profile=provider_profile,
        timeout_s=timeout_s,
        max_retries=max_retries,
        require_structured_outputs=require_structured_outputs,
        require_json_schema=require_json_schema,
        prompt_encodings=prompt_encodings,
        api_key=auth.api_key,
        api_key_source=auth.api_key_source,
        configured_api_key_env=auth.configured_api_key_env,
        configured_api_key_envs=auth.configured_api_key_envs,
        configured_api_key_keyring=auth.configured_api_key_keyring,
        credential_lookup_error=auth.credential_lookup_error,
        api_keys=auth.api_keys,
        api_key_pool_start_index=auth.api_key_pool_start_index,
        rate_limit_cooldown_s=rate_limit_cooldown_s,
        rate_limit_max_wait_s=rate_limit_max_wait_s,
        dataset_description=dataset_description,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_repair_attempts=max_repair_attempts,
        reasoning_effort=reasoning_effort,
    )


def normalize_openai_compatible_endpoint(endpoint_url: str) -> str:
    """Normalize endpoint URL to an OpenAI-compatible base URL ending in `/v1`."""

    parsed = urlsplit(endpoint_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise HyperpriorsConfigError(
            "Invalid `llm.endpoint_url`: scheme must be `http` or `https`.",
            details={"endpoint_url": endpoint_url},
        )
    if not parsed.netloc:
        raise HyperpriorsConfigError(
            "Invalid `llm.endpoint_url`: host is required.",
            details={"endpoint_url": endpoint_url},
        )
    if parsed.query or parsed.fragment:
        raise HyperpriorsConfigError(
            "Invalid `llm.endpoint_url`: query/fragment are not allowed.",
            details={"endpoint_url": endpoint_url},
        )
    if parsed.username is not None or parsed.password is not None:
        raise HyperpriorsConfigError(
            "Invalid `llm.endpoint_url`: embedded credentials are not allowed. "
            "Configure credentials via `llm.api_key_envs` or `llm.api_key_keyring`.",
            details={"endpoint_url": endpoint_url},
        )

    path = parsed.path.rstrip("/")
    if path in {"", "/"}:
        normalized_path = _OPENAI_API_BASE_PATH
    elif path.endswith(_OPENAI_API_BASE_PATH):
        normalized_path = path
    else:
        raise HyperpriorsConfigError(
            "Invalid `llm.endpoint_url`: use host[:port], host[:port]/v1, or a base "
            "path ending in `/v1` (for example `/inference/v1`) for OpenAI-compatible "
            "backends. "
            "Fix: `hypergoal config set llm.endpoint_url http://127.0.0.1:1234`.",
            details={"endpoint_url": endpoint_url},
        )
    return f"{parsed.scheme}://{parsed.netloc}{normalized_path}"


@dataclass(frozen=True, slots=True)
class _ResolvedAuth:
    api_key: str | None
    api_key_source: str
    configured_api_key_env: str | None
    configured_api_key_envs: tuple[str, ...]
    configured_api_key_keyring: str | None
    credential_lookup_error: str | None
    api_keys: tuple[str, ...]
    api_key_pool_start_index: int


def _resolve_auth_reference(
    *,
    configured_api_key_envs: tuple[str, ...] | None,
    configured_api_key_keyring: str | None,
    api_key_pool_start_index: int,
    environ: Mapping[str, str],
    secret_getter: Callable[[str], str | None],
) -> _ResolvedAuth:
    if configured_api_key_envs is not None:
        if isinstance(configured_api_key_keyring, str):
            raise HyperpriorsConfigError(
                "Invalid LLM credential config: `llm.api_key_envs` cannot be combined "
                "with `llm.api_key_keyring`.",
                details={
                    "llm.api_key_envs": list(configured_api_key_envs),
                    "llm.api_key_keyring": configured_api_key_keyring,
                },
            )
        resolved_api_keys: list[str] = []
        missing_envs: list[str] = []
        for env_name in configured_api_key_envs:
            env_value = environ.get(env_name)
            if isinstance(env_value, str) and env_value.strip():
                resolved_api_keys.append(env_value.strip())
            else:
                missing_envs.append(env_name)
        if missing_envs:
            raise HyperpriorsConfigError(
                "Configured pooled env credential references could not be resolved. "
                "Every env var named in `llm.api_key_envs` must be set to a non-empty key.",
                details={
                    "llm.api_key_envs": list(configured_api_key_envs),
                    "missing_env_vars": missing_envs,
                },
            )
        if api_key_pool_start_index >= len(resolved_api_keys):
            raise HyperpriorsConfigError(
                "Invalid `llm.api_key_pool_start_index`: value must be smaller than the "
                "number of configured pooled credentials.",
                details={
                    "llm.api_key_pool_start_index": api_key_pool_start_index,
                    "pool_size": len(resolved_api_keys),
                },
            )
        return _ResolvedAuth(
            api_key=resolved_api_keys[api_key_pool_start_index],
            api_key_source="env_pool",
            configured_api_key_env=configured_api_key_envs[api_key_pool_start_index],
            configured_api_key_envs=tuple(configured_api_key_envs),
            configured_api_key_keyring=None,
            credential_lookup_error=None,
            api_keys=tuple(resolved_api_keys),
            api_key_pool_start_index=api_key_pool_start_index,
        )

    if isinstance(configured_api_key_keyring, str):
        try:
            keyring_secret = secret_getter(configured_api_key_keyring)
        except SecretBackendUnavailableError as exc:
            return _ResolvedAuth(
                api_key=None,
                api_key_source="none",
                configured_api_key_env=None,
                configured_api_key_envs=(),
                configured_api_key_keyring=configured_api_key_keyring,
                credential_lookup_error=str(exc),
                api_keys=(),
                api_key_pool_start_index=0,
            )
        except SecretBackendRuntimeError as exc:
            raise HyperpriorsConfigError(
                "Configured keyring secret reference could not be read.",
                details={"llm.api_key_keyring": configured_api_key_keyring},
            ) from exc
        if isinstance(keyring_secret, str) and keyring_secret.strip():
            return _ResolvedAuth(
                api_key=keyring_secret.strip(),
                api_key_source="keyring",
                configured_api_key_env=None,
                configured_api_key_envs=(),
                configured_api_key_keyring=configured_api_key_keyring,
                credential_lookup_error=None,
                api_keys=(),
                api_key_pool_start_index=0,
            )

    return _ResolvedAuth(
        api_key=None,
        api_key_source="none",
        configured_api_key_env=None,
        configured_api_key_envs=(),
        configured_api_key_keyring=configured_api_key_keyring,
        credential_lookup_error=None,
        api_keys=(),
        api_key_pool_start_index=0,
    )


def _required_string(value: object, *, key: str, fix: str) -> str:
    if isinstance(value, str):
        candidate = value.strip()
        if candidate:
            return candidate
    raise HyperpriorsConfigError(
        f"Missing or invalid required config key `{key}`. Fix: `{fix}`.",
        details={"key": key},
    )


def _optional_string(value: object) -> str | None:
    if isinstance(value, str):
        candidate = value.strip()
        if candidate:
            return candidate
    return None


def _optional_string_list(value: object) -> tuple[str, ...] | None:
    if isinstance(value, list):
        normalized: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise HyperpriorsConfigError(
                    "Resolved key `llm.api_key_envs` must be a list of strings.",
                    details={
                        "key": "llm.api_key_envs",
                        "value_type": type(item).__name__,
                    },
                )
            candidate = item.strip()
            if not candidate:
                raise HyperpriorsConfigError(
                    "Resolved key `llm.api_key_envs` cannot include empty entries.",
                    details={"key": "llm.api_key_envs"},
                )
            normalized.append(candidate)
        if len(normalized) == 0:
            return None
        return tuple(normalized)
    if value is None:
        return None
    raise HyperpriorsConfigError(
        "Resolved key `llm.api_key_envs` must be a list of strings.",
        details={"key": "llm.api_key_envs", "value_type": type(value).__name__},
    )


def _required_float(value: object, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HyperpriorsConfigError(
            f"Resolved key `{key}` must be a float.",
            details={"key": key, "value_type": type(value).__name__},
        )
    return float(value)


def _required_int(value: object, *, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HyperpriorsConfigError(
            f"Resolved key `{key}` must be an integer.",
            details={"key": key, "value_type": type(value).__name__},
        )
    return value


def _required_bool(value: object, *, key: str) -> bool:
    if not isinstance(value, bool):
        raise HyperpriorsConfigError(
            f"Resolved key `{key}` must be a boolean.",
            details={"key": key, "value_type": type(value).__name__},
        )
    return value


def _parse_prompt_encodings(value: object) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise HyperpriorsConfigError(
            "Resolved key `llm.prompt_encodings` must be a comma-separated string.",
            details={"key": "llm.prompt_encodings", "value_type": type(value).__name__},
        )
    tokens = [token.strip().lower() for token in value.split(",")]
    normalized: list[str] = []
    for token in tokens:
        if not token:
            continue
        if token not in normalized:
            normalized.append(token)

    if len(normalized) == 0:
        raise HyperpriorsConfigError(
            "`llm.prompt_encodings` must include at least one encoder key.",
            details={"key": "llm.prompt_encodings", "value": value},
        )

    supported = set(available_prompt_encoders())
    unsupported = sorted(token for token in normalized if token not in supported)
    if unsupported:
        raise HyperpriorsConfigError(
            "Invalid `llm.prompt_encodings`: one or more encoders are unsupported.",
            details={
                "llm.prompt_encodings": normalized,
                "unsupported": unsupported,
                "supported": sorted(supported),
            },
        )
    return tuple(normalized)
