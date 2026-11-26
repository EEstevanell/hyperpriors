"""Typed schema and coercion rules for HyperGOAL config keys."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Callable

CONFIG_SCHEMA_VERSION = "v1"
VIRTUAL_API_KEY = "llm.api_key"

_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BOOLEAN_TRUE = {"1", "true", "yes", "on"}
_BOOLEAN_FALSE = {"0", "false", "no", "off"}


class ConfigValidationError(ValueError):
    """Raised when config data or values fail schema validation."""


@dataclass(frozen=True, slots=True)
class ConfigKeySpec:
    """Definition of one supported config key."""

    key: str
    path: tuple[str, ...]
    env_var: str
    is_secret_reference: bool
    default: object
    coerce: Callable[[object], object]


def _coerce_non_empty_string(value: object) -> str:
    if not isinstance(value, str):
        raise ConfigValidationError(
            f"Expected a non-empty string (got {type(value)!r})."
        )
    normalized = value.strip()
    if not normalized:
        raise ConfigValidationError("Expected a non-empty string.")
    return normalized


_REASONING_EFFORTS = ("low", "medium", "high")


def _coerce_reasoning_effort(value: object) -> str:
    normalized = _coerce_non_empty_string(value).lower()
    if normalized not in _REASONING_EFFORTS:
        raise ConfigValidationError(
            f"Expected one of {', '.join(_REASONING_EFFORTS)} (got {normalized!r})."
        )
    return normalized


def _coerce_environment_variable_name(value: object) -> str:
    candidate = _coerce_non_empty_string(value)
    if not _ENV_NAME_PATTERN.fullmatch(candidate):
        raise ConfigValidationError(
            "Expected an environment variable name matching "
            r"`[A-Za-z_][A-Za-z0-9_]*`."
        )
    return candidate


def _coerce_environment_variable_name_list(value: object) -> list[str]:
    items: list[object]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigValidationError(
                "Expected a non-empty list of environment variable names."
            )
        items = [item.strip() for item in stripped.split(",")]
    elif isinstance(value, list):
        items = list(value)
    else:
        raise ConfigValidationError(
            "Expected a list of environment variable names or a comma-separated string."
        )

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        candidate = _coerce_environment_variable_name(item)
        if candidate in seen:
            raise ConfigValidationError(
                f"Duplicate environment variable name {candidate!r} is not allowed."
            )
        seen.add(candidate)
        normalized.append(candidate)

    if not normalized:
        raise ConfigValidationError(
            "Expected a non-empty list of environment variable names."
        )
    return normalized


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _BOOLEAN_TRUE:
            return True
        if normalized in _BOOLEAN_FALSE:
            return False
    raise ConfigValidationError("Expected a boolean (`true/false/1/0/on/off/yes/no`).")


def _coerce_positive_int(value: object) -> int:
    if isinstance(value, bool):
        raise ConfigValidationError("Expected a positive integer (got boolean).")

    candidate: int
    if isinstance(value, int):
        candidate = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigValidationError("Expected a positive integer.")
        try:
            candidate = int(stripped)
        except ValueError as exc:
            raise ConfigValidationError("Expected a positive integer.") from exc
    else:
        raise ConfigValidationError(
            f"Expected a positive integer (got {type(value)!r})."
        )

    if candidate <= 0:
        raise ConfigValidationError("Expected a positive integer.")
    return candidate


def _coerce_non_negative_int(value: object) -> int:
    if isinstance(value, bool):
        raise ConfigValidationError("Expected a non-negative integer (got boolean).")

    candidate: int
    if isinstance(value, int):
        candidate = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigValidationError("Expected a non-negative integer.")
        try:
            candidate = int(stripped)
        except ValueError as exc:
            raise ConfigValidationError("Expected a non-negative integer.") from exc
    else:
        raise ConfigValidationError(
            f"Expected a non-negative integer (got {type(value)!r})."
        )

    if candidate < 0:
        raise ConfigValidationError("Expected a non-negative integer.")
    return candidate


def _coerce_positive_float(value: object) -> float:
    if isinstance(value, bool):
        raise ConfigValidationError("Expected a positive float (got boolean).")

    candidate: float
    if isinstance(value, (int, float)):
        candidate = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigValidationError("Expected a positive float.")
        try:
            candidate = float(stripped)
        except ValueError as exc:
            raise ConfigValidationError("Expected a positive float.") from exc
    else:
        raise ConfigValidationError(f"Expected a positive float (got {type(value)!r}).")

    if not math.isfinite(candidate):
        raise ConfigValidationError("Expected a finite positive float.")
    if candidate <= 0.0:
        raise ConfigValidationError("Expected a positive float.")
    return candidate


def _coerce_unit_interval_float(value: object) -> float:
    candidate = _coerce_positive_or_zero_float(value)
    if candidate > 1.0:
        raise ConfigValidationError(
            "Expected a float in the inclusive range [0.0, 1.0]."
        )
    return candidate


def _coerce_positive_or_zero_float(value: object) -> float:
    if isinstance(value, bool):
        raise ConfigValidationError("Expected a float (got boolean).")

    candidate: float
    if isinstance(value, (int, float)):
        candidate = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigValidationError("Expected a float.")
        try:
            candidate = float(stripped)
        except ValueError as exc:
            raise ConfigValidationError("Expected a float.") from exc
    else:
        raise ConfigValidationError(f"Expected a float (got {type(value)!r}).")

    if not math.isfinite(candidate):
        raise ConfigValidationError("Expected a finite float.")
    if candidate < 0.0:
        raise ConfigValidationError("Expected a float greater than or equal to 0.0.")
    return candidate


_KEY_SPECS: tuple[ConfigKeySpec, ...] = (
    ConfigKeySpec(
        key="llm.endpoint_url",
        path=("llm", "endpoint_url"),
        env_var="HYPERGOAL_LLM_ENDPOINT_URL",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="llm.model",
        path=("llm", "model"),
        env_var="HYPERGOAL_LLM_MODEL",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="llm.provider_profile",
        path=("llm", "provider_profile"),
        env_var="HYPERGOAL_LLM_PROVIDER_PROFILE",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="llm.api_key_envs",
        path=("llm", "api_key_envs"),
        env_var="HYPERGOAL_LLM_API_KEY_ENVS",
        is_secret_reference=True,
        default=None,
        coerce=_coerce_environment_variable_name_list,
    ),
    ConfigKeySpec(
        key="llm.api_key_keyring",
        path=("llm", "api_key_keyring"),
        env_var="HYPERGOAL_LLM_API_KEY_KEYRING",
        is_secret_reference=True,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="llm.timeout_s",
        path=("llm", "timeout_s"),
        env_var="HYPERGOAL_LLM_TIMEOUT_S",
        is_secret_reference=False,
        default=30.0,
        coerce=_coerce_positive_float,
    ),
    ConfigKeySpec(
        key="llm.max_retries",
        path=("llm", "max_retries"),
        env_var="HYPERGOAL_LLM_MAX_RETRIES",
        is_secret_reference=False,
        default=2,
        coerce=_coerce_non_negative_int,
    ),
    ConfigKeySpec(
        key="llm.max_repair_attempts",
        path=("llm", "max_repair_attempts"),
        env_var="HYPERGOAL_LLM_MAX_REPAIR_ATTEMPTS",
        is_secret_reference=False,
        default=3,
        coerce=_coerce_non_negative_int,
    ),
    ConfigKeySpec(
        key="llm.temperature",
        path=("llm", "temperature"),
        env_var="HYPERGOAL_LLM_TEMPERATURE",
        is_secret_reference=False,
        default=0.0,
        coerce=_coerce_positive_or_zero_float,
    ),
    ConfigKeySpec(
        key="llm.max_output_tokens",
        path=("llm", "max_output_tokens"),
        env_var="HYPERGOAL_LLM_MAX_OUTPUT_TOKENS",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="llm.reasoning_effort",
        path=("llm", "reasoning_effort"),
        env_var="HYPERGOAL_LLM_REASONING_EFFORT",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_reasoning_effort,
    ),
    ConfigKeySpec(
        key="llm.api_key_pool_start_index",
        path=("llm", "api_key_pool_start_index"),
        env_var="HYPERGOAL_LLM_API_KEY_POOL_START_INDEX",
        is_secret_reference=False,
        default=0,
        coerce=_coerce_non_negative_int,
    ),
    ConfigKeySpec(
        key="llm.rate_limit_cooldown_s",
        path=("llm", "rate_limit_cooldown_s"),
        env_var="HYPERGOAL_LLM_RATE_LIMIT_COOLDOWN_S",
        is_secret_reference=False,
        default=60.0,
        coerce=_coerce_positive_float,
    ),
    ConfigKeySpec(
        key="llm.rate_limit_max_wait_s",
        path=("llm", "rate_limit_max_wait_s"),
        env_var="HYPERGOAL_LLM_RATE_LIMIT_MAX_WAIT_S",
        is_secret_reference=False,
        default=43200.0,
        coerce=_coerce_positive_float,
    ),
    ConfigKeySpec(
        key="llm.require_structured_outputs",
        path=("llm", "require_structured_outputs"),
        env_var="HYPERGOAL_LLM_REQUIRE_STRUCTURED_OUTPUTS",
        is_secret_reference=False,
        default=True,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="llm.require_json_schema",
        path=("llm", "require_json_schema"),
        env_var="HYPERGOAL_LLM_REQUIRE_JSON_SCHEMA",
        is_secret_reference=False,
        default=True,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="llm.prompt_encodings",
        path=("llm", "prompt_encodings"),
        env_var="HYPERGOAL_LLM_PROMPT_ENCODINGS",
        is_secret_reference=False,
        default="hscn_v4,toons",
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="llm.dataset_description",
        path=("llm", "dataset_description"),
        env_var="HYPERGOAL_LLM_DATASET_DESCRIPTION",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="slurm.profile_dir",
        path=("slurm", "profile_dir"),
        env_var="HYPERGOAL_SLURM_PROFILE_DIR",
        is_secret_reference=False,
        default=".hypergoal/profiles",
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="slurm.default_profile",
        path=("slurm", "default_profile"),
        env_var="HYPERGOAL_SLURM_DEFAULT_PROFILE",
        is_secret_reference=False,
        default="default",
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="hyperpriors.enabled",
        path=("hyperpriors", "enabled"),
        env_var="HYPERGOAL_HYPERPRIORS_ENABLED",
        is_secret_reference=False,
        default=False,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="hyperpriors.strategy",
        path=("hyperpriors", "strategy"),
        env_var="HYPERGOAL_HYPERPRIORS_STRATEGY",
        is_secret_reference=False,
        default="single_chunk",
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="hyperpriors.backend",
        path=("hyperpriors", "backend"),
        env_var="HYPERGOAL_HYPERPRIORS_BACKEND",
        is_secret_reference=False,
        default="noop",
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="hyperpriors.rules_table_path",
        path=("hyperpriors", "rules_table_path"),
        env_var="HYPERGOAL_HYPERPRIORS_RULES_TABLE_PATH",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
    ConfigKeySpec(
        key="hyperpriors.evidence_window_gens",
        path=("hyperpriors", "evidence_window_gens"),
        env_var="HYPERGOAL_HYPERPRIORS_EVIDENCE_WINDOW_GENS",
        is_secret_reference=False,
        default=2,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.audit.enabled",
        path=("hyperpriors", "audit", "enabled"),
        env_var="HYPERGOAL_HYPERPRIORS_AUDIT_ENABLED",
        is_secret_reference=False,
        default=True,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="hyperpriors.audit.capture_llm_io",
        path=("hyperpriors", "audit", "capture_llm_io"),
        env_var="HYPERGOAL_HYPERPRIORS_AUDIT_CAPTURE_LLM_IO",
        is_secret_reference=False,
        default=False,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="hyperpriors.audit.prompt_excerpt_chars",
        path=("hyperpriors", "audit", "prompt_excerpt_chars"),
        env_var="HYPERGOAL_HYPERPRIORS_AUDIT_PROMPT_EXCERPT_CHARS",
        is_secret_reference=False,
        default=50000,
        coerce=_coerce_non_negative_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.audit.capture_llm_prompt_text",
        path=("hyperpriors", "audit", "capture_llm_prompt_text"),
        env_var="HYPERGOAL_HYPERPRIORS_AUDIT_CAPTURE_LLM_PROMPT_TEXT",
        is_secret_reference=False,
        default=False,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="hyperpriors.audit.capture_model_probabilities_raw",
        path=("hyperpriors", "audit", "capture_model_probabilities_raw"),
        env_var="HYPERGOAL_HYPERPRIORS_AUDIT_CAPTURE_MODEL_PROBABILITIES_RAW",
        is_secret_reference=False,
        default=False,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="hyperpriors.context.max_targets",
        path=("hyperpriors", "context", "max_targets"),
        env_var="HYPERGOAL_HYPERPRIORS_CONTEXT_MAX_TARGETS",
        is_secret_reference=False,
        default=64,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.context.max_actions",
        path=("hyperpriors", "context", "max_actions"),
        env_var="HYPERGOAL_HYPERPRIORS_CONTEXT_MAX_ACTIONS",
        is_secret_reference=False,
        default=32,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.budgets.max_algorithm_actions",
        path=("hyperpriors", "budgets", "max_algorithm_actions"),
        env_var="HYPERGOAL_HYPERPRIORS_BUDGETS_MAX_ALGORITHM_ACTIONS",
        is_secret_reference=False,
        default=8,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.budgets.max_parameter_actions",
        path=("hyperpriors", "budgets", "max_parameter_actions"),
        env_var="HYPERGOAL_HYPERPRIORS_BUDGETS_MAX_PARAMETER_ACTIONS",
        is_secret_reference=False,
        default=16,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.budgets.max_focused_clusters",
        path=("hyperpriors", "budgets", "max_focused_clusters"),
        env_var="HYPERGOAL_HYPERPRIORS_BUDGETS_MAX_FOCUSED_CLUSTERS",
        is_secret_reference=False,
        default=2,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.budgets.max_rendered_parameters",
        path=("hyperpriors", "budgets", "max_rendered_parameters"),
        env_var="HYPERGOAL_HYPERPRIORS_BUDGETS_MAX_RENDERED_PARAMETERS",
        is_secret_reference=False,
        default=32,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.budgets.max_rendered_traces",
        path=("hyperpriors", "budgets", "max_rendered_traces"),
        env_var="HYPERGOAL_HYPERPRIORS_BUDGETS_MAX_RENDERED_TRACES",
        is_secret_reference=False,
        default=64,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.memory.enabled",
        path=("hyperpriors", "memory", "enabled"),
        env_var="HYPERGOAL_HYPERPRIORS_MEMORY_ENABLED",
        is_secret_reference=False,
        default=True,
        coerce=_coerce_bool,
    ),
    ConfigKeySpec(
        key="hyperpriors.memory.hyperprior_memory_size",
        path=("hyperpriors", "memory", "hyperprior_memory_size"),
        env_var="HYPERGOAL_HYPERPRIORS_MEMORY_HYPERPRIOR_MEMORY_SIZE",
        is_secret_reference=False,
        default=5,
        coerce=_coerce_positive_int,
    ),
    ConfigKeySpec(
        key="hyperpriors.ablation.withhold",
        path=("hyperpriors", "ablation", "withhold"),
        env_var="HYPERGOAL_HYPERPRIORS_ABLATION_WITHHOLD",
        is_secret_reference=False,
        default=None,
        coerce=_coerce_non_empty_string,
    ),
)

_KEY_SPEC_BY_KEY: dict[str, ConfigKeySpec] = {spec.key: spec for spec in _KEY_SPECS}
_ALLOWED_CONTAINER_PATHS: frozenset[str] = frozenset(
    ".".join(spec.path[:depth])
    for spec in _KEY_SPECS
    for depth in range(1, len(spec.path))
)
_VIRTUAL_CONFIG_KEYS: tuple[str, ...] = (VIRTUAL_API_KEY,)


def known_config_keys() -> tuple[str, ...]:
    """Return known dotted config keys sorted lexicographically."""

    return tuple(sorted(_KEY_SPEC_BY_KEY))


def cli_config_keys() -> tuple[str, ...]:
    """Return config keys accepted by CLI (concrete + virtual keys)."""

    return tuple(sorted((*_KEY_SPEC_BY_KEY, *_VIRTUAL_CONFIG_KEYS)))


def key_specs() -> tuple[ConfigKeySpec, ...]:
    """Return all supported config key specifications."""

    return _KEY_SPECS


def key_spec_for_key(key: str) -> ConfigKeySpec:
    """Return the spec for one dotted key or raise."""

    spec = _KEY_SPEC_BY_KEY.get(key)
    if spec is None:
        raise ConfigValidationError(f"Unknown config key: {key!r}.")
    return spec


def default_config_values() -> dict[str, object]:
    """Return default values for all known config keys."""

    return {spec.key: spec.default for spec in _KEY_SPECS}


def environment_variable_for_key(key: str) -> str:
    """Return the mapped environment variable for one key."""

    return key_spec_for_key(key).env_var


def is_secret_reference_key(key: str) -> bool:
    """Return whether a key stores secret-reference metadata only."""

    return key_spec_for_key(key).is_secret_reference


def coerce_config_value(key: str, value: object) -> object:
    """Coerce/validate one key value according to its pinned type contract."""

    return key_spec_for_key(key).coerce(value)


def is_virtual_config_key(key: str) -> bool:
    """Return whether a key is virtual (CLI-only, never persisted directly)."""

    return key in _VIRTUAL_CONFIG_KEYS


def allowed_container_paths() -> set[str]:
    """Return dotted container paths that may contain nested keys."""

    return set(_ALLOWED_CONTAINER_PATHS)
