"""Config precedence resolver with origin/provenance tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal

from hypergoal.config.paths import ConfigPaths, build_config_paths
from hypergoal.config.schema import (
    CONFIG_SCHEMA_VERSION,
    ConfigValidationError,
    VIRTUAL_API_KEY,
    coerce_config_value,
    key_spec_for_key,
    key_specs,
)
from hypergoal.config.store import load_config_values

ConfigOrigin = Literal["flag", "env", "project", "user", "default"]
ResolutionScope = Literal["all", "user", "project"]


@dataclass(frozen=True, slots=True)
class ResolvedConfigEntry:
    """Resolved value and provenance metadata for one config key."""

    key: str
    value: object
    origin: ConfigOrigin
    is_secret_reference: bool


@dataclass(frozen=True, slots=True)
class ResolvedConfig:
    """Resolved key/value map and scope paths used for resolution."""

    entries: Mapping[str, ResolvedConfigEntry]
    paths: ConfigPaths

    def values_by_key(self) -> dict[str, object]:
        """Return resolved values keyed by dotted key."""

        return {key: entry.value for key, entry in self.entries.items()}

    def origins_by_key(self) -> dict[str, str]:
        """Return resolved origins keyed by dotted key."""

        return {key: entry.origin for key, entry in self.entries.items()}


def resolve_config(
    *,
    scope: ResolutionScope = "all",
    flag_overrides: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
    start_path: Path | None = None,
) -> ResolvedConfig:
    """Resolve all config keys with deterministic precedence and provenance."""

    if scope not in {"all", "user", "project"}:
        raise ConfigValidationError(f"Unknown resolution scope: {scope!r}.")

    env = os.environ if environ is None else environ
    paths = build_config_paths(start_path=start_path)

    if scope == "project" and paths.project_config_path is None:
        raise ConfigValidationError(
            "Project config scope requested but no project root was found. "
            "Run from a project directory containing `pyproject.toml` or `.hypergoal/`."
        )

    user_values = load_config_values(paths.user_config_path, allow_missing=True)
    project_values: dict[str, object] = {}
    if paths.project_config_path is not None:
        project_values = load_config_values(
            paths.project_config_path, allow_missing=True
        )

    normalized_flags = _normalize_flag_overrides(flag_overrides=flag_overrides)
    entries: dict[str, ResolvedConfigEntry] = {}

    for spec in key_specs():
        key = spec.key
        selected_value: object | None = None
        selected_origin: ConfigOrigin

        if key in normalized_flags:
            selected_value = normalized_flags[key]
            selected_origin = "flag"
        elif spec.env_var in env:
            selected_value = coerce_config_value(key, env[spec.env_var])
            selected_origin = "env"
        else:
            selected = _select_scope_value(
                key=key,
                scope=scope,
                project_values=project_values,
                user_values=user_values,
            )
            if selected is not None:
                selected_origin = selected[0]
                selected_value = selected[1]
            else:
                selected_origin = "default"
                selected_value = spec.default

        entries[key] = ResolvedConfigEntry(
            key=key,
            value=selected_value,
            origin=selected_origin,
            is_secret_reference=spec.is_secret_reference,
        )

    entries[VIRTUAL_API_KEY] = _derive_virtual_api_key_entry(entries=entries)

    return ResolvedConfig(entries=entries, paths=paths)


def resolved_config_export_payload(resolved: ResolvedConfig) -> dict[str, object]:
    """Build deterministic export payload for run metadata persistence."""

    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "values": resolved.values_by_key(),
        "origins": resolved.origins_by_key(),
    }


def _normalize_flag_overrides(
    *, flag_overrides: Mapping[str, object] | None
) -> dict[str, object]:
    if flag_overrides is None:
        return {}

    normalized: dict[str, object] = {}
    for key, raw_value in flag_overrides.items():
        key_spec_for_key(key)
        normalized[key] = coerce_config_value(key, raw_value)
    return normalized


def _select_scope_value(
    *,
    key: str,
    scope: ResolutionScope,
    project_values: Mapping[str, object],
    user_values: Mapping[str, object],
) -> tuple[ConfigOrigin, object] | None:
    if scope == "all":
        if key in project_values:
            return ("project", project_values[key])
        if key in user_values:
            return ("user", user_values[key])
        return None

    if scope == "project":
        if key in project_values:
            return ("project", project_values[key])
        return None

    if key in user_values:
        return ("user", user_values[key])
    return None


def _derive_virtual_api_key_entry(
    *,
    entries: Mapping[str, ResolvedConfigEntry],
) -> ResolvedConfigEntry:
    env_pool_entry = entries["llm.api_key_envs"]
    keyring_entry = entries["llm.api_key_keyring"]

    if isinstance(env_pool_entry.value, list) and len(env_pool_entry.value) > 0:
        return ResolvedConfigEntry(
            key=VIRTUAL_API_KEY,
            value="configured_via_env_pool",
            origin=env_pool_entry.origin,
            is_secret_reference=False,
        )
    if isinstance(keyring_entry.value, str):
        return ResolvedConfigEntry(
            key=VIRTUAL_API_KEY,
            value="configured_via_keyring",
            origin=keyring_entry.origin,
            is_secret_reference=False,
        )

    return ResolvedConfigEntry(
        key=VIRTUAL_API_KEY,
        value=None,
        origin="default",
        is_secret_reference=False,
    )
