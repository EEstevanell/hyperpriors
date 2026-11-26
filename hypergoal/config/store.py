"""Persistence helpers for schema-validated HyperGOAL config files."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import tempfile

from hypergoal.config.schema import (
    CONFIG_SCHEMA_VERSION,
    ConfigValidationError,
    allowed_container_paths,
    coerce_config_value,
    key_spec_for_key,
    known_config_keys,
)

_MISSING = object()
_KNOWN_KEYS = set(known_config_keys())
_CONTAINER_PATHS = allowed_container_paths()
_ALLOWED_TOP_LEVEL = {"schema_version", "llm", "slurm", "hyperpriors"}
_REMOVED_KEY_HINTS = {
    "llm.api_key_env": (
        "Config key `llm.api_key_env` was removed. "
        "Use `llm.api_key_envs` with a one-element array instead."
    ),
}


def initialize_config_file(path: Path) -> None:
    """Create an empty schema-valid config file if it does not exist."""

    if path.exists():
        return

    empty_payload: dict[str, object] = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "llm": {},
        "slurm": {},
        "hyperpriors": {"audit": {}, "context": {}},
    }
    _atomic_write_json(path, empty_payload)


def load_config_values(path: Path, *, allow_missing: bool = True) -> dict[str, object]:
    """Load and validate known key/value pairs from one config file."""

    if not path.exists():
        if allow_missing:
            return {}
        raise ConfigValidationError(f"Config file does not exist: {path}.")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Config file is not valid JSON: {path}.") from exc

    if not isinstance(payload, dict):
        raise ConfigValidationError(f"Config payload must be a JSON object: {path}.")

    _validate_payload_structure(payload=payload, source_path=path)

    schema_version = payload.get("schema_version")
    if schema_version != CONFIG_SCHEMA_VERSION:
        raise ConfigValidationError(
            f"{path}: expected schema_version={CONFIG_SCHEMA_VERSION!r} "
            f"(got {schema_version!r})."
        )

    values: dict[str, object] = {}
    for key in _KNOWN_KEYS:
        spec = key_spec_for_key(key)
        raw = _nested_get(payload, spec.path)
        if raw is _MISSING:
            continue
        values[key] = coerce_config_value(key, raw)

    return values


def write_config_values(path: Path, values: Mapping[str, object]) -> None:
    """Write validated key/value map to one schema-valid JSON file."""

    payload: dict[str, object] = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "llm": {},
        "slurm": {},
        "hyperpriors": {"audit": {}, "context": {}},
    }

    for key, raw_value in values.items():
        if key not in _KNOWN_KEYS:
            raise ConfigValidationError(f"Unknown config key: {key!r}.")
        typed_value = coerce_config_value(key, raw_value)
        spec = key_spec_for_key(key)
        _nested_set(payload, spec.path, typed_value)

    _atomic_write_json(path, payload)


def set_config_value(
    *,
    path: Path,
    key: str,
    value: object,
    allow_missing: bool = True,
) -> object:
    """Set one key in a config file, preserving other known keys."""

    existing = load_config_values(path, allow_missing=allow_missing)
    typed_value = coerce_config_value(key, value)
    existing[key] = typed_value
    write_config_values(path, existing)
    return typed_value


def unset_config_key(*, path: Path, key: str, allow_missing: bool = True) -> bool:
    """Remove one key from config file, preserving other known keys."""

    if key not in _KNOWN_KEYS:
        raise ConfigValidationError(f"Unknown config key: {key!r}.")

    existing = load_config_values(path, allow_missing=allow_missing)
    if key not in existing:
        return False

    del existing[key]
    write_config_values(path, existing)
    return True


def _validate_payload_structure(
    *, payload: Mapping[str, object], source_path: Path
) -> None:
    for top_key in payload:
        if top_key not in _ALLOWED_TOP_LEVEL:
            raise ConfigValidationError(
                f"{source_path}: unknown top-level key {top_key!r}."
            )

    for top_key, top_value in payload.items():
        if top_key == "schema_version":
            continue
        if not isinstance(top_value, dict):
            raise ConfigValidationError(
                f"{source_path}: expected object at {top_key!r}."
            )

    _walk_for_unknown_keys(
        node=payload,
        parent_path="",
        source_path=source_path,
    )


def _walk_for_unknown_keys(
    *,
    node: Mapping[str, object],
    parent_path: str,
    source_path: Path,
) -> None:
    for key, value in node.items():
        if parent_path == "" and key == "schema_version":
            continue

        dotted = key if not parent_path else f"{parent_path}.{key}"
        if isinstance(value, dict):
            if dotted not in _CONTAINER_PATHS:
                raise ConfigValidationError(
                    f"{source_path}: unknown object key {dotted!r}."
                )
            _walk_for_unknown_keys(
                node=value,
                parent_path=dotted,
                source_path=source_path,
            )
            continue

        if dotted not in _KNOWN_KEYS:
            removed_key_hint = _REMOVED_KEY_HINTS.get(dotted)
            if removed_key_hint is not None:
                raise ConfigValidationError(f"{source_path}: {removed_key_hint}")
            raise ConfigValidationError(f"{source_path}: unknown key {dotted!r}.")


def _nested_get(payload: Mapping[str, object], path: tuple[str, ...]) -> object:
    cursor: object = payload
    for segment in path:
        if not isinstance(cursor, Mapping):
            return _MISSING
        if segment not in cursor:
            return _MISSING
        cursor = cursor[segment]
    return cursor


def _nested_set(
    payload: dict[str, object], path: tuple[str, ...], value: object
) -> None:
    cursor: dict[str, object] = payload
    for segment in path[:-1]:
        next_cursor = cursor.get(segment)
        if not isinstance(next_cursor, dict):
            next_cursor = {}
            cursor[segment] = next_cursor
        cursor = next_cursor
    cursor[path[-1]] = value


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True)

    tmp_file_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp.write(serialized)
            tmp.write("\n")
            tmp_file_path = tmp.name
        os.replace(tmp_file_path, path)
    finally:
        if tmp_file_path is not None and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)
