"""Validation and coercion rules for SLURM profile keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from hypergoal.slurm.models import SlurmSettings

_REQUIRED_KEYS: tuple[str, ...] = (
    "partition",
    "time",
    "memory",
    "gpus",
    "cpus_per_task",
    "nodes",
    "ntasks_per_node",
    "conda_executable",
)
_OPTIONAL_KEYS: tuple[str, ...] = (
    "qos",
    "account",
    "constraint",
    "nodelist",
    "output",
    "error",
    "device_policy",
    "visible_devices",
    "enforce_visible_devices",
    "required_env",
    "status_interval_s",
    "conda_env",
    "conda_prefix",
)
_META_KEYS: tuple[str, ...] = ("extends",)
_ALLOWED_KEYS = set((*_REQUIRED_KEYS, *_OPTIONAL_KEYS, *_META_KEYS))
_INT_KEYS = {
    "gpus",
    "cpus_per_task",
    "nodes",
    "ntasks_per_node",
    "status_interval_s",
}
_STRING_KEYS = {
    "partition",
    "time",
    "memory",
    "conda_executable",
    "qos",
    "account",
    "constraint",
    "nodelist",
    "output",
    "error",
    "device_policy",
    "conda_env",
    "conda_prefix",
    "extends",
}
_BOOLEAN_KEYS = {"enforce_visible_devices"}


class SlurmSchemaError(ValueError):
    """Raised when a profile payload fails schema validation."""


def allowed_profile_keys() -> set[str]:
    """Return all accepted profile keys."""

    return set(_ALLOWED_KEYS)


def normalize_profile_payload(
    *,
    payload: Mapping[str, object],
    source_name: str,
) -> dict[str, object]:
    """Validate key names/types and normalize scalar values."""

    normalized: dict[str, object] = {}
    unknown = sorted(set(payload) - _ALLOWED_KEYS)
    if unknown:
        joined = ", ".join(repr(key) for key in unknown)
        raise SlurmSchemaError(f"{source_name}: unknown key(s): {joined}.")

    for key, raw in payload.items():
        if key in _STRING_KEYS:
            if not isinstance(raw, str):
                raise SlurmSchemaError(
                    f"{source_name}: key {key!r} must be a non-empty string."
                )
            text = raw.strip()
            if not text:
                raise SlurmSchemaError(
                    f"{source_name}: key {key!r} must be a non-empty string."
                )
            normalized[key] = text
            continue

        if key in _INT_KEYS:
            value = _coerce_positive_or_zero_int(raw=raw, key=key, source=source_name)
            if key == "status_interval_s" and value <= 0:
                raise SlurmSchemaError(
                    f"{source_name}: key 'status_interval_s' must be a positive integer."
                )
            if key != "gpus" and value <= 0:
                raise SlurmSchemaError(
                    f"{source_name}: key {key!r} must be a positive integer."
                )
            normalized[key] = value
            continue

        if key == "required_env":
            normalized[key] = _coerce_required_env(
                raw=raw,
                key=key,
                source_name=source_name,
            )
            continue

        if key == "visible_devices":
            normalized[key] = _coerce_visible_devices(
                raw=raw,
                key=key,
                source_name=source_name,
            )
            continue

        if key in _BOOLEAN_KEYS:
            normalized[key] = _coerce_bool(raw=raw, key=key, source=source_name)
            continue

        raise SlurmSchemaError(f"{source_name}: unsupported key {key!r}.")

    conda_env = normalized.get("conda_env")
    conda_prefix = normalized.get("conda_prefix")
    if conda_env is not None and conda_prefix is not None:
        raise SlurmSchemaError(
            f"{source_name}: keys 'conda_env' and 'conda_prefix' are mutually exclusive."
        )

    return normalized


def build_settings(*, merged: Mapping[str, object], source_name: str) -> SlurmSettings:
    """Build typed settings from merged key/value map with strict validation."""

    missing = sorted(key for key in _REQUIRED_KEYS if key not in merged)
    if missing:
        joined = ", ".join(repr(key) for key in missing)
        raise SlurmSchemaError(f"{source_name}: missing required key(s): {joined}.")

    normalized = normalize_profile_payload(payload=merged, source_name=source_name)

    conda_env = normalized.get("conda_env")
    conda_prefix = normalized.get("conda_prefix")
    has_conda_env = isinstance(conda_env, str)
    has_conda_prefix = isinstance(conda_prefix, str)
    if has_conda_env == has_conda_prefix:
        raise SlurmSchemaError(
            f"{source_name}: exactly one of 'conda_env' or 'conda_prefix' must be set."
        )

    return SlurmSettings(
        partition=str(normalized["partition"]),
        time=str(normalized["time"]),
        memory=str(normalized["memory"]),
        gpus=int(normalized["gpus"]),
        cpus_per_task=int(normalized["cpus_per_task"]),
        nodes=int(normalized["nodes"]),
        ntasks_per_node=int(normalized["ntasks_per_node"]),
        conda_executable=str(normalized["conda_executable"]),
        conda_env=str(conda_env) if has_conda_env else None,
        conda_prefix=str(conda_prefix) if has_conda_prefix else None,
        qos=_optional_string(normalized.get("qos")),
        account=_optional_string(normalized.get("account")),
        constraint=_optional_string(normalized.get("constraint")),
        nodelist=_optional_string(normalized.get("nodelist")),
        output=_optional_string(normalized.get("output")),
        error=_optional_string(normalized.get("error")),
        device_policy=_optional_string(normalized.get("device_policy")),
        visible_devices=tuple(
            int(value)
            for value in (normalized.get("visible_devices") or ())
            if isinstance(value, int)
        )
        or None,
        enforce_visible_devices=bool(normalized.get("enforce_visible_devices", False)),
        required_env=tuple(
            str(name)
            for name in (normalized.get("required_env") or ())
            if isinstance(name, str)
        ),
        status_interval_s=int(normalized.get("status_interval_s", 10)),
    )


def _coerce_positive_or_zero_int(*, raw: object, key: str, source: str) -> int:
    if isinstance(raw, bool):
        raise SlurmSchemaError(
            f"{source}: key {key!r} must be an integer (got boolean)."
        )

    value: int
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise SlurmSchemaError(f"{source}: key {key!r} must be an integer.")
        try:
            value = int(stripped)
        except ValueError as exc:
            raise SlurmSchemaError(
                f"{source}: key {key!r} must be an integer."
            ) from exc
    else:
        raise SlurmSchemaError(
            f"{source}: key {key!r} must be an integer (got {type(raw)!r})."
        )

    if value < 0:
        raise SlurmSchemaError(f"{source}: key {key!r} must be >= 0.")
    return value


def _coerce_required_env(
    *,
    raw: object,
    key: str,
    source_name: str,
) -> tuple[str, ...]:
    if isinstance(raw, str):
        token = raw.strip()
        if not token:
            raise SlurmSchemaError(
                f"{source_name}: key {key!r} must be a non-empty list of strings."
            )
        return (token,)

    if not isinstance(raw, Sequence):
        raise SlurmSchemaError(f"{source_name}: key {key!r} must be a list of strings.")

    values: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise SlurmSchemaError(
                f"{source_name}: key {key!r} must contain only strings."
            )
        token = item.strip()
        if not token:
            raise SlurmSchemaError(
                f"{source_name}: key {key!r} must not contain empty values."
            )
        values.append(token)

    return tuple(values)


def _coerce_visible_devices(
    *,
    raw: object,
    key: str,
    source_name: str,
) -> tuple[int, ...]:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise SlurmSchemaError(
                f"{source_name}: key {key!r} must be a non-empty list of integers."
            )
        parts = [part.strip() for part in text.split(",") if part.strip()]
    elif isinstance(raw, Sequence):
        parts = list(raw)
    else:
        raise SlurmSchemaError(
            f"{source_name}: key {key!r} must be a list of non-negative integers."
        )

    values: list[int] = []
    for item in parts:
        if isinstance(item, bool):
            raise SlurmSchemaError(
                f"{source_name}: key {key!r} must contain integers, not booleans."
            )
        if isinstance(item, int):
            value = item
        elif isinstance(item, str):
            stripped = item.strip()
            if not stripped:
                raise SlurmSchemaError(
                    f"{source_name}: key {key!r} must not contain empty values."
                )
            try:
                value = int(stripped)
            except ValueError as exc:
                raise SlurmSchemaError(
                    f"{source_name}: key {key!r} must contain only integers."
                ) from exc
        else:
            raise SlurmSchemaError(
                f"{source_name}: key {key!r} must contain only integers."
            )
        if value < 0:
            raise SlurmSchemaError(f"{source_name}: key {key!r} values must be >= 0.")
        values.append(value)
    if not values:
        raise SlurmSchemaError(
            f"{source_name}: key {key!r} must contain at least one device id."
        )
    return tuple(values)


def _coerce_bool(*, raw: object, key: str, source: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise SlurmSchemaError(f"{source}: key {key!r} must be a boolean.")


def _optional_string(raw: object | None) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    return str(raw)
