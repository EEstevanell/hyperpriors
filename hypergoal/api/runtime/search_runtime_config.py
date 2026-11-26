"""Search runtime mode/policy and environment resolution helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import os
import sys
from typing import Literal, TextIO, cast

from hypergoal.observability.telemetry.config import (
    TelemetryConfig,
    TelemetryMode,
    TelemetrySink,
)
from hypergoal.optimization.search.model_updates import (
    ModelUpdateCaptureLevel,
    ModelUpdateSummaryLevel,
    normalize_model_update_capture_level,
    normalize_model_update_summary_level,
)

SearchLogMode = Literal["plain", "interactive", "jsonl", "off"]
SearchTTYPolicy = Literal["auto", "require", "force"]


@dataclass(frozen=True, slots=True)
class ModelUpdateConfig:
    """Resolved model-update diagnostics runtime configuration."""

    capture_level: ModelUpdateCaptureLevel
    summary_level: ModelUpdateSummaryLevel
    top_contexts: int
    export_to_telemetry: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "capture_level": self.capture_level,
            "summary_level": self.summary_level,
            "top_contexts": int(self.top_contexts),
            "export_to_telemetry": bool(self.export_to_telemetry),
        }


@dataclass(frozen=True, slots=True)
class SearchObservabilityConfig:
    """Resolved observability runtime configuration."""

    telemetry: TelemetryConfig
    model_updates: ModelUpdateConfig

    def to_dict(self) -> dict[str, object]:
        return {
            "telemetry": self.telemetry.to_dict(),
            "model_updates": self.model_updates.to_dict(),
        }


def resolve_search_log_mode(
    mode: str | None, *, default_mode: SearchLogMode
) -> SearchLogMode:
    """Resolve search log mode using arg/env/default precedence.

    Precedence:
        1) explicit ``mode`` argument when provided
        2) ``HYPERGOAL_SEARCH_LOG_MODE`` environment variable
        3) ``default_mode``
    """

    explicit = _normalize_search_log_mode(mode)
    if explicit is not None:
        return explicit

    env = _normalize_search_log_mode(os.environ.get("HYPERGOAL_SEARCH_LOG_MODE"))
    if env is not None:
        return env

    return _normalize_search_log_mode(default_mode) or default_mode


def resolve_search_tty_policy(
    policy: str | None,
    *,
    default_policy: SearchTTYPolicy = "auto",
) -> SearchTTYPolicy:
    """Resolve interactive TTY policy using arg/env/default precedence.

    Precedence:
        1) explicit ``policy`` argument when provided
        2) ``HYPERGOAL_SEARCH_TTY_POLICY`` environment variable
        3) ``default_policy``
    """

    explicit = _normalize_search_tty_policy(policy)
    if explicit is not None:
        return explicit

    env = _normalize_search_tty_policy(os.environ.get("HYPERGOAL_SEARCH_TTY_POLICY"))
    if env is not None:
        return env

    return _normalize_search_tty_policy(default_policy) or default_policy


def resolve_telemetry_config(
    *,
    default_mode: TelemetryMode,
    default_sinks: tuple[TelemetrySink, ...] = ("local",),
    default_snapshot_period_s: float = 1.0,
    default_hypervolume_reference: tuple[float, ...] | None = None,
    default_emit_periodic_snapshots: bool = True,
) -> TelemetryConfig:
    """Resolve telemetry settings from env/defaults.

    Precedence:
        1) environment variables when present
        2) provided defaults
    """

    mode = (
        _normalize_telemetry_mode(os.environ.get("HYPERGOAL_TELEMETRY_MODE"))
        or _normalize_telemetry_mode(default_mode)
        or default_mode
    )

    sinks = _parse_telemetry_sinks(
        os.environ.get("HYPERGOAL_TELEMETRY_SINKS"),
        default_sinks=default_sinks,
        mode=mode,
    )

    snapshot_period_s = _resolve_snapshot_period(
        os.environ.get("HYPERGOAL_TELEMETRY_SNAPSHOT_PERIOD_S"),
        default_value=default_snapshot_period_s,
    )
    emit_periodic_snapshots = _resolve_emit_periodic_snapshots(
        os.environ.get("HYPERGOAL_TELEMETRY_EMIT_PERIODIC_SNAPSHOTS"),
        default_value=default_emit_periodic_snapshots,
    )

    reference = _resolve_hypervolume_reference(
        os.environ.get("HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON"),
        default_value=default_hypervolume_reference,
    )

    return TelemetryConfig(
        mode=mode,
        sinks=sinks,
        snapshot_period_s=snapshot_period_s,
        hypervolume_reference=reference,
        emit_periodic_snapshots=emit_periodic_snapshots,
    )


def resolve_evaluation_log_artifacts(*, default_value: bool) -> bool:
    """Resolve eval log-artifact capture using env override when present."""

    env = _parse_bool_env("HYPERGOAL_EVAL_LOG_ARTIFACTS")
    if env is None:
        return bool(default_value)
    return bool(env)


def resolve_model_update_capture_level(
    *,
    default_capture_level: ModelUpdateCaptureLevel = "compact",
) -> ModelUpdateCaptureLevel:
    """Resolve model-update capture level from env/default."""

    env_value = os.environ.get("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL")
    if env_value is not None:
        return normalize_model_update_capture_level(env_value)
    return normalize_model_update_capture_level(default_capture_level)


def resolve_model_update_summary_level(
    *,
    default_summary_level: ModelUpdateSummaryLevel = "basic",
) -> ModelUpdateSummaryLevel:
    """Resolve model-update summary level from env/default."""

    raw = os.environ.get("HYPERGOAL_MODEL_UPDATE_SUMMARY_LEVEL")
    if raw is None:
        return normalize_model_update_summary_level(default_summary_level)
    return normalize_model_update_summary_level(raw)


def resolve_model_update_top_contexts(*, default_value: int = 20) -> int:
    """Resolve top-context bound for per-generation model drift summaries."""

    if default_value <= 0:
        raise ValueError("default_value must be >= 1.")
    raw = os.environ.get("HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS")
    if raw is None:
        return int(default_value)
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            "HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS must be a positive integer "
            f"(got {raw!r})."
        ) from exc
    if value <= 0:
        raise ValueError(
            "HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS must be a positive integer "
            f"(got {raw!r})."
        )
    return value


def resolve_model_update_export_to_telemetry(*, default_value: bool = True) -> bool:
    """Resolve telemetry mirroring of model-update summaries from env/default."""

    env = _parse_bool_env("HYPERGOAL_MODEL_UPDATE_EXPORT_TO_TELEMETRY")
    if env is None:
        return bool(default_value)
    return bool(env)


def resolve_search_observability_config(
    *,
    observability: SearchObservabilityConfig | Mapping[str, object] | None = None,
    default_telemetry_mode: TelemetryMode = "basic",
    default_telemetry_sinks: tuple[TelemetrySink, ...] = ("local",),
    default_telemetry_snapshot_period_s: float = 1.0,
    default_telemetry_hypervolume_reference: tuple[float, ...] | None = None,
    default_telemetry_emit_periodic_snapshots: bool = True,
    default_model_update_capture_level: ModelUpdateCaptureLevel = "compact",
    default_model_update_summary_level: ModelUpdateSummaryLevel = "basic",
    default_model_update_top_contexts: int = 20,
    default_model_update_export_to_telemetry: bool = True,
) -> SearchObservabilityConfig:
    """Resolve search observability config from explicit/env/default sources."""

    if isinstance(observability, SearchObservabilityConfig):
        return observability
    if observability is not None and not isinstance(observability, Mapping):
        raise TypeError(
            "observability must be SearchObservabilityConfig, a mapping, or None "
            f"(got {type(observability)!r})."
        )

    payload = observability or {}
    telemetry_payload = _mapping_or_none(payload.get("telemetry"), field="telemetry")
    model_payload = _mapping_or_none(
        payload.get("model_updates"),
        field="model_updates",
    )

    telemetry = _resolve_telemetry_from_sources(
        payload=telemetry_payload,
        default_mode=default_telemetry_mode,
        default_sinks=default_telemetry_sinks,
        default_snapshot_period_s=default_telemetry_snapshot_period_s,
        default_hypervolume_reference=default_telemetry_hypervolume_reference,
        default_emit_periodic_snapshots=default_telemetry_emit_periodic_snapshots,
    )
    model_updates = _resolve_model_updates_from_sources(
        payload=model_payload,
        default_capture_level=default_model_update_capture_level,
        default_summary_level=default_model_update_summary_level,
        default_top_contexts=default_model_update_top_contexts,
        default_export_to_telemetry=default_model_update_export_to_telemetry,
    )
    return SearchObservabilityConfig(
        telemetry=telemetry,
        model_updates=model_updates,
    )


def is_interactive_tty_available(
    *,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
) -> bool:
    """Return whether current process has a usable interactive TTY pair."""

    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    return bool(
        in_stream
        and hasattr(in_stream, "isatty")
        and in_stream.isatty()
        and err_stream
        and hasattr(err_stream, "isatty")
        and err_stream.isatty()
    )


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"1", "true", "on", "yes"}:
        return True
    if value in {"0", "false", "off", "no"}:
        return False
    raise ValueError(
        f"{name} must be one of 1/0,true/false,on/off,yes/no (got {raw!r})."
    )


def _normalize_search_log_mode(mode: str | None) -> SearchLogMode | None:
    if mode is None:
        return None
    if not isinstance(mode, str):
        raise TypeError(f"search_log_mode must be str or None (got {type(mode)!r}).")
    value = mode.strip().lower()
    allowed: tuple[SearchLogMode, ...] = ("plain", "interactive", "jsonl", "off")
    if value in allowed:
        return value
    raise ValueError(
        "search_log_mode must be one of: plain, interactive, jsonl, off "
        f"(got {mode!r})."
    )


def _normalize_search_tty_policy(policy: str | None) -> SearchTTYPolicy | None:
    if policy is None:
        return None
    if not isinstance(policy, str):
        raise TypeError(
            f"search_tty_policy must be str or None (got {type(policy)!r})."
        )
    value = policy.strip().lower()
    allowed: tuple[SearchTTYPolicy, ...] = ("auto", "require", "force")
    if value in allowed:
        return value
    raise ValueError(
        "search_tty_policy must be one of: auto, require, force " f"(got {policy!r})."
    )


def _normalize_telemetry_mode(mode: str | None) -> TelemetryMode | None:
    if mode is None:
        return None
    if not isinstance(mode, str):
        raise TypeError(f"telemetry_mode must be str or None (got {type(mode)!r}).")
    value = mode.strip().lower()
    allowed: tuple[TelemetryMode, ...] = ("off", "basic", "full")
    if value in allowed:
        return value
    raise ValueError(
        "telemetry_mode must be one of: off, basic, full " f"(got {mode!r})."
    )


def _parse_telemetry_sinks(
    raw: str | None,
    *,
    default_sinks: tuple[TelemetrySink, ...],
    mode: TelemetryMode,
) -> tuple[TelemetrySink, ...]:
    if mode == "off":
        return ()

    base = tuple(default_sinks) if raw is None else _parse_sink_list(raw)
    deduped: list[TelemetrySink] = []
    seen: set[TelemetrySink] = set()
    for item in base:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)

    if "local" not in seen:
        deduped.insert(0, "local")
    return tuple(deduped)


def _parse_sink_list(raw: str) -> tuple[TelemetrySink, ...]:
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("HYPERGOAL_TELEMETRY_SINKS must contain at least one sink id.")
    allowed: set[str] = {"local", "wandb"}
    parsed: list[TelemetrySink] = []
    for value in values:
        if value not in allowed:
            raise ValueError(
                "HYPERGOAL_TELEMETRY_SINKS supports only: local, wandb "
                f"(got {value!r})."
            )
        parsed.append(cast(TelemetrySink, value))
    return tuple(parsed)


def _parse_telemetry_sinks_override(value: object) -> tuple[TelemetrySink, ...]:
    if isinstance(value, str):
        return _parse_sink_list(value)
    if isinstance(value, (list, tuple)):
        raw = ",".join(str(item) for item in value)
        return _parse_sink_list(raw)
    raise TypeError(
        "telemetry.sinks must be a comma-separated string or a sequence of sink ids "
        f"(got {type(value)!r})."
    )


def _resolve_snapshot_period(raw: str | None, *, default_value: float) -> float:
    if raw is None:
        return float(default_value)
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            "HYPERGOAL_TELEMETRY_SNAPSHOT_PERIOD_S must be a positive float "
            f"(got {raw!r})."
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            "HYPERGOAL_TELEMETRY_SNAPSHOT_PERIOD_S must be a positive float "
            f"(got {raw!r})."
        )
    return value


def _resolve_emit_periodic_snapshots(
    raw: str | None,
    *,
    default_value: bool,
) -> bool:
    if raw is None:
        return bool(default_value)
    value = raw.strip().lower()
    if value in {"1", "true", "on", "yes"}:
        return True
    if value in {"0", "false", "off", "no"}:
        return False
    raise ValueError(
        "HYPERGOAL_TELEMETRY_EMIT_PERIODIC_SNAPSHOTS must be one of "
        f"1/0,true/false,on/off,yes/no (got {raw!r})."
    )


def _resolve_hypervolume_reference(
    raw: str | None,
    *,
    default_value: tuple[float, ...] | None,
) -> tuple[float, ...] | None:
    if raw is None:
        return default_value
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON must be a JSON array "
            f"of floats (got {raw!r})."
        ) from exc
    if not isinstance(payload, list):
        raise ValueError(
            "HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON must be a JSON array "
            f"(got {type(payload)!r})."
        )
    values: list[float] = []
    for item in payload:
        if not isinstance(item, (int, float)):
            raise ValueError(
                "HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON values must be "
                f"numeric (got {item!r})."
            )
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(
                "HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON values must be "
                "finite floats."
            )
        values.append(number)
    return tuple(values)


def _resolve_hypervolume_override(value: object) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError(
            "telemetry.hypervolume_reference must be a sequence of floats or None "
            f"(got {type(value)!r})."
        )
    values: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)):
            raise ValueError(
                "telemetry.hypervolume_reference values must be numeric "
                f"(got {item!r})."
            )
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("telemetry.hypervolume_reference values must be finite.")
        values.append(number)
    return tuple(values)


def _mapping_or_none(
    value: object,
    *,
    field: str,
) -> Mapping[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping when provided.")
    return cast(Mapping[str, object], value)


def _resolve_telemetry_from_sources(
    *,
    payload: Mapping[str, object] | None,
    default_mode: TelemetryMode,
    default_sinks: tuple[TelemetrySink, ...],
    default_snapshot_period_s: float,
    default_hypervolume_reference: tuple[float, ...] | None,
    default_emit_periodic_snapshots: bool,
) -> TelemetryConfig:
    mode_override = payload.get("mode") if payload is not None else None
    sinks_override = payload.get("sinks") if payload is not None else None
    snapshot_override = (
        payload.get("snapshot_period_s") if payload is not None else None
    )
    emit_snapshots_override = (
        payload.get("emit_periodic_snapshots") if payload is not None else None
    )
    reference_override = (
        payload.get("hypervolume_reference") if payload is not None else None
    )

    mode = (
        _normalize_telemetry_mode(str(mode_override))
        if mode_override is not None
        else None
    )
    if mode is None:
        mode = (
            _normalize_telemetry_mode(os.environ.get("HYPERGOAL_TELEMETRY_MODE"))
            or _normalize_telemetry_mode(default_mode)
            or default_mode
        )

    if sinks_override is not None:
        sinks = _parse_telemetry_sinks(
            ",".join(_parse_telemetry_sinks_override(sinks_override)),
            default_sinks=default_sinks,
            mode=mode,
        )
    else:
        sinks = _parse_telemetry_sinks(
            os.environ.get("HYPERGOAL_TELEMETRY_SINKS"),
            default_sinks=default_sinks,
            mode=mode,
        )

    if snapshot_override is not None:
        if isinstance(snapshot_override, bool) or not isinstance(
            snapshot_override, (int, float)
        ):
            raise TypeError(
                "telemetry.snapshot_period_s must be a positive float-compatible number."
            )
        snapshot_period_s = _resolve_snapshot_period(
            str(float(snapshot_override)),
            default_value=default_snapshot_period_s,
        )
    else:
        snapshot_period_s = _resolve_snapshot_period(
            os.environ.get("HYPERGOAL_TELEMETRY_SNAPSHOT_PERIOD_S"),
            default_value=default_snapshot_period_s,
        )

    if emit_snapshots_override is not None:
        if not isinstance(emit_snapshots_override, bool):
            raise TypeError("telemetry.emit_periodic_snapshots must be boolean.")
        emit_periodic_snapshots = bool(emit_snapshots_override)
    else:
        emit_periodic_snapshots = _resolve_emit_periodic_snapshots(
            os.environ.get("HYPERGOAL_TELEMETRY_EMIT_PERIODIC_SNAPSHOTS"),
            default_value=default_emit_periodic_snapshots,
        )

    if reference_override is not None:
        reference = _resolve_hypervolume_override(reference_override)
    else:
        reference = _resolve_hypervolume_reference(
            os.environ.get("HYPERGOAL_TELEMETRY_HYPERVOLUME_REFERENCE_JSON"),
            default_value=default_hypervolume_reference,
        )

    return TelemetryConfig(
        mode=mode,
        sinks=sinks,
        snapshot_period_s=snapshot_period_s,
        hypervolume_reference=reference,
        emit_periodic_snapshots=emit_periodic_snapshots,
    )


def _resolve_model_updates_from_sources(
    *,
    payload: Mapping[str, object] | None,
    default_capture_level: ModelUpdateCaptureLevel,
    default_summary_level: ModelUpdateSummaryLevel,
    default_top_contexts: int,
    default_export_to_telemetry: bool,
) -> ModelUpdateConfig:
    capture_override = payload.get("capture_level") if payload is not None else None
    summary_override = payload.get("summary_level") if payload is not None else None
    top_contexts_override = payload.get("top_contexts") if payload is not None else None
    export_override = (
        payload.get("export_to_telemetry") if payload is not None else None
    )

    if capture_override is not None:
        if not isinstance(capture_override, str):
            raise TypeError("model_updates.capture_level must be a string.")
        capture_level = normalize_model_update_capture_level(capture_override)
    else:
        capture_level = resolve_model_update_capture_level(
            default_capture_level=default_capture_level
        )

    if summary_override is not None:
        if not isinstance(summary_override, str):
            raise TypeError("model_updates.summary_level must be a string.")
        summary_level = normalize_model_update_summary_level(summary_override)
    else:
        summary_level = resolve_model_update_summary_level(
            default_summary_level=default_summary_level
        )

    if top_contexts_override is not None:
        if isinstance(top_contexts_override, bool) or not isinstance(
            top_contexts_override, int
        ):
            raise TypeError("model_updates.top_contexts must be a positive integer.")
        if top_contexts_override <= 0:
            raise ValueError("model_updates.top_contexts must be >= 1.")
        top_contexts = int(top_contexts_override)
    else:
        top_contexts = resolve_model_update_top_contexts(
            default_value=default_top_contexts
        )

    if export_override is not None:
        if not isinstance(export_override, bool):
            raise TypeError("model_updates.export_to_telemetry must be boolean.")
        export_to_telemetry = bool(export_override)
    else:
        export_to_telemetry = resolve_model_update_export_to_telemetry(
            default_value=default_export_to_telemetry
        )

    return ModelUpdateConfig(
        capture_level=capture_level,
        summary_level=summary_level,
        top_contexts=top_contexts,
        export_to_telemetry=export_to_telemetry,
    )
