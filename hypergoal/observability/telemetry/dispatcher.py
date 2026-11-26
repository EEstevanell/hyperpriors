"""Telemetry sink dispatcher and sink construction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from hypergoal.observability.telemetry.config import TelemetryConfig
from hypergoal.observability.telemetry.schema import (
    validate_event_row,
    validate_front_snapshot_row,
    validate_generation_summary_row,
    validate_run_summary_row,
)
from hypergoal.observability.telemetry.sinks.base import TelemetrySink
from hypergoal.observability.telemetry.sinks.local import LocalTelemetrySink
from hypergoal.observability.telemetry.sinks.wandb import WandbTelemetrySink

if TYPE_CHECKING:
    from hypergoal.observability.search_runtime.artifacts import SearchRuntimeArtifacts

TelemetrySinkOperation = Literal[
    "init",
    "event",
    "generation_summary",
    "front_snapshot",
    "run_summary",
    "close",
]


@dataclass(frozen=True, slots=True)
class TelemetrySinkError:
    """Structured sink failure details."""

    sink_id: str
    operation: TelemetrySinkOperation
    error_type: str
    message: str


@dataclass(slots=True)
class TelemetryDispatcher:
    """Fan-out telemetry rows to configured sinks with failure isolation."""

    _sinks: tuple[TelemetrySink, ...]

    def emit_event(self, row: dict[str, object]) -> list[TelemetrySinkError]:
        validate_event_row(row)
        return self._dispatch("event", row=row)

    def emit_generation_summary(
        self, row: dict[str, object]
    ) -> list[TelemetrySinkError]:
        validate_generation_summary_row(row)
        return self._dispatch("generation_summary", row=row)

    def emit_front_snapshot(self, row: dict[str, object]) -> list[TelemetrySinkError]:
        validate_front_snapshot_row(row)
        return self._dispatch("front_snapshot", row=row)

    def emit_run_summary(self, row: dict[str, object]) -> list[TelemetrySinkError]:
        validate_run_summary_row(row)
        return self._dispatch("run_summary", row=row)

    def close(self) -> list[TelemetrySinkError]:
        errors: list[TelemetrySinkError] = []
        for sink in self._sinks:
            try:
                sink.close()
            except BaseException as exc:  # pragma: no cover - defensive
                errors.append(
                    TelemetrySinkError(
                        sink_id=sink.sink_id,
                        operation="close",
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
        return errors

    def _dispatch(
        self,
        operation: TelemetrySinkOperation,
        *,
        row: dict[str, object],
    ) -> list[TelemetrySinkError]:
        errors: list[TelemetrySinkError] = []
        for sink in self._sinks:
            try:
                if operation == "event":
                    sink.emit_event(row)
                elif operation == "generation_summary":
                    sink.emit_generation_summary(row)
                elif operation == "front_snapshot":
                    sink.emit_front_snapshot(row)
                elif operation == "run_summary":
                    sink.emit_run_summary(row)
                else:  # pragma: no cover - exhaustive guard
                    raise ValueError(f"Unsupported sink operation: {operation!r}.")
            except BaseException as exc:  # pragma: no cover - sink isolation
                errors.append(
                    TelemetrySinkError(
                        sink_id=sink.sink_id,
                        operation=operation,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
        return errors


def build_telemetry_dispatcher(
    *,
    run_id: str,
    config: TelemetryConfig,
    artifacts: SearchRuntimeArtifacts,
) -> tuple[TelemetryDispatcher, list[TelemetrySinkError]]:
    """Build telemetry dispatcher from runtime config and artifact writer."""

    if config.mode == "off":
        return TelemetryDispatcher(_sinks=()), []

    sinks: list[TelemetrySink] = []
    init_errors: list[TelemetrySinkError] = []

    # Local sink is canonical and mandatory whenever telemetry is enabled.
    sinks.append(
        LocalTelemetrySink(
            _write_event=artifacts.write_telemetry_event,
            _write_generation_summary=artifacts.write_telemetry_generation_summary,
            _write_front_snapshot=artifacts.write_telemetry_front_snapshot,
            _write_run_summary=artifacts.write_telemetry_run_summary,
        )
    )

    if "wandb" in config.sinks:
        try:
            sinks.append(WandbTelemetrySink(run_id=run_id))
        except BaseException as exc:
            init_errors.append(
                TelemetrySinkError(
                    sink_id="wandb",
                    operation="init",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )

    return TelemetryDispatcher(_sinks=tuple(sinks)), init_errors
