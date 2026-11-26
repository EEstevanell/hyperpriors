"""Telemetry sink contracts."""

from __future__ import annotations

from typing import Protocol


class TelemetrySink(Protocol):
    """Contract for telemetry sink fan-out targets."""

    @property
    def sink_id(self) -> str:
        """Stable sink identifier used in error reporting."""

    def emit_event(self, row: dict[str, object]) -> None:
        """Emit one telemetry event row."""

    def emit_generation_summary(self, row: dict[str, object]) -> None:
        """Emit one telemetry generation summary row."""

    def emit_front_snapshot(self, row: dict[str, object]) -> None:
        """Emit one telemetry front snapshot row."""

    def emit_run_summary(self, row: dict[str, object]) -> None:
        """Emit telemetry run summary payload."""

    def close(self) -> None:
        """Release sink resources."""
