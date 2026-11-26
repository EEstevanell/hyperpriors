"""Local telemetry sink writing canonical JSONL/JSON artifacts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class LocalTelemetrySink:
    """Local sink adapter backed by run artifact writers."""

    _write_event: Callable[[dict[str, object]], None]
    _write_generation_summary: Callable[[dict[str, object]], None]
    _write_front_snapshot: Callable[[dict[str, object]], None]
    _write_run_summary: Callable[[dict[str, object]], None]

    @property
    def sink_id(self) -> str:
        return "local"

    def emit_event(self, row: dict[str, object]) -> None:
        self._write_event(row)

    def emit_generation_summary(self, row: dict[str, object]) -> None:
        self._write_generation_summary(row)

    def emit_front_snapshot(self, row: dict[str, object]) -> None:
        self._write_front_snapshot(row)

    def emit_run_summary(self, row: dict[str, object]) -> None:
        self._write_run_summary(row)

    def close(self) -> None:
        return None
