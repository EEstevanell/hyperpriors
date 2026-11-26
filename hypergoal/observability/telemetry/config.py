"""Telemetry runtime configuration models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TelemetryMode = Literal["off", "basic", "full"]
TelemetrySink = Literal["local", "wandb"]


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    """Resolved telemetry runtime configuration."""

    mode: TelemetryMode
    sinks: tuple[TelemetrySink, ...]
    snapshot_period_s: float
    hypervolume_reference: tuple[float, ...] | None
    emit_periodic_snapshots: bool = True

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "mode": self.mode,
            "sinks": list(self.sinks),
            "snapshot_period_s": float(self.snapshot_period_s),
            "emit_periodic_snapshots": bool(self.emit_periodic_snapshots),
        }
        payload["hypervolume_reference"] = (
            list(self.hypervolume_reference)
            if self.hypervolume_reference is not None
            else None
        )
        return payload
