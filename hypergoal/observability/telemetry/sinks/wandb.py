"""Optional Weights & Biases telemetry sink."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run


class WandbTelemetrySink:
    """Best-effort W&B sink; optional dependency and opt-in only."""

    def __init__(self, *, run_id: str) -> None:
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - dependency-gated
            raise RuntimeError(
                "wandb sink requested but `wandb` is not installed."
            ) from exc

        project = os.environ.get("HYPERGOAL_WANDB_PROJECT", "hypergoal")
        mode = os.environ.get("WANDB_MODE", "offline")
        run = wandb.init(
            project=project,
            name=run_id,
            reinit=True,
            mode=mode,
        )
        if run is None:  # pragma: no cover - defensive
            raise RuntimeError("wandb.init returned None for telemetry sink.")
        self._run: Run = run

    @property
    def sink_id(self) -> str:
        return "wandb"

    def emit_event(self, row: dict[str, object]) -> None:
        self._run.log({"telemetry/event": json.dumps(row, sort_keys=True)})

    def emit_generation_summary(self, row: dict[str, object]) -> None:
        self._run.log({"telemetry/generation_summary": json.dumps(row, sort_keys=True)})

    def emit_front_snapshot(self, row: dict[str, object]) -> None:
        self._run.log({"telemetry/front_snapshot": json.dumps(row, sort_keys=True)})

    def emit_run_summary(self, row: dict[str, object]) -> None:
        self._run.summary["telemetry/run_summary"] = json.dumps(row, sort_keys=True)

    def close(self) -> None:
        self._run.finish()
