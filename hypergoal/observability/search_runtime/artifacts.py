"""Run-scoped artifact writers for interactive search runtime."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, TextIO

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.search_runtime.messages import CommandExecutionMessage
from hypergoal.observability.search_runtime.state_models import ModelSnapshotRow

if TYPE_CHECKING:
    from hypergoal.optimization.search.model_updates import (
        ModelDriftSummary,
        ModelUpdateRecord,
    )


@dataclass(slots=True)
class SearchRuntimeArtifacts:
    """Thread-safe run artifact writer bundle."""

    run_id: str
    artifacts_root: Path
    _events_fp: TextIO
    _errors_fp: TextIO
    _commands_fp: TextIO | None
    _snapshots_fp: TextIO | None
    _runtime_metrics_fp: TextIO | None
    _model_updates_fp: TextIO | None
    _model_drift_summary_fp: TextIO | None
    _telemetry_events_fp: TextIO | None
    _telemetry_generation_summary_fp: TextIO | None
    _telemetry_front_snapshots_fp: TextIO | None
    _lock: Lock
    _closed: bool = False

    @classmethod
    def open(
        cls,
        *,
        run_id: str,
        artifacts_root: Path,
        interactive_enabled: bool,
        model_updates_enabled: bool = False,
        model_drift_summary_enabled: bool | None = None,
        telemetry_enabled: bool = False,
    ) -> "SearchRuntimeArtifacts":
        artifacts_root.mkdir(parents=True, exist_ok=True)
        events_fp = (artifacts_root / "events.jsonl").open("w", encoding="utf-8")
        errors_fp = (artifacts_root / "errors.jsonl").open("w", encoding="utf-8")

        commands_fp: TextIO | None = None
        snapshots_fp: TextIO | None = None
        runtime_metrics_fp: TextIO | None = None
        model_updates_fp: TextIO | None = None
        model_drift_summary_fp: TextIO | None = None
        telemetry_events_fp: TextIO | None = None
        telemetry_generation_summary_fp: TextIO | None = None
        telemetry_front_snapshots_fp: TextIO | None = None
        if interactive_enabled:
            commands_fp = (artifacts_root / "interactive_commands.jsonl").open(
                "w", encoding="utf-8"
            )
            snapshots_fp = (artifacts_root / "model_snapshots.jsonl").open(
                "w", encoding="utf-8"
            )
            runtime_metrics_fp = (
                artifacts_root / "interactive_runtime_metrics.jsonl"
            ).open("w", encoding="utf-8")
        drift_enabled = (
            bool(model_updates_enabled)
            if model_drift_summary_enabled is None
            else bool(model_drift_summary_enabled)
        )
        if model_updates_enabled:
            model_updates_fp = (artifacts_root / "model_updates.jsonl").open(
                "w", encoding="utf-8"
            )
        if drift_enabled:
            model_drift_summary_fp = (
                artifacts_root / "model_drift_summary.jsonl"
            ).open("w", encoding="utf-8")
        if telemetry_enabled:
            telemetry_events_fp = (artifacts_root / "telemetry_events.jsonl").open(
                "w", encoding="utf-8"
            )
            telemetry_generation_summary_fp = (
                artifacts_root / "telemetry_generation_summary.jsonl"
            ).open("w", encoding="utf-8")
            telemetry_front_snapshots_fp = (
                artifacts_root / "telemetry_front_snapshots.jsonl"
            ).open("w", encoding="utf-8")

        return cls(
            run_id=run_id,
            artifacts_root=artifacts_root,
            _events_fp=events_fp,
            _errors_fp=errors_fp,
            _commands_fp=commands_fp,
            _snapshots_fp=snapshots_fp,
            _runtime_metrics_fp=runtime_metrics_fp,
            _model_updates_fp=model_updates_fp,
            _model_drift_summary_fp=model_drift_summary_fp,
            _telemetry_events_fp=telemetry_events_fp,
            _telemetry_generation_summary_fp=telemetry_generation_summary_fp,
            _telemetry_front_snapshots_fp=telemetry_front_snapshots_fp,
            _lock=Lock(),
        )

    def write_event(self, payload: dict[str, object]) -> None:
        self._write_line(self._events_fp, payload)

    def write_error(self, payload: dict[str, object]) -> None:
        self._write_line(self._errors_fp, payload)

    def write_command(self, payload: CommandExecutionMessage) -> None:
        if self._commands_fp is None:
            return
        row = {
            "command_id": payload.command_id,
            "phase": payload.phase,
            "timestamp": payload.timestamp,
            "command": payload.raw_command,
            "status": payload.status,
            "action": payload.action,
            "message": payload.message,
            "metadata": payload.metadata,
        }
        self._write_line(self._commands_fp, row)

    def write_runtime_metric(
        self,
        *,
        timestamp: str,
        metric_type: str,
        value: float,
        unit: str,
        metadata: dict[str, object],
    ) -> None:
        if self._runtime_metrics_fp is None:
            return
        row = {
            "timestamp": timestamp,
            "metric_type": metric_type,
            "value": float(value),
            "unit": unit,
            "metadata": metadata,
        }
        self._write_line(self._runtime_metrics_fp, row)

    def write_model_update(self, payload: "ModelUpdateRecord") -> None:
        if self._model_updates_fp is None:
            return
        self._write_line(self._model_updates_fp, payload.to_dict())

    def write_model_drift_summary(self, payload: "ModelDriftSummary") -> None:
        if self._model_drift_summary_fp is None:
            return
        self._write_line(self._model_drift_summary_fp, payload.to_dict())

    def write_telemetry_event(self, payload: dict[str, object]) -> None:
        if self._telemetry_events_fp is None:
            return
        self._write_line(self._telemetry_events_fp, payload)

    def write_telemetry_generation_summary(self, payload: dict[str, object]) -> None:
        if self._telemetry_generation_summary_fp is None:
            return
        self._write_line(self._telemetry_generation_summary_fp, payload)

    def write_telemetry_front_snapshot(self, payload: dict[str, object]) -> None:
        if self._telemetry_front_snapshots_fp is None:
            return
        self._write_line(self._telemetry_front_snapshots_fp, payload)

    def write_telemetry_run_summary(self, payload: dict[str, object]) -> None:
        target = self.artifacts_root / "telemetry_run_summary.json"
        with self._lock:
            target.write_text(
                json.dumps(payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )

    def write_model_snapshot(self, snapshot: ModelSnapshotRow) -> None:
        if self._snapshots_fp is None:
            return
        self._write_line(self._snapshots_fp, snapshot.to_dict())

    def model_graph_paths(self, *, generation: int, graph_mode: str) -> dict[str, Path]:
        """Return deterministic model-graph artifact paths for one generation."""

        from hypergoal.observability.search_runtime.model_graph import (
            build_model_graph_filenames,
        )

        filenames = build_model_graph_filenames(
            generation=int(generation),
            graph_mode=graph_mode,
        )
        return {key: self.artifacts_root / name for key, name in filenames.items()}

    def write_model_graph(
        self,
        *,
        generation: int,
        graph_mode: str,
        payload: dict[str, object],
        dot_source: str,
    ) -> dict[str, Path]:
        """Persist model graph JSON and DOT artifacts."""

        paths = self.model_graph_paths(
            generation=int(generation),
            graph_mode=graph_mode,
        )
        json_path = paths["json"]
        dot_path = paths["dot"]
        with self._lock:
            json_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            dot_path.write_text(dot_source, encoding="utf-8")
        return paths

    def write_best_candidates(self, *, state: RunViewState, mode: str) -> None:
        payload = {
            "run_id": self.run_id,
            "mode": mode,
            "best_score": state.best_score,
            "best_pipeline_hash": state.best_pipeline_hash,
            "total_evaluated": state.total_evaluated,
            "success_count": state.success_count,
            "error_count": state.error_count,
            "top_candidates": [c.to_dict() for c in state.top_candidates],
        }
        target = self.artifacts_root / "best_candidates.json"
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def close(self) -> None:
        if self._closed:
            return
        self._events_fp.close()
        self._errors_fp.close()
        if self._commands_fp is not None:
            self._commands_fp.close()
        if self._snapshots_fp is not None:
            self._snapshots_fp.close()
        if self._runtime_metrics_fp is not None:
            self._runtime_metrics_fp.close()
        if self._model_updates_fp is not None:
            self._model_updates_fp.close()
        if self._model_drift_summary_fp is not None:
            self._model_drift_summary_fp.close()
        if self._telemetry_events_fp is not None:
            self._telemetry_events_fp.close()
        if self._telemetry_generation_summary_fp is not None:
            self._telemetry_generation_summary_fp.close()
        if self._telemetry_front_snapshots_fp is not None:
            self._telemetry_front_snapshots_fp.close()
        self._closed = True

    def _write_line(self, fp: TextIO, payload: dict[str, object]) -> None:
        with self._lock:
            fp.write(json.dumps(payload, sort_keys=True) + "\n")
            fp.flush()
