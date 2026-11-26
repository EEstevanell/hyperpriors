"""Advanced telemetry metrics computed in `telemetry_mode=full`."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import math

from hypergoal.observability.telemetry.config import TelemetryMode


@dataclass(slots=True)
class AdvancedTelemetryMetricsState:
    """State container for advanced telemetry metrics."""

    objective_targets: dict[str, float] = field(default_factory=dict)
    time_to_target_s: float | None = None
    time_to_target_unavailable_reason: str | None = "target_not_configured"
    anytime_points: list[tuple[float, float]] = field(default_factory=list)
    latest_anytime_elapsed_s: float | None = None
    anytime_auc: float | None = None
    anytime_auc_unavailable_reason: str | None = "insufficient_observations"

    def configure_from_run_start(self, *, payload: dict[str, object]) -> None:
        self.objective_targets = _parse_objective_targets(payload)
        self.time_to_target_s = None
        self.time_to_target_unavailable_reason = (
            "target_not_reached" if self.objective_targets else "target_not_configured"
        )
        self.anytime_points = []
        self.latest_anytime_elapsed_s = None
        self.anytime_auc = None
        self.anytime_auc_unavailable_reason = "insufficient_observations"

    def on_success_evaluation(
        self,
        *,
        mode: TelemetryMode,
        timestamp: str,
        metrics: dict[str, float],
        best_so_far: dict[str, float],
        objective_names: tuple[str, ...],
        maximize_by_objective: dict[str, bool],
        run_start_unix_s: float | None,
    ) -> None:
        if mode != "full":
            return
        self._maybe_update_time_to_target(
            timestamp=timestamp,
            best_so_far=best_so_far,
            maximize_by_objective=maximize_by_objective,
            run_start_unix_s=run_start_unix_s,
        )
        self._maybe_update_anytime_auc(
            timestamp=timestamp,
            metrics=metrics,
            best_so_far=best_so_far,
            objective_names=objective_names,
            maximize_by_objective=maximize_by_objective,
            run_start_unix_s=run_start_unix_s,
        )

    def time_to_target_payload(
        self, *, mode: TelemetryMode
    ) -> tuple[float | None, str | None]:
        if mode != "full":
            return None, "telemetry_mode_basic"
        return self.time_to_target_s, self.time_to_target_unavailable_reason

    def anytime_auc_payload(
        self, *, mode: TelemetryMode
    ) -> tuple[float | None, str | None]:
        if mode != "full":
            return None, "telemetry_mode_basic"
        return self.anytime_auc, self.anytime_auc_unavailable_reason

    def _maybe_update_time_to_target(
        self,
        *,
        timestamp: str,
        best_so_far: dict[str, float],
        maximize_by_objective: dict[str, bool],
        run_start_unix_s: float | None,
    ) -> None:
        if self.time_to_target_s is not None:
            return
        if not self.objective_targets:
            self.time_to_target_unavailable_reason = "target_not_configured"
            return

        elapsed_s = _elapsed_seconds(
            run_start_unix_s=run_start_unix_s,
            timestamp=timestamp,
        )
        if elapsed_s is None:
            self.time_to_target_unavailable_reason = "run_start_timestamp_invalid"
            return

        for name, target in self.objective_targets.items():
            current = best_so_far.get(name)
            if current is None:
                self.time_to_target_unavailable_reason = "target_not_reached"
                return
            maximize = maximize_by_objective.get(name, True)
            if maximize and current < target:
                self.time_to_target_unavailable_reason = "target_not_reached"
                return
            if not maximize and current > target:
                self.time_to_target_unavailable_reason = "target_not_reached"
                return

        self.time_to_target_s = elapsed_s
        self.time_to_target_unavailable_reason = None

    def _maybe_update_anytime_auc(
        self,
        *,
        timestamp: str,
        metrics: dict[str, float],
        best_so_far: dict[str, float],
        objective_names: tuple[str, ...],
        maximize_by_objective: dict[str, bool],
        run_start_unix_s: float | None,
    ) -> None:
        primary_objective = _primary_objective_name(
            objective_names=objective_names,
            metrics=metrics,
        )
        if primary_objective is None:
            self.anytime_auc_unavailable_reason = "primary_objective_missing"
            return

        best_value = best_so_far.get(primary_objective)
        if best_value is None:
            self.anytime_auc_unavailable_reason = "insufficient_observations"
            return

        elapsed_s = _elapsed_seconds(
            run_start_unix_s=run_start_unix_s,
            timestamp=timestamp,
        )
        if elapsed_s is None:
            self.anytime_auc_unavailable_reason = "run_start_timestamp_invalid"
            return

        maximize = maximize_by_objective.get(primary_objective, True)
        incumbent = best_value if maximize else -best_value

        if self.anytime_points:
            last_elapsed, last_value = self.anytime_points[-1]
            elapsed_s = max(elapsed_s, last_elapsed)
            incumbent = max(incumbent, last_value)
            if elapsed_s == last_elapsed:
                self.anytime_points[-1] = (elapsed_s, incumbent)
            else:
                self.anytime_points.append((elapsed_s, incumbent))
        else:
            self.anytime_points.append((elapsed_s, incumbent))

        self.latest_anytime_elapsed_s = elapsed_s
        anytime_auc = _compute_anytime_auc(
            points=self.anytime_points,
            final_elapsed_s=self.latest_anytime_elapsed_s,
        )
        if anytime_auc is None:
            self.anytime_auc = None
            self.anytime_auc_unavailable_reason = "insufficient_observations"
            return

        self.anytime_auc = anytime_auc
        self.anytime_auc_unavailable_reason = None


def _primary_objective_name(
    *, objective_names: tuple[str, ...], metrics: dict[str, float]
) -> str | None:
    if objective_names:
        return objective_names[0]
    if metrics:
        return sorted(metrics)[0]
    return None


def _parse_objective_targets(payload: dict[str, object]) -> dict[str, float]:
    raw = payload.get("objective_targets")
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, float] = {}
    for key, value in raw.items():
        number = _as_finite_float(value)
        if number is None:
            continue
        parsed[str(key)] = number
    return parsed


def _compute_anytime_auc(
    *,
    points: list[tuple[float, float]],
    final_elapsed_s: float | None,
) -> float | None:
    if not points:
        return None
    if final_elapsed_s is None or final_elapsed_s <= 0.0:
        return None

    area = 0.0
    prev_t = 0.0
    prev_y = 0.0
    for current_t, current_y in points:
        t = max(prev_t, float(current_t))
        y = max(prev_y, float(current_y))
        area += (t - prev_t) * ((prev_y + y) / 2.0)
        prev_t = t
        prev_y = y

    if final_elapsed_s > prev_t:
        area += (final_elapsed_s - prev_t) * prev_y

    return area / final_elapsed_s


def _elapsed_seconds(*, run_start_unix_s: float | None, timestamp: str) -> float | None:
    if run_start_unix_s is None:
        return None
    event_unix_s = _parse_iso_timestamp_to_unix_s(timestamp)
    if event_unix_s is None:
        return None
    return max(0.0, event_unix_s - run_start_unix_s)


def _parse_iso_timestamp_to_unix_s(timestamp: str) -> float | None:
    try:
        dt = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _as_finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number
