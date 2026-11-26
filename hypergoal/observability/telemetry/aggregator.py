"""Search telemetry aggregation for canonical run diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
import math

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.telemetry.advanced_metrics import (
    AdvancedTelemetryMetricsState,
)
from hypergoal.observability.telemetry.config import TelemetryConfig, TelemetryMode
from hypergoal.observability.telemetry.schema import TELEMETRY_SCHEMA_VERSION


@dataclass(slots=True)
class TelemetryIngestResult:
    """Emission bundle produced after one telemetry ingest step."""

    event_rows: list[dict[str, object]] = field(default_factory=list)
    generation_summary_row: dict[str, object] | None = None
    front_snapshot_row: dict[str, object] | None = None
    run_summary_row: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class _TelemetryCandidate:
    generation: int
    evaluation_id: str | None
    evaluation_seq: int | None
    pipeline_hash: str | None
    metrics: dict[str, float]


class SearchTelemetryAggregator:
    """Aggregate run events into telemetry artifacts and summaries."""

    _SUMMARY_SOURCE_BUCKETS: tuple[str, str] = ("base", "effective")

    def __init__(
        self,
        *,
        run_id: str,
        config: TelemetryConfig,
        include_model_updates: bool = True,
    ) -> None:
        self._run_id = run_id
        self._mode = config.mode
        self._sinks = config.sinks
        self._snapshot_period_s = float(config.snapshot_period_s)
        self._hypervolume_reference = config.hypervolume_reference
        self._emit_periodic_snapshots = bool(config.emit_periodic_snapshots)
        self._include_model_updates = bool(include_model_updates)

        self._objective_names: tuple[str, ...] = ()
        self._maximize: tuple[bool, ...] = ()
        self._maximize_by_objective: dict[str, bool] = {}
        self._started_at: str | None = None
        self._ended_at: str | None = None
        self._termination_reason: str | None = None
        self._run_summary_emitted = False

        self._run_start_unix_s: float | None = None
        self._last_snapshot_event_unix_s: float | None = None
        self._last_snapshot_runtime_seq: int | None = None

        self._generation_counts: dict[int, dict[str, int]] = {}
        self._generation_counts_by_source: dict[int, dict[str, dict[str, int]]] = {}
        self._generation_objective_values: dict[int, dict[str, list[float]]] = {}
        self._generation_objective_values_by_source: dict[
            int, dict[str, dict[str, list[float]]]
        ] = {}
        self._cumulative_objective_values: dict[str, list[float]] = {}
        self._generation_observable_values: dict[int, dict[str, list[float]]] = {}
        self._generation_observable_values_by_source: dict[
            int, dict[str, dict[str, list[float]]]
        ] = {}
        self._cumulative_observable_values: dict[str, list[float]] = {}
        self._best_so_far: dict[str, float] = {}
        self._best_so_far_by_generation: dict[int, dict[str, float]] = {}
        self._observable_best_so_far: dict[str, float] = {}
        self._observable_best_so_far_by_generation: dict[int, dict[str, float]] = {}
        self._seen_generations: set[int] = set()
        self._generation_extensions: dict[int, dict[str, object]] = {}
        self._observable_names: tuple[str, ...] = ()
        self._maximize_by_observable: dict[str, bool] = {}

        self._pareto_archive: list[_TelemetryCandidate] = []
        self._evaluation_start_timestamps: dict[int, str] = {}
        self._latency_samples_ms: list[float] = []

        self._total_evaluated = 0
        self._total_success = 0
        self._total_error = 0
        self._pipeline_hashes_seen: set[str] = set()
        self._pipeline_hash_observations = 0
        self._duplicate_pipeline_count = 0
        self._source_counts: dict[str, int] = {}

        self._advanced_metrics = AdvancedTelemetryMetricsState()

    @property
    def mode(self) -> TelemetryMode:
        return self._mode

    @property
    def sinks(self) -> tuple[str, ...]:
        return tuple(self._sinks)

    def ingest(
        self,
        *,
        runtime_seq: int,
        event: RunEvent,
        state: RunViewState,
    ) -> TelemetryIngestResult:
        _ = state
        result = TelemetryIngestResult()

        result.event_rows.append(
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "event_type": event.event_type,
                "timestamp": event.timestamp,
                "run_id": self._run_id,
                "runtime_seq": int(runtime_seq),
                "payload": event.to_dict(),
            }
        )

        self._apply_event(event=event)

        if self._mode == "full" and self._emit_periodic_snapshots:
            snapshot = self._maybe_build_snapshot_event(
                runtime_seq=runtime_seq,
                timestamp=event.timestamp,
                source_event=event.event_type,
            )
            if snapshot is not None:
                result.event_rows.append(snapshot)

        if event.event_type == "generation_end" and event.generation is not None:
            result.generation_summary_row = self._build_generation_summary(
                generation=int(event.generation),
                timestamp=event.timestamp,
                state=state,
            )
            result.front_snapshot_row = self._build_front_snapshot(
                generation=int(event.generation),
                timestamp=event.timestamp,
            )

        if event.event_type == "run_end":
            if event.payload and isinstance(
                event.payload.get("termination_reason"), str
            ):
                self._termination_reason = str(event.payload.get("termination_reason"))
            self._ended_at = event.timestamp
            result.run_summary_row = self._build_run_summary(state=state)

        return result

    def finalize_with_state(
        self,
        *,
        state: RunViewState,
        timestamp: str,
    ) -> dict[str, object] | None:
        if self._run_summary_emitted:
            return None
        if self._started_at is None:
            self._started_at = timestamp
        self._ended_at = timestamp
        self._termination_reason = (
            "stopped" if state.stop_requested else "max_generations_reached"
        )
        return self._build_run_summary(state=state)

    def _apply_event(self, *, event: RunEvent) -> None:
        event_unix_s = _parse_iso_timestamp_to_unix_s(event.timestamp)
        if (
            event_unix_s is not None
            and self._run_start_unix_s is None
            and event.event_type == "run_start"
        ):
            self._run_start_unix_s = event_unix_s

        if event.event_type == "run_start":
            if self._started_at is None:
                self._started_at = event.timestamp
            payload = event.payload or {}
            raw_objectives = payload.get("objectives")
            if isinstance(raw_objectives, list):
                self._objective_names = tuple(str(x) for x in raw_objectives)
            raw_maximize = payload.get("maximize")
            if isinstance(raw_maximize, list):
                self._maximize = tuple(bool(x) for x in raw_maximize)
            self._maximize_by_objective = {
                name: (bool(self._maximize[idx]) if idx < len(self._maximize) else True)
                for idx, name in enumerate(self._objective_names)
            }
            raw_observables = payload.get("observables")
            if isinstance(raw_observables, list):
                self._observable_names = tuple(str(x) for x in raw_observables)
            raw_observable_maximize = payload.get("observables_maximize")
            observable_maximize = (
                tuple(bool(x) for x in raw_observable_maximize)
                if isinstance(raw_observable_maximize, list)
                else ()
            )
            self._maximize_by_observable = {
                name: (
                    bool(observable_maximize[idx])
                    if idx < len(observable_maximize)
                    else True
                )
                for idx, name in enumerate(self._observable_names)
            }
            self._advanced_metrics.configure_from_run_start(payload=payload)
            return

        if event.event_type == "generation_start" and event.generation is not None:
            self._seen_generations.add(int(event.generation))
            return

        if event.event_type == "generation_end" and event.generation is not None:
            generation = int(event.generation)
            payload = event.payload or {}
            raw_extensions = payload.get("generation_extensions")
            if isinstance(raw_extensions, Mapping):
                self._generation_extensions[generation] = {
                    str(key): value
                    for key, value in sorted(raw_extensions.items())
                    if isinstance(key, str)
                }
            self._best_so_far_by_generation[generation] = dict(self._best_so_far)
            self._observable_best_so_far_by_generation[generation] = dict(
                self._observable_best_so_far
            )
            return

        if event.event_type == "evaluation_start" and event.evaluation_seq is not None:
            self._evaluation_start_timestamps[int(event.evaluation_seq)] = (
                event.timestamp
            )
            return

        if event.event_type != "evaluation_end":
            return

        generation = int(event.generation) if event.generation is not None else -1
        self._seen_generations.add(generation)
        counts = self._generation_counts.setdefault(
            generation,
            {"evaluated": 0, "success": 0, "error": 0},
        )
        counts["evaluated"] += 1
        self._total_evaluated += 1

        self._record_latency(event=event)
        normalized_source = self._normalize_source(source=event.source)
        self._record_source(source=normalized_source)
        self._record_generation_source_count(
            generation=generation,
            source=normalized_source,
            status=event.status,
        )
        self._record_pipeline_hash(pipeline_hash=event.pipeline_hash)

        if event.status == "SUCCESS" and event.metrics:
            counts["success"] += 1
            self._total_success += 1
            self._record_objective_values(generation=generation, metrics=event.metrics)
            self._record_objective_values_by_source(
                generation=generation,
                source=normalized_source,
                metrics=event.metrics,
            )
            self._update_best_so_far(metrics=event.metrics)
            observables = _extract_numeric_mapping(
                mapping=(event.payload or {}).get("observations")
            )
            if observables:
                self._record_observable_values(
                    generation=generation,
                    metrics=observables,
                )
                self._record_observable_values_by_source(
                    generation=generation,
                    source=normalized_source,
                    metrics=observables,
                )
                self._update_observable_best_so_far(metrics=observables)
            self._update_pareto_archive(event=event)
            self._advanced_metrics.on_success_evaluation(
                mode=self._mode,
                timestamp=event.timestamp,
                metrics=event.metrics,
                best_so_far=self._best_so_far,
                objective_names=self._objective_names,
                maximize_by_objective=self._maximize_by_objective,
                run_start_unix_s=self._run_start_unix_s,
            )
            return

        counts["error"] += 1
        self._total_error += 1

    def _record_latency(self, *, event: RunEvent) -> None:
        seq = event.evaluation_seq
        if seq is None:
            return
        started = self._evaluation_start_timestamps.pop(int(seq), None)
        if started is None:
            return
        latency = _latency_ms(started, event.timestamp)
        if latency is None:
            return
        self._latency_samples_ms.append(latency)
        if len(self._latency_samples_ms) > 2048:
            self._latency_samples_ms[:] = self._latency_samples_ms[-2048:]

    def _record_objective_values(
        self,
        *,
        generation: int,
        metrics: dict[str, float],
    ) -> None:
        generation_values = self._generation_objective_values.setdefault(generation, {})
        for name, value in metrics.items():
            number = _as_finite_float(value)
            if number is None:
                continue
            generation_values.setdefault(name, []).append(number)
            self._cumulative_objective_values.setdefault(name, []).append(number)

    def _record_objective_values_by_source(
        self,
        *,
        generation: int,
        source: str | None,
        metrics: dict[str, float],
    ) -> None:
        source_key = self._normalize_source(source=source)
        if source_key is None:
            return
        by_source = self._generation_objective_values_by_source.setdefault(generation, {})
        source_values = by_source.setdefault(source_key, {})
        for name, value in metrics.items():
            number = _as_finite_float(value)
            if number is None:
                continue
            source_values.setdefault(name, []).append(number)

    def _record_observable_values(
        self,
        *,
        generation: int,
        metrics: dict[str, float],
    ) -> None:
        generation_values = self._generation_observable_values.setdefault(generation, {})
        for name, value in metrics.items():
            number = _as_finite_float(value)
            if number is None:
                continue
            generation_values.setdefault(name, []).append(number)
            self._cumulative_observable_values.setdefault(name, []).append(number)

    def _record_observable_values_by_source(
        self,
        *,
        generation: int,
        source: str | None,
        metrics: dict[str, float],
    ) -> None:
        source_key = self._normalize_source(source=source)
        if source_key is None:
            return
        by_source = self._generation_observable_values_by_source.setdefault(generation, {})
        source_values = by_source.setdefault(source_key, {})
        for name, value in metrics.items():
            number = _as_finite_float(value)
            if number is None:
                continue
            source_values.setdefault(name, []).append(number)

    def _update_best_so_far(self, *, metrics: dict[str, float]) -> None:
        for name, value in metrics.items():
            number = _as_finite_float(value)
            if number is None:
                continue
            maximize = self._maximize_by_objective.get(str(name), True)
            current = self._best_so_far.get(name)
            if current is None:
                self._best_so_far[name] = number
                continue
            if maximize and number > current:
                self._best_so_far[name] = number
            if not maximize and number < current:
                self._best_so_far[name] = number

    def _update_observable_best_so_far(self, *, metrics: dict[str, float]) -> None:
        for name, value in metrics.items():
            number = _as_finite_float(value)
            if number is None:
                continue
            maximize = self._maximize_by_observable.get(str(name), True)
            current = self._observable_best_so_far.get(name)
            if current is None:
                self._observable_best_so_far[name] = number
                continue
            if maximize and number > current:
                self._observable_best_so_far[name] = number
            if not maximize and number < current:
                self._observable_best_so_far[name] = number

    def _update_pareto_archive(self, *, event: RunEvent) -> None:
        objective_names = self._objective_names
        if not objective_names or not event.metrics:
            return
        point: dict[str, float] = {}
        for name in objective_names:
            if name not in event.metrics:
                return
            number = _as_finite_float(event.metrics[name])
            if number is None:
                return
            point[name] = number
        self._pareto_archive.append(
            _TelemetryCandidate(
                generation=int(event.generation or 0),
                evaluation_id=event.evaluation_id,
                evaluation_seq=event.evaluation_seq,
                pipeline_hash=event.pipeline_hash,
                metrics=point,
            )
        )
        self._pareto_archive = _pareto_front(
            candidates=self._pareto_archive,
            objective_names=objective_names,
            maximize=self._maximize,
        )

    def _build_generation_summary(
        self,
        *,
        generation: int,
        timestamp: str,
        state: RunViewState,
    ) -> dict[str, object]:
        counts = self._generation_counts.get(
            generation,
            {"evaluated": 0, "success": 0, "error": 0},
        )
        objective_stats: dict[str, object] = {}
        generation_values = self._generation_objective_values.get(generation, {})

        names: tuple[str, ...]
        if self._objective_names:
            names = self._objective_names
        else:
            names = tuple(sorted(self._cumulative_objective_values))

        for name in names:
            objective_stats[name] = {
                "generation": _describe_values(generation_values.get(name, [])),
                "cumulative": _describe_values(
                    self._cumulative_objective_values.get(name, [])
                ),
            }

        observable_stats: dict[str, object] = {}
        observable_names = (
            self._observable_names
            if self._observable_names
            else tuple(sorted(self._cumulative_observable_values))
        )
        for name in observable_names:
            observable_stats[name] = {
                "generation": _describe_values(
                    self._generation_observable_values.get(generation, {}).get(name, [])
                ),
                "cumulative": _describe_values(
                    self._cumulative_observable_values.get(name, [])
                ),
            }

        objective_stats_by_source = self._build_source_metric_stats(
            by_source=self._generation_objective_values_by_source.get(generation, {}),
            source_buckets=self._SUMMARY_SOURCE_BUCKETS,
        )
        observable_stats_by_source = self._build_source_metric_stats(
            by_source=self._generation_observable_values_by_source.get(generation, {}),
            source_buckets=self._SUMMARY_SOURCE_BUCKETS,
        )
        objective_deltas = self._build_overall_deltas(
            generation=generation,
            current_values=generation_values,
            previous_values=self._generation_objective_values.get(generation - 1, {}),
            maximize_by_metric=self._maximize_by_objective,
            current_best_so_far=self._best_so_far_by_generation.get(generation, {}),
            previous_best_so_far=self._best_so_far_by_generation.get(generation - 1, {}),
        )
        observable_deltas = self._build_overall_deltas(
            generation=generation,
            current_values=self._generation_observable_values.get(generation, {}),
            previous_values=self._generation_observable_values.get(generation - 1, {}),
            maximize_by_metric=self._maximize_by_observable,
            current_best_so_far=self._observable_best_so_far_by_generation.get(
                generation, {}
            ),
            previous_best_so_far=self._observable_best_so_far_by_generation.get(
                generation - 1, {}
            ),
        )
        objective_deltas_by_source = self._build_source_deltas(
            generation=generation,
            current_by_source=self._generation_objective_values_by_source.get(
                generation, {}
            ),
            previous_by_source=self._generation_objective_values_by_source.get(
                generation - 1, {}
            ),
            maximize_by_metric=self._maximize_by_objective,
        )
        observable_deltas_by_source = self._build_source_deltas(
            generation=generation,
            current_by_source=self._generation_observable_values_by_source.get(
                generation, {}
            ),
            previous_by_source=self._generation_observable_values_by_source.get(
                generation - 1, {}
            ),
            maximize_by_metric=self._maximize_by_observable,
        )
        source_comparison = self._build_source_comparison(generation=generation)

        hypervolume, hypervolume_reason = self._hypervolume()
        throughput = self._throughput_evals_per_s(timestamp=timestamp)
        unique_pipeline_ratio = None
        duplicate_pipeline_ratio = None
        if self._pipeline_hash_observations > 0:
            unique_pipeline_ratio = (
                len(self._pipeline_hashes_seen) / self._pipeline_hash_observations
            )
            duplicate_pipeline_ratio = (
                self._duplicate_pipeline_count / self._pipeline_hash_observations
            )

        time_to_target, time_to_target_reason = (
            self._advanced_metrics.time_to_target_payload(mode=self._mode)
        )
        anytime_auc, anytime_auc_reason = self._advanced_metrics.anytime_auc_payload(
            mode=self._mode
        )

        row: dict[str, object] = {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "timestamp": timestamp,
            "run_id": self._run_id,
            "generation": int(generation),
            "evaluated_count": int(counts["evaluated"]),
            "success_count": int(counts["success"]),
            "error_count": int(counts["error"]),
            "pareto_front_size": int(len(self._pareto_archive)),
            "objective_stats": objective_stats,
            "best_so_far": {
                key: float(value) for key, value in sorted(self._best_so_far.items())
            },
            "hypervolume": hypervolume,
            "hypervolume_unavailable_reason": hypervolume_reason,
            "throughput_evals_per_s": throughput,
            "latency_p50_ms": _quantile(self._latency_samples_ms, 0.50),
            "latency_p95_ms": _quantile(self._latency_samples_ms, 0.95),
            "latency_p99_ms": _quantile(self._latency_samples_ms, 0.99),
            "unique_pipeline_ratio": unique_pipeline_ratio,
            "duplicate_pipeline_ratio": duplicate_pipeline_ratio,
            "source_counts": dict(sorted(self._source_counts.items())),
            "time_to_target_s": time_to_target,
            "time_to_target_unavailable_reason": time_to_target_reason,
            "anytime_auc": anytime_auc,
            "anytime_auc_unavailable_reason": anytime_auc_reason,
            "objective_stats_by_source": objective_stats_by_source,
            "objective_deltas": objective_deltas,
            "objective_deltas_by_source": objective_deltas_by_source,
            "source_comparison": source_comparison,
        }
        if observable_stats:
            row["observable_stats"] = observable_stats
            row["observable_stats_by_source"] = observable_stats_by_source
            row["observable_deltas"] = observable_deltas
            row["observable_deltas_by_source"] = observable_deltas_by_source
        for key, value in self._generation_extensions.get(generation, {}).items():
            if key in row:
                raise ValueError(
                    "generation extension collides with telemetry summary key "
                    f"{key!r} for generation={generation}."
                )
            row[key] = value
        model_updates = self._model_update_summary_from_state(
            state=state,
            generation=generation,
        )
        if model_updates is not None:
            row["model_updates"] = model_updates
        return row

    def _model_update_summary_from_state(
        self,
        *,
        state: RunViewState,
        generation: int,
    ) -> dict[str, object] | None:
        if not self._include_model_updates:
            return None
        snapshot = next(
            (
                row
                for row in reversed(state.model_snapshots)
                if int(row.generation) == int(generation)
            ),
            None,
        )
        if snapshot is None:
            return None

        payload: dict[str, object] = {
            "parameter_counts": {
                "categorical": int(snapshot.categorical_count),
                "boolean": int(snapshot.boolean_count),
                "numeric": int(snapshot.numeric_count),
            },
            "top_target_deltas": [
                {
                    "target": row.target,
                    "abs_delta": row.score,
                    "signed_delta": row.signed_delta,
                    "updates": row.updates,
                }
                for row in snapshot.top_deltas[:5]
                if row.target is not None
            ],
        }
        if snapshot.updates_total is not None:
            payload["updates_total"] = int(snapshot.updates_total)
        if snapshot.abs_delta_total is not None:
            payload["abs_delta_total"] = float(snapshot.abs_delta_total)
        if snapshot.abs_delta_by_method is not None:
            payload["abs_delta_by_method"] = {
                key: float(value)
                for key, value in sorted(snapshot.abs_delta_by_method.items())
            }
        return payload

    def _build_front_snapshot(
        self,
        *,
        generation: int,
        timestamp: str,
    ) -> dict[str, object]:
        candidates = [
            {
                "generation": int(row.generation),
                "evaluation_id": row.evaluation_id,
                "evaluation_seq": row.evaluation_seq,
                "pipeline_hash": row.pipeline_hash,
                "metrics": {k: float(v) for k, v in sorted(row.metrics.items())},
            }
            for row in self._pareto_archive
        ]
        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "timestamp": timestamp,
            "run_id": self._run_id,
            "generation": int(generation),
            "front_size": int(len(candidates)),
            "candidates": candidates,
        }

    def _build_run_summary(self, *, state: RunViewState) -> dict[str, object]:
        self._run_summary_emitted = True
        started = self._started_at or utc_now_iso_fallback()
        ended = self._ended_at or utc_now_iso_fallback()
        termination = self._termination_reason or (
            "stopped" if state.stop_requested else "max_generations_reached"
        )

        total_generations = len(self._seen_generations)
        if total_generations == 0 and state.current_generation is not None:
            total_generations = int(state.current_generation) + 1

        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "run_id": self._run_id,
            "started_at": started,
            "ended_at": ended,
            "termination_reason": termination,
            "total_generations": int(total_generations),
            "total_evaluated": int(self._total_evaluated),
            "final_pareto_front_size": int(len(self._pareto_archive)),
            "best_so_far": {
                key: float(value) for key, value in sorted(self._best_so_far.items())
            },
            "telemetry_mode": self._mode,
            "telemetry_sinks": list(self._sinks),
        }

    def _maybe_build_snapshot_event(
        self,
        *,
        runtime_seq: int,
        timestamp: str,
        source_event: str,
    ) -> dict[str, object] | None:
        event_time = _parse_iso_timestamp_to_unix_s(timestamp)
        if event_time is not None:
            if self._last_snapshot_event_unix_s is not None:
                if (
                    event_time - self._last_snapshot_event_unix_s
                ) < self._snapshot_period_s:
                    return None
            self._last_snapshot_event_unix_s = event_time
        else:
            seq_period = max(1, int(math.ceil(self._snapshot_period_s)))
            if self._last_snapshot_runtime_seq is not None:
                if (runtime_seq - self._last_snapshot_runtime_seq) < seq_period:
                    return None
            self._last_snapshot_runtime_seq = int(runtime_seq)

        hypervolume, hypervolume_reason = self._hypervolume()
        time_to_target, time_to_target_reason = (
            self._advanced_metrics.time_to_target_payload(mode=self._mode)
        )
        anytime_auc, anytime_auc_reason = self._advanced_metrics.anytime_auc_payload(
            mode=self._mode
        )

        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "event_type": "telemetry_snapshot",
            "timestamp": timestamp,
            "run_id": self._run_id,
            "runtime_seq": int(runtime_seq),
            "payload": {
                "source_event": source_event,
                "total_evaluated": int(self._total_evaluated),
                "success_count": int(self._total_success),
                "error_count": int(self._total_error),
                "pareto_front_size": int(len(self._pareto_archive)),
                "best_so_far": {
                    key: float(value)
                    for key, value in sorted(self._best_so_far.items())
                },
                "hypervolume": hypervolume,
                "hypervolume_unavailable_reason": hypervolume_reason,
                "time_to_target_s": time_to_target,
                "time_to_target_unavailable_reason": time_to_target_reason,
                "anytime_auc": anytime_auc,
                "anytime_auc_unavailable_reason": anytime_auc_reason,
            },
        }

    def _hypervolume(self) -> tuple[float | None, str | None]:
        if self._mode != "full":
            return None, "telemetry_mode_basic"
        if self._objective_names and len(self._objective_names) != 2:
            return None, "objective_dimensionality_not_2"
        if self._hypervolume_reference is None:
            return None, "hypervolume_reference_missing"
        if len(self._hypervolume_reference) != 2:
            return None, "hypervolume_reference_dimensionality_not_2"
        if not self._pareto_archive:
            return None, "pareto_front_empty"

        names = (
            self._objective_names
            if self._objective_names
            else tuple(sorted(self._pareto_archive[0].metrics))[:2]
        )
        if len(names) != 2:
            return None, "objective_names_unavailable"

        maximize = self._maximize if self._maximize else (True, True)
        points: list[tuple[float, float]] = []
        for candidate in self._pareto_archive:
            if names[0] not in candidate.metrics or names[1] not in candidate.metrics:
                continue
            p0 = float(candidate.metrics[names[0]])
            p1 = float(candidate.metrics[names[1]])
            if len(maximize) >= 2:
                p0 = p0 if maximize[0] else -p0
                p1 = p1 if maximize[1] else -p1
            points.append((p0, p1))
        if not points:
            return None, "pareto_front_empty"

        ref0 = float(self._hypervolume_reference[0])
        ref1 = float(self._hypervolume_reference[1])
        if len(maximize) >= 2:
            ref0 = ref0 if maximize[0] else -ref0
            ref1 = ref1 if maximize[1] else -ref1

        hv = _hypervolume_2d_max(points=points, reference=(ref0, ref1))
        return (None, "hypervolume_not_positive") if hv <= 0 else (float(hv), None)

    def _record_source(self, *, source: str | None) -> None:
        key = self._normalize_source(source=source)
        if key is None:
            return
        self._source_counts[key] = self._source_counts.get(key, 0) + 1

    def _record_generation_source_count(
        self,
        *,
        generation: int,
        source: str | None,
        status: str | None,
    ) -> None:
        key = self._normalize_source(source=source)
        if key is None:
            return
        counts = self._generation_counts_by_source.setdefault(generation, {}).setdefault(
            key,
            {"evaluated": 0, "success": 0, "error": 0},
        )
        counts["evaluated"] += 1
        if status == "SUCCESS":
            counts["success"] += 1
        else:
            counts["error"] += 1

    def _normalize_source(self, *, source: str | None) -> str | None:
        if not isinstance(source, str):
            return None
        key = source.strip().lower()
        return key or None

    def _record_pipeline_hash(self, *, pipeline_hash: str | None) -> None:
        if not isinstance(pipeline_hash, str):
            return
        key = pipeline_hash.strip()
        if not key:
            return
        self._pipeline_hash_observations += 1
        if key in self._pipeline_hashes_seen:
            self._duplicate_pipeline_count += 1
            return
        self._pipeline_hashes_seen.add(key)

    def _throughput_evals_per_s(self, *, timestamp: str) -> float | None:
        if self._run_start_unix_s is None:
            return None
        current_unix = _parse_iso_timestamp_to_unix_s(timestamp)
        if current_unix is None:
            return None
        elapsed_s = max(0.0, current_unix - self._run_start_unix_s)
        if elapsed_s <= 0.0:
            return None
        return self._total_evaluated / elapsed_s

    def _build_source_metric_stats(
        self,
        *,
        by_source: dict[str, dict[str, list[float]]],
        source_buckets: tuple[str, ...],
    ) -> dict[str, dict[str, dict[str, object]]]:
        payload: dict[str, dict[str, dict[str, object]]] = {}
        for source in source_buckets:
            metrics = by_source.get(source, {})
            payload[source] = {
                name: _describe_values(values)
                for name, values in sorted(metrics.items(), key=lambda item: item[0])
            }
        return payload

    def _build_overall_deltas(
        self,
        *,
        generation: int,
        current_values: dict[str, list[float]],
        previous_values: dict[str, list[float]],
        maximize_by_metric: dict[str, bool],
        current_best_so_far: dict[str, float],
        previous_best_so_far: dict[str, float],
    ) -> dict[str, dict[str, object]]:
        metric_names = sorted(set(current_values) | set(previous_values))
        return {
            metric_name: _build_metric_delta_payload(
                generation=generation,
                current_values=current_values.get(metric_name, []),
                previous_values=previous_values.get(metric_name, []),
                maximize=maximize_by_metric.get(metric_name, True),
                current_best_so_far=_as_finite_float(
                    current_best_so_far.get(metric_name)
                ),
                previous_best_so_far=_as_finite_float(
                    previous_best_so_far.get(metric_name)
                ),
                include_best_so_far=True,
            )
            for metric_name in metric_names
        }

    def _build_source_deltas(
        self,
        *,
        generation: int,
        current_by_source: dict[str, dict[str, list[float]]],
        previous_by_source: dict[str, dict[str, list[float]]],
        maximize_by_metric: dict[str, bool],
    ) -> dict[str, dict[str, dict[str, object]]]:
        payload: dict[str, dict[str, dict[str, object]]] = {}
        for source in self._SUMMARY_SOURCE_BUCKETS:
            current_metrics = current_by_source.get(source, {})
            previous_metrics = previous_by_source.get(source, {})
            metric_names = sorted(set(current_metrics) | set(previous_metrics))
            payload[source] = {
                metric_name: _build_metric_delta_payload(
                    generation=generation,
                    current_values=current_metrics.get(metric_name, []),
                    previous_values=previous_metrics.get(metric_name, []),
                    maximize=maximize_by_metric.get(metric_name, True),
                    current_best_so_far=None,
                    previous_best_so_far=None,
                    include_best_so_far=False,
                )
                for metric_name in metric_names
            }
        return payload

    def _build_source_comparison(self, *, generation: int) -> dict[str, object]:
        objective_comparison = _build_generation_source_metric_comparison(
            base_metrics=self._generation_objective_values_by_source.get(generation, {}).get(
                "base", {}
            ),
            effective_metrics=self._generation_objective_values_by_source.get(
                generation, {}
            ).get("effective", {}),
        )
        observable_comparison = _build_generation_source_metric_comparison(
            base_metrics=self._generation_observable_values_by_source.get(
                generation, {}
            ).get("base", {}),
            effective_metrics=self._generation_observable_values_by_source.get(
                generation, {}
            ).get("effective", {}),
        )
        counts = self._generation_counts_by_source.get(generation, {})
        return {
            "objectives": objective_comparison,
            "observables": observable_comparison,
            "success_rate_effective_minus_base": _rate_delta(
                effective_count=counts.get("effective", {}).get("success", 0),
                effective_total=counts.get("effective", {}).get("evaluated", 0),
                base_count=counts.get("base", {}).get("success", 0),
                base_total=counts.get("base", {}).get("evaluated", 0),
            ),
            "error_rate_effective_minus_base": _rate_delta(
                effective_count=counts.get("effective", {}).get("error", 0),
                effective_total=counts.get("effective", {}).get("evaluated", 0),
                base_count=counts.get("base", {}).get("error", 0),
                base_total=counts.get("base", {}).get("evaluated", 0),
            ),
        }


def _parse_iso_timestamp_to_unix_s(timestamp: str) -> float | None:
    try:
        dt = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _extract_numeric_mapping(mapping: object) -> dict[str, float]:
    if not isinstance(mapping, Mapping):
        return {}
    numeric: dict[str, float] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        number = _as_finite_float(value)
        if number is None:
            continue
        numeric[key] = number
    return numeric


def _pareto_front(
    *,
    candidates: list[_TelemetryCandidate],
    objective_names: tuple[str, ...],
    maximize: tuple[bool, ...],
) -> list[_TelemetryCandidate]:
    filtered = [
        row
        for row in candidates
        if all(name in row.metrics for name in objective_names)
    ]
    front: list[_TelemetryCandidate] = []
    for idx, current in enumerate(filtered):
        dominated = False
        for jdx, other in enumerate(filtered):
            if idx == jdx:
                continue
            if _dominates(
                left=other.metrics,
                right=current.metrics,
                objective_names=objective_names,
                maximize=maximize,
            ):
                dominated = True
                break
        if not dominated:
            front.append(current)
    front.sort(
        key=lambda row: (
            int(row.generation),
            int(row.evaluation_seq or 0),
            str(row.pipeline_hash or ""),
        )
    )
    return front


def _dominates(
    *,
    left: dict[str, float],
    right: dict[str, float],
    objective_names: tuple[str, ...],
    maximize: tuple[bool, ...],
) -> bool:
    better_or_equal = True
    strictly_better = False
    for idx, name in enumerate(objective_names):
        lval = float(left[name])
        rval = float(right[name])
        maximize_objective = True
        if idx < len(maximize):
            maximize_objective = bool(maximize[idx])
        if maximize_objective:
            if lval < rval:
                better_or_equal = False
                break
            if lval > rval:
                strictly_better = True
        else:
            if lval > rval:
                better_or_equal = False
                break
            if lval < rval:
                strictly_better = True
    return better_or_equal and strictly_better


def _hypervolume_2d_max(
    *,
    points: list[tuple[float, float]],
    reference: tuple[float, float],
) -> float:
    ref_x, ref_y = reference
    sorted_points = sorted(points, key=lambda row: row[0], reverse=True)
    total = 0.0
    prev_y = ref_y
    for x, y in sorted_points:
        width = x - ref_x
        if width <= 0:
            continue
        if y <= prev_y:
            continue
        total += width * (y - prev_y)
        prev_y = y
    return max(total, 0.0)


def _describe_values(values: list[float]) -> dict[str, object]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "variance": None,
            "std": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    numeric = [float(x) for x in values if math.isfinite(float(x))]
    if not numeric:
        return {
            "count": 0,
            "mean": None,
            "variance": None,
            "std": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    count = len(numeric)
    mean = sum(numeric) / count
    variance = sum((x - mean) ** 2 for x in numeric) / count
    std = math.sqrt(variance)
    return {
        "count": count,
        "mean": mean,
        "variance": variance,
        "std": std,
        "p25": _quantile(numeric, 0.25, min_samples=2),
        "p50": _quantile(numeric, 0.50, min_samples=2),
        "p75": _quantile(numeric, 0.75, min_samples=2),
        "min": min(numeric),
        "max": max(numeric),
    }


def _quantile(values: list[float], q: float, *, min_samples: int = 1) -> float | None:
    if not values:
        return None
    if q < 0.0 or q > 1.0:
        raise ValueError(f"quantile q must be in [0,1] (got {q!r}).")
    if min_samples <= 0:
        raise ValueError(f"min_samples must be positive (got {min_samples!r}).")
    ordered = sorted(float(x) for x in values if math.isfinite(float(x)))
    if len(ordered) < min_samples:
        return None
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] + ((ordered[hi] - ordered[lo]) * weight)


def _latency_ms(started_at: str, ended_at: str) -> float | None:
    try:
        started = datetime.fromisoformat(started_at)
        ended = datetime.fromisoformat(ended_at)
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    if ended.tzinfo is None:
        ended = ended.replace(tzinfo=UTC)
    return max(0.0, (ended - started).total_seconds() * 1000.0)


def _generation_best(values: list[float], *, maximize: bool) -> float | None:
    if not values:
        return None
    numeric = [float(x) for x in values if math.isfinite(float(x))]
    if not numeric:
        return None
    return max(numeric) if maximize else min(numeric)


def _build_metric_delta_payload(
    *,
    generation: int,
    current_values: list[float],
    previous_values: list[float],
    maximize: bool,
    current_best_so_far: float | None,
    previous_best_so_far: float | None,
    include_best_so_far: bool,
) -> dict[str, object]:
    if generation <= 0:
        payload = {
            "generation_mean_vs_prev": None,
            "generation_std_vs_prev": None,
            "generation_p50_vs_prev": None,
            "generation_best_vs_prev": None,
            "unavailable_reason": "no_previous_generation",
        }
        if include_best_so_far:
            payload["best_so_far_vs_prev"] = None
        return payload

    current_stats = _describe_values(current_values)
    previous_stats = _describe_values(previous_values)
    unavailable_reason = None
    if current_stats["count"] == 0 or previous_stats["count"] == 0:
        unavailable_reason = "metric_missing_in_generation"

    payload: dict[str, object] = {
        "generation_mean_vs_prev": _delta_or_none(
            current_stats["mean"], previous_stats["mean"]
        ),
        "generation_std_vs_prev": _delta_or_none(
            current_stats["std"], previous_stats["std"]
        ),
        "generation_p50_vs_prev": _delta_or_none(
            current_stats["p50"], previous_stats["p50"]
        ),
        "generation_best_vs_prev": _delta_or_none(
            _generation_best(current_values, maximize=maximize),
            _generation_best(previous_values, maximize=maximize),
        ),
        "unavailable_reason": unavailable_reason,
    }
    if include_best_so_far:
        payload["best_so_far_vs_prev"] = _delta_or_none(
            current_best_so_far, previous_best_so_far
        )
    return payload


def _delta_or_none(current: object, previous: object) -> float | None:
    current_value = _as_finite_float(current)
    previous_value = _as_finite_float(previous)
    if current_value is None or previous_value is None:
        return None
    return current_value - previous_value


def _build_generation_source_metric_comparison(
    *,
    base_metrics: dict[str, list[float]],
    effective_metrics: dict[str, list[float]],
) -> dict[str, dict[str, object]]:
    payload: dict[str, dict[str, object]] = {}
    for metric_name in sorted(set(base_metrics) | set(effective_metrics)):
        base_stats = _describe_values(base_metrics.get(metric_name, []))
        effective_stats = _describe_values(effective_metrics.get(metric_name, []))
        if base_stats["count"] == 0 or effective_stats["count"] == 0:
            payload[metric_name] = {
                "effective_minus_base_mean": None,
                "effective_minus_base_std": None,
                "effective_minus_base_p50": None,
                "unavailable_reason": "missing_source_samples",
            }
            continue
        payload[metric_name] = {
            "effective_minus_base_mean": _delta_or_none(
                effective_stats["mean"], base_stats["mean"]
            ),
            "effective_minus_base_std": _delta_or_none(
                effective_stats["std"], base_stats["std"]
            ),
            "effective_minus_base_p50": _delta_or_none(
                effective_stats["p50"], base_stats["p50"]
            ),
            "unavailable_reason": None,
        }
    return payload


def _rate_delta(
    *,
    effective_count: int,
    effective_total: int,
    base_count: int,
    base_total: int,
) -> float | None:
    if effective_total <= 0 or base_total <= 0:
        return None
    return (float(effective_count) / float(effective_total)) - (
        float(base_count) / float(base_total)
    )


def _as_finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def utc_now_iso_fallback() -> str:
    return datetime.now(tz=UTC).isoformat()
