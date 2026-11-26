"""Interactive runtime engine (bus + reducer + renderer loop)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter

from hypergoal.observability.events import JsonValue, RunEvent, utc_now_iso
from hypergoal.observability.renderers.base import (
    NullRenderer,
    RunViewState,
    SearchRenderer,
)
from hypergoal.observability.renderers.plain import PlainRenderer
from hypergoal.observability.search_runtime.artifacts import SearchRuntimeArtifacts
from hypergoal.observability.search_runtime.bus import RuntimeBus
from hypergoal.observability.search_runtime.executor import execute_command
from hypergoal.observability.search_runtime.model_graph import (
    build_model_graph_artifact,
    render_dot_to_svg,
    render_model_graph_dot,
)
from hypergoal.observability.search_runtime.messages import (
    CommandExecutionMessage,
    CommandMessage,
    RunEventMessage,
    SequencedMessage,
    SystemMessage,
)
from hypergoal.observability.search_runtime.parser import parse_command
from hypergoal.observability.search_runtime.reducer import reduce_runtime_state
from hypergoal.optimization.search.model_probabilities_artifact import (
    MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE,
    validate_model_probabilities_raw_payload,
)
from hypergoal.observability.telemetry.aggregator import SearchTelemetryAggregator
from hypergoal.observability.telemetry.dispatcher import (
    TelemetryDispatcher,
    TelemetrySinkError,
)

_engine_logger = logging.getLogger("hypergoal.runtime.searchui")


@dataclass(slots=True)
class SearchRuntimeEngine:
    """Owns runtime state transitions and renderer update loop."""

    run_id: str
    mode: str
    max_generations: int
    renderer: SearchRenderer
    fallback_renderer: SearchRenderer | None
    artifacts: SearchRuntimeArtifacts
    telemetry: SearchTelemetryAggregator | None
    telemetry_dispatcher: TelemetryDispatcher | None
    state: RunViewState
    interactive: bool
    _bus: RuntimeBus
    _state_lock: Lock
    _stop_event: Event
    _thread: Thread
    _start_time: float
    _applied_seq: int
    _queue_depth_high_water: int
    _renderer_degraded: bool = False

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        mode: str,
        max_generations: int,
        renderer: SearchRenderer,
        fallback_renderer: SearchRenderer | None,
        artifacts: SearchRuntimeArtifacts,
        telemetry: SearchTelemetryAggregator | None = None,
        telemetry_dispatcher: TelemetryDispatcher | None = None,
    ) -> "SearchRuntimeEngine":
        state = RunViewState(
            run_id=run_id,
            mode=mode,
            max_generations=max_generations,
        )
        bus = RuntimeBus()
        if mode == "interactive":
            attached = _bind_interactive_command_publisher(renderer=renderer, bus=bus)
            if not attached:
                _engine_logger.warning(
                    "interactive_command_bridge_unavailable",
                    extra={
                        "run_id": run_id,
                        "renderer": type(renderer).__name__,
                    },
                )

        engine = cls(
            run_id=run_id,
            mode=mode,
            max_generations=max_generations,
            renderer=renderer,
            fallback_renderer=fallback_renderer,
            artifacts=artifacts,
            telemetry=telemetry,
            telemetry_dispatcher=telemetry_dispatcher,
            state=state,
            interactive=(mode == "interactive"),
            _bus=bus,
            _state_lock=Lock(),
            _stop_event=Event(),
            _thread=Thread(target=lambda: None),
            _start_time=perf_counter(),
            _applied_seq=0,
            _queue_depth_high_water=0,
        )
        return engine

    def start(self) -> None:
        self._thread = Thread(
            target=self._consumer_loop,
            name="hypergoal-search-runtime",
            daemon=True,
        )
        self._thread.start()
        _engine_logger.info(
            "search_start",
            extra={
                "run_id": self.run_id,
                "mode": self.mode,
                "interactive": self.interactive,
            },
        )

    def supports_interactive_ui_loop(self) -> bool:
        """Return whether renderer exposes a main-thread interactive loop."""

        if not self.interactive:
            return False
        return callable(getattr(self.renderer, "run_interactive_loop", None))

    def run_interactive_ui_loop(self) -> None:
        """Run interactive UI loop in current thread when supported."""

        runner = getattr(self.renderer, "run_interactive_loop", None)
        if callable(runner):
            runner()

    def snapshot_state(self) -> RunViewState:
        with self._state_lock:
            return self.state

    def publish_event(self, event: RunEvent) -> None:
        payload = event.to_dict()
        self.artifacts.write_event(payload)
        if event.event_type == "error":
            self.artifacts.write_error(payload)
        self._bus.publish(RunEventMessage(event=event))

    def publish_system(self, message: SystemMessage) -> None:
        self._bus.publish(message)

    def set_population_size(self, population_size: int | None) -> None:
        payload: dict[str, object] = {}
        if population_size is not None:
            payload["population_size"] = int(population_size)
        self.publish_system(SystemMessage(kind="set_population_size", payload=payload))

    def publish_pipeline_sampled(
        self,
        *,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        payload: dict[str, object] = {
            "pipeline_repr": pipeline_repr,
            "source": source,
        }
        if pipeline_hash is not None:
            payload["pipeline_hash"] = pipeline_hash
        if pipeline_json is not None:
            payload["pipeline_json"] = pipeline_json
        if sample_seq is not None:
            payload["sample_seq"] = int(sample_seq)
        self.publish_system(SystemMessage(kind="pipeline_sampled", payload=payload))

    def publish_search_space_graph(
        self,
        *,
        nodes: list[dict[str, JsonValue]],
        edges: list[dict[str, JsonValue]],
    ) -> None:
        payload: dict[str, object] = {
            "nodes": [dict(row) for row in nodes],
            "edges": [dict(row) for row in edges],
        }
        self.publish_system(SystemMessage(kind="search_space_graph", payload=payload))

    def publish_model_update_batch(
        self,
        *,
        summary: dict[str, object],
        updates: list[dict[str, object]] | None = None,
    ) -> None:
        payload = dict(summary)
        if updates:
            payload["updates"] = [dict(row) for row in updates]
        self.publish_system(SystemMessage(kind="model_update_batch", payload=payload))

    def should_stop(self) -> bool:
        with self._state_lock:
            return bool(self.state.stop_requested)

    def request_stop(self) -> None:
        self.publish_system(SystemMessage(kind="stop_request"))

    def shutdown(self) -> RunViewState:
        self._stop_event.set()
        self.publish_system(SystemMessage(kind="shutdown"))
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            self._record_renderer_error(
                message="Runtime consumer did not stop within timeout",
                generation=self.snapshot_state().current_generation,
                source_event="shutdown",
            )

        state = self.snapshot_state()
        try:
            self.renderer.close(state)
        except BaseException as exc:
            _engine_logger.error(
                "search_renderer_close_error",
                exc_info=(type(exc), exc, exc.__traceback__),
                extra={"run_id": self.run_id},
            )
        if self.fallback_renderer is not None:
            try:
                self.fallback_renderer.close(state)
            except BaseException:
                pass
        if self.interactive:
            self.artifacts.write_runtime_metric(
                timestamp=utc_now_iso(),
                metric_type="runtime_queue_depth_high_water",
                value=float(self._queue_depth_high_water),
                unit="count",
                metadata={"run_id": self.run_id},
            )
        if self.telemetry is not None:
            summary = self.telemetry.finalize_with_state(
                state=state,
                timestamp=utc_now_iso(),
            )
            dispatcher = self.telemetry_dispatcher
            if summary is not None:
                if dispatcher is not None:
                    errors = dispatcher.emit_run_summary(summary)
                    self._record_telemetry_sink_errors(
                        errors=errors,
                        generation=state.current_generation,
                        source_event="shutdown",
                        state=state,
                    )
                else:
                    self.artifacts.write_telemetry_run_summary(summary)
        if self.telemetry_dispatcher is not None:
            close_errors = self.telemetry_dispatcher.close()
            self._record_telemetry_sink_errors(
                errors=close_errors,
                generation=state.current_generation,
                source_event="shutdown",
                state=state,
            )
        return state

    def _consumer_loop(self) -> None:
        while True:
            self._queue_depth_high_water = max(
                self._queue_depth_high_water,
                self._bus.pending_count(),
            )
            message = self._bus.consume(timeout_s=0.1)
            if message is not None:
                self._consume(message)
                continue
            if self._stop_event.is_set() and not self._bus.has_pending():
                return

    def _consume(self, message: SequencedMessage) -> None:
        if isinstance(message.message, CommandMessage):
            accepted = _build_command_accepted(message.message)
            self.artifacts.write_command(accepted)
            self._record_command_latency_metric(
                metric_type="command_ack_latency",
                command_message=message.message,
                phase="accepted",
            )
            try:
                action = parse_command(message.message.raw_command)
                executed = execute_command(
                    raw_command=message.message.raw_command,
                    command_id=message.message.command_id,
                    timestamp=message.message.timestamp,
                    action=action,
                )
                executed = self._enrich_command_execution(executed)
            except BaseException as exc:
                executed = _build_command_result_error(
                    message=message.message,
                    exc=exc,
                )
            self.artifacts.write_command(executed)
            self._apply(
                SequencedMessage(
                    runtime_seq=message.runtime_seq,
                    message=executed,
                )
            )
            self._record_command_latency_metric(
                metric_type="command_result_latency",
                command_message=message.message,
                phase=executed.phase,
            )
            return

        self._apply(message)
        if isinstance(message.message, SystemMessage):
            if message.message.kind == "model_update_batch":
                snapshot = self.snapshot_state()
                if snapshot.model_snapshots:
                    self.artifacts.write_model_snapshot(snapshot.model_snapshots[-1])

    def _enrich_command_execution(
        self, message: CommandExecutionMessage
    ) -> CommandExecutionMessage:
        if message.status != "ok":
            return message

        if message.action == "explorer_base":
            return self._enrich_current_plane_listing(message, plane="base")

        if message.action == "explorer_effective":
            return self._enrich_current_plane_listing(message, plane="effective")

        if message.action == "explorer_target":
            return self._enrich_current_plane_target(message)

        if message.action != "explorer_graph":
            return message

        snapshot = self.snapshot_state()
        generation = _resolve_graph_generation(
            state=snapshot,
            requested=message.metadata.get("generation"),
        )
        if generation is None:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message="explorer graph generation unavailable",
                metadata={"error_type": "generation_unavailable"},
            )

        metric = message.metadata.get("metric")
        metric_value = (
            str(metric).strip().lower() if isinstance(metric, str) else "empirical"
        )
        graph_mode = message.metadata.get("graph_mode")
        graph_mode_value = (
            str(graph_mode).strip().lower()
            if isinstance(graph_mode, str)
            else "overlay"
        )
        top_k = (
            int(message.metadata["top_k"])
            if isinstance(message.metadata.get("top_k"), int)
            else None
        )
        min_p = (
            float(message.metadata["min_p"])
            if isinstance(message.metadata.get("min_p"), (int, float))
            else None
        )
        svg_enabled = (
            bool(message.metadata.get("svg_enabled"))
            if "svg_enabled" in message.metadata
            else True
        )
        try:
            artifact = build_model_graph_artifact(
                run_id=self.run_id,
                generation=int(generation),
                graph_mode=graph_mode_value,
                metric=metric_value,
                model_update_history=list(snapshot.model_update_history),
                sampled_pipeline_json_by_hash=snapshot.sampled_pipeline_json_by_hash,
                search_space_nodes=list(snapshot.graph_space_nodes),
                search_space_edges=list(snapshot.graph_space_edges),
                top_k=top_k,
                min_p=min_p,
            )
            dot_source = render_model_graph_dot(artifact)
            paths = self.artifacts.write_model_graph(
                generation=int(generation),
                graph_mode=artifact.graph_mode,
                payload=artifact.to_dict(),
                dot_source=dot_source,
            )

            svg_error: str | None = None
            if svg_enabled:
                svg_error = render_dot_to_svg(
                    dot_path=paths["dot"],
                    svg_path=paths["svg"],
                )

            graph_paths: dict[str, JsonValue] = {
                "json": str(paths["json"]),
                "dot": str(paths["dot"]),
            }
            if svg_enabled and svg_error is None:
                graph_paths["svg"] = str(paths["svg"])

            graph_rows: list[dict[str, JsonValue]] = [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "probability": float(edge.probability),
                    "count": int(edge.count),
                    "weight_visual": float(edge.weight_visual),
                }
                for edge in sorted(
                    artifact.edges,
                    key=lambda item: (
                        -float(item.probability),
                        -int(item.count),
                        item.source,
                        item.target,
                    ),
                )[:40]
            ]

            summary = dict(artifact.summary)
            if svg_enabled:
                summary["svg_enabled"] = bool(svg_enabled)
                summary["svg_error"] = svg_error

            metadata: dict[str, JsonValue] = {
                key: value for key, value in message.metadata.items()
            }
            metadata.update(
                {
                    "generation": int(generation),
                    "graph_mode": artifact.graph_mode,
                    "metric": artifact.metric,
                    "graph_nodes": int(len(artifact.nodes)),
                    "graph_edges": int(len(artifact.edges)),
                    "graph_rows": graph_rows,
                    "graph_paths": graph_paths,
                    "graph_summary": summary,
                }
            )
            feedback = (
                f"explorer graph generation={generation} "
                f"mode={artifact.graph_mode} nodes={len(artifact.nodes)} "
                f"edges={len(artifact.edges)}"
            )
            if svg_enabled:
                feedback += " svg=ok" if svg_error is None else " svg=unavailable"
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="ok",
                action=message.action,
                message=feedback,
                metadata=metadata,
            )
        except BaseException as exc:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=f"explorer graph failed: {type(exc).__name__}: {exc}",
                metadata={"error_type": type(exc).__name__},
            )

    def _enrich_current_plane_listing(
        self, message: CommandExecutionMessage, *, plane: str
    ) -> CommandExecutionMessage:
        snapshot = self.snapshot_state()
        generation = (
            int(snapshot.current_generation)
            if isinstance(snapshot.current_generation, int)
            else None
        )
        if generation is None:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=f"explorer {plane} generation unavailable",
                metadata={"error_type": "generation_unavailable", "plane": plane},
            )

        path = _model_probabilities_path(
            artifacts_root=self.artifacts.artifacts_root,
            generation=int(generation),
            plane=plane,
        )
        try:
            payload = _load_model_probabilities_plane_payload(path=path, plane=plane)
            rows = _build_plane_target_rows(
                payload=payload,
                generation=int(generation),
                plane=plane,
            )
        except FileNotFoundError:
            return _plane_missing_artifact_result(
                message=message, plane=plane, path=path
            )
        except BaseException as exc:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=f"explorer {plane} failed: {type(exc).__name__}: {exc}",
                metadata={"error_type": type(exc).__name__, "plane": plane},
            )

        metadata: dict[str, JsonValue] = {
            key: value for key, value in message.metadata.items()
        }
        metadata.update(
            {
                "plane": plane,
                "generation": int(generation),
                "target_rows": rows,
            }
        )
        return CommandExecutionMessage(
            raw_command=message.raw_command,
            command_id=message.command_id,
            phase=message.phase,
            timestamp=message.timestamp,
            status="ok",
            action=message.action,
            message=f"explorer {plane} generation={generation} rows={len(rows)}",
            metadata=metadata,
        )

    def _enrich_current_plane_target(
        self, message: CommandExecutionMessage
    ) -> CommandExecutionMessage:
        target = message.metadata.get("target")
        if not isinstance(target, str) or not target.strip():
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message="explorer target target=<target> requires non-empty key",
                metadata={"error_type": "invalid_target"},
            )

        snapshot = self.snapshot_state()
        plane = (
            snapshot.model_explorer_plane
            if isinstance(snapshot.model_explorer_plane, str)
            else None
        )
        if plane not in {"base", "effective"}:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=(
                    "explorer target requires active plane; "
                    "run explorer base or explorer effective first"
                ),
                metadata={"error_type": "plane_unset"},
            )

        generation = (
            int(snapshot.current_generation)
            if isinstance(snapshot.current_generation, int)
            else None
        )
        if generation is None:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message="explorer target generation unavailable",
                metadata={"error_type": "generation_unavailable", "plane": plane},
            )

        path = _model_probabilities_path(
            artifacts_root=self.artifacts.artifacts_root,
            generation=int(generation),
            plane=plane,
        )
        try:
            payload = _load_model_probabilities_plane_payload(path=path, plane=plane)
            detail_rows = _build_plane_target_detail_rows(
                payload=payload,
                generation=int(generation),
                plane=plane,
                target=target.strip(),
            )
        except FileNotFoundError:
            return _plane_missing_artifact_result(
                message=message, plane=plane, path=path
            )
        except KeyError:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=(
                    f"explorer target target={target.strip()} "
                    f"unavailable in plane={plane} generation={generation}"
                ),
                metadata={
                    "error_type": "target_unavailable",
                    "target": target.strip(),
                    "plane": plane,
                    "generation": int(generation),
                },
            )
        except ValueError as exc:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=f"explorer target failed: {exc}",
                metadata={
                    "error_type": "target_detail_invalid",
                    "target": target.strip(),
                    "plane": plane,
                    "generation": int(generation),
                },
            )
        except BaseException as exc:
            return CommandExecutionMessage(
                raw_command=message.raw_command,
                command_id=message.command_id,
                phase=message.phase,
                timestamp=message.timestamp,
                status="error",
                action=message.action,
                message=f"explorer target failed: {type(exc).__name__}: {exc}",
                metadata={
                    "error_type": type(exc).__name__,
                    "target": target.strip(),
                    "plane": plane,
                    "generation": int(generation),
                },
            )

        metadata: dict[str, JsonValue] = {
            key: value for key, value in message.metadata.items()
        }
        metadata.update(
            {
                "target": target.strip(),
                "plane": plane,
                "generation": int(generation),
                "detail_rows": detail_rows,
            }
        )
        return CommandExecutionMessage(
            raw_command=message.raw_command,
            command_id=message.command_id,
            phase=message.phase,
            timestamp=message.timestamp,
            status="ok",
            action=message.action,
            message=(
                f"explorer target target={target.strip()} "
                f"plane={plane} generation={generation} options={max(0, len(detail_rows) - 1)}"
            ),
            metadata=metadata,
        )

    def _apply(self, message: SequencedMessage) -> None:
        sequenced = SequencedMessage(
            runtime_seq=self._next_runtime_seq(message.runtime_seq),
            message=message.message,
        )
        with self._state_lock:
            next_state = reduce_runtime_state(
                self.state,
                sequenced,
                elapsed_s=(perf_counter() - self._start_time),
                max_generations=self.max_generations,
            )
            self.state = next_state
            snapshot = self.state

        if isinstance(sequenced.message, RunEventMessage):
            self._ingest_telemetry(
                runtime_seq=sequenced.runtime_seq,
                event=sequenced.message.event,
                state=snapshot,
            )
            self._render_event(sequenced.message.event, snapshot)
            return
        self._render_state(snapshot)

    def _render_event(self, event: RunEvent, state: RunViewState) -> None:
        render_start = perf_counter()
        try:
            self.renderer.on_event(event, state)
        except BaseException as exc:
            self._handle_renderer_failure(
                exc=exc,
                generation=event.generation,
                source_event=event.event_type,
            )
        else:
            self._record_render_latency_metric(
                metric_type="event_render_latency",
                elapsed_ms=(perf_counter() - render_start) * 1000.0,
                source=event.event_type,
            )

        if self._renderer_degraded and self.fallback_renderer is not None:
            try:
                self.fallback_renderer.on_event(event, state)
            except BaseException:
                return

    def _render_state(self, state: RunViewState) -> None:
        render_start = perf_counter()
        try:
            self.renderer.on_state(state)
        except BaseException as exc:
            self._handle_renderer_failure(
                exc=exc,
                generation=state.current_generation,
                source_event="state_update",
            )
        else:
            self._record_render_latency_metric(
                metric_type="state_render_latency",
                elapsed_ms=(perf_counter() - render_start) * 1000.0,
                source="state_update",
            )

        if self._renderer_degraded and self.fallback_renderer is not None:
            try:
                self.fallback_renderer.on_state(state)
            except BaseException:
                return

    def _handle_renderer_failure(
        self,
        *,
        exc: BaseException,
        generation: int | None,
        source_event: str,
    ) -> None:
        if self._renderer_degraded:
            return

        renderer_name = type(self.renderer).__name__
        self._renderer_degraded = True
        if self.mode == "interactive":
            self.renderer = PlainRenderer()
            self.fallback_renderer = None
            with self._state_lock:
                self.state.mode = "plain"
                self.mode = "plain"
        else:
            self.renderer = NullRenderer()

        message = (
            f"{renderer_name} failed while rendering {source_event}: "
            f"{type(exc).__name__}: {exc}"
        )
        self._record_renderer_error(
            message=message,
            generation=generation,
            source_event=source_event,
            exc=exc,
            renderer_name=renderer_name,
        )

    def _record_renderer_error(
        self,
        *,
        message: str,
        generation: int | None,
        source_event: str,
        exc: BaseException | None = None,
        renderer_name: str | None = None,
    ) -> None:
        payload = RunEvent(
            event_type="error",
            run_id=self.run_id,
            timestamp=utc_now_iso(),
            generation=generation,
            error_category="RENDERER_ERROR",
            error_message=message,
        ).to_dict()
        self.artifacts.write_event(payload)
        self.artifacts.write_error(payload)
        _engine_logger.error(
            "search_renderer_error",
            exc_info=(type(exc), exc, exc.__traceback__) if exc is not None else None,
            extra={
                "run_id": self.run_id,
                "generation": generation,
                "renderer": renderer_name or type(self.renderer).__name__,
                "source_event": source_event,
            },
        )

    def _next_runtime_seq(self, suggested_seq: int) -> int:
        self._applied_seq = max(int(suggested_seq), self._applied_seq + 1)
        return self._applied_seq

    def _record_command_latency_metric(
        self,
        *,
        metric_type: str,
        command_message: CommandMessage,
        phase: str,
    ) -> None:
        latency_ms = _latency_since_iso(command_message.timestamp)
        if latency_ms is None:
            return
        self.artifacts.write_runtime_metric(
            timestamp=utc_now_iso(),
            metric_type=metric_type,
            value=latency_ms,
            unit="ms",
            metadata={
                "run_id": self.run_id,
                "command_id": command_message.command_id,
                "phase": phase,
            },
        )

    def _record_render_latency_metric(
        self,
        *,
        metric_type: str,
        elapsed_ms: float,
        source: str,
    ) -> None:
        self.artifacts.write_runtime_metric(
            timestamp=utc_now_iso(),
            metric_type=metric_type,
            value=max(0.0, float(elapsed_ms)),
            unit="ms",
            metadata={
                "run_id": self.run_id,
                "source": source,
            },
        )

    def _ingest_telemetry(
        self,
        *,
        runtime_seq: int,
        event: RunEvent,
        state: RunViewState,
    ) -> None:
        telemetry = self.telemetry
        dispatcher = self.telemetry_dispatcher
        if telemetry is None:
            return
        emission = telemetry.ingest(
            runtime_seq=runtime_seq,
            event=event,
            state=state,
        )
        if dispatcher is None:
            for row in emission.event_rows:
                self.artifacts.write_telemetry_event(row)
            if emission.generation_summary_row is not None:
                self.artifacts.write_telemetry_generation_summary(
                    emission.generation_summary_row
                )
            if emission.front_snapshot_row is not None:
                self.artifacts.write_telemetry_front_snapshot(
                    emission.front_snapshot_row
                )
            if emission.run_summary_row is not None:
                self.artifacts.write_telemetry_run_summary(emission.run_summary_row)
            return

        errors: list[TelemetrySinkError] = []
        for row in emission.event_rows:
            errors.extend(dispatcher.emit_event(row))
        if emission.generation_summary_row is not None:
            errors.extend(
                dispatcher.emit_generation_summary(emission.generation_summary_row)
            )
        if emission.front_snapshot_row is not None:
            errors.extend(dispatcher.emit_front_snapshot(emission.front_snapshot_row))
        if emission.run_summary_row is not None:
            errors.extend(dispatcher.emit_run_summary(emission.run_summary_row))
        self._record_telemetry_sink_errors(
            errors=errors,
            generation=event.generation,
            source_event=event.event_type,
            state=state,
        )

    def _record_telemetry_sink_errors(
        self,
        *,
        errors: list[TelemetrySinkError],
        generation: int | None,
        source_event: str,
        state: RunViewState,
    ) -> None:
        if not errors:
            return
        for sink_error in errors:
            event = RunEvent(
                event_type="error",
                run_id=self.run_id,
                timestamp=utc_now_iso(),
                generation=generation,
                error_category="TELEMETRY_SINK_ERROR",
                error_message=(
                    f"telemetry sink failure sink={sink_error.sink_id} "
                    f"op={sink_error.operation}: "
                    f"{sink_error.error_type}: {sink_error.message}"
                ),
                payload={
                    "sink_id": sink_error.sink_id,
                    "operation": sink_error.operation,
                    "error_type": sink_error.error_type,
                    "source_event": source_event,
                },
            )
            payload = event.to_dict()
            self.artifacts.write_event(payload)
            self.artifacts.write_error(payload)
            _engine_logger.error(
                "telemetry_sink_error",
                extra={
                    "run_id": self.run_id,
                    "generation": generation,
                    "sink_id": sink_error.sink_id,
                    "operation": sink_error.operation,
                    "error_type": sink_error.error_type,
                    "source_event": source_event,
                },
            )
            self._render_event(event, state)


def _model_probabilities_path(
    *, artifacts_root: Path, generation: int, plane: str
) -> Path:
    suffix = "raw" if plane == "base" else "effective"
    return (
        artifacts_root
        / "model_probabilities_raw"
        / f"model_probabilities.{suffix}.g{int(generation)}.json"
    )


def _load_model_probabilities_plane_payload(
    *, path: Path, plane: str
) -> dict[str, JsonValue]:
    if not path.exists():
        raise FileNotFoundError(str(path))
    payload_raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload_raw, dict):
        raise ValueError("model probabilities payload must be a JSON object")
    payload: dict[str, JsonValue] = payload_raw
    if (
        plane == "effective"
        and payload.get("artifact_type") == "model_probabilities.effective"
    ):
        normalized_payload = dict(payload)
        normalized_payload["artifact_type"] = MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE
        validate_model_probabilities_raw_payload(normalized_payload)
        return payload
    validate_model_probabilities_raw_payload(payload)
    return payload


def _build_plane_target_rows(
    *, payload: dict[str, JsonValue], generation: int, plane: str
) -> list[dict[str, JsonValue]]:
    rows: list[dict[str, JsonValue]] = []
    categorical = payload.get("categorical")
    if isinstance(categorical, dict):
        for target, row in sorted(categorical.items()):
            if not isinstance(target, str):
                continue
            if not isinstance(row, dict):
                raise ValueError(f"categorical[{target}] must be an object")
            weights = _parse_numeric_vector(row.get("weights"))
            if not weights:
                raise ValueError(
                    f"categorical[{target}].weights must be a non-empty numeric vector"
                )
            rows.append(
                {
                    "target": target,
                    "family": "categorical",
                    "summary": f"n_options={len(weights)}",
                    "n_options": int(len(weights)),
                    "weights": [float(value) for value in weights],
                    "generation": int(generation),
                    "plane": plane,
                }
            )
    boolean = payload.get("boolean")
    if isinstance(boolean, dict):
        for target, row in sorted(boolean.items()):
            if not isinstance(target, str):
                continue
            if not isinstance(row, dict):
                raise ValueError(f"boolean[{target}] must be an object")
            p_true = row.get("p_true")
            if isinstance(p_true, bool) or not isinstance(p_true, (int, float)):
                raise ValueError(f"boolean[{target}].p_true must be numeric")
            rows.append(
                {
                    "target": target,
                    "family": "boolean",
                    "summary": f"p_true={float(p_true):.6f}",
                    "generation": int(generation),
                    "plane": plane,
                }
            )
    numeric = payload.get("numeric")
    if isinstance(numeric, dict):
        for target, row in sorted(numeric.items()):
            if not isinstance(target, str):
                continue
            if not isinstance(row, dict):
                raise ValueError(f"numeric[{target}] must be an object")
            mean = row.get("mean")
            dev = row.get("dev")
            if (
                isinstance(mean, bool)
                or not isinstance(mean, (int, float))
                or isinstance(dev, bool)
                or not isinstance(dev, (int, float))
            ):
                raise ValueError(f"numeric[{target}] mean/dev must be numeric")
            rows.append(
                {
                    "target": target,
                    "family": "numeric",
                    "summary": f"mean={float(mean):.6f} dev={float(dev):.6f}",
                    "generation": int(generation),
                    "plane": plane,
                }
            )
    numeric_clamp = payload.get("numeric_clamp")
    if isinstance(numeric_clamp, dict):
        for target, row in sorted(numeric_clamp.items()):
            if not isinstance(target, str):
                continue
            if not isinstance(row, dict):
                raise ValueError(f"numeric_clamp[{target}] must be an object")
            minimum = row.get("min")
            maximum = row.get("max")
            if (
                isinstance(minimum, bool)
                or not isinstance(minimum, (int, float))
                or isinstance(maximum, bool)
                or not isinstance(maximum, (int, float))
            ):
                raise ValueError(f"numeric_clamp[{target}] min/max must be numeric")
            rows.append(
                {
                    "target": target,
                    "family": "numeric_clamp",
                    "summary": f"min={float(minimum):.6f} max={float(maximum):.6f}",
                    "generation": int(generation),
                    "plane": plane,
                }
            )
    rows.sort(
        key=lambda row: (
            str(row.get("family", "")),
            str(row.get("target", "")),
        )
    )
    return rows


def _build_plane_target_detail_rows(
    *,
    payload: dict[str, JsonValue],
    generation: int,
    plane: str,
    target: str,
) -> list[dict[str, JsonValue]]:
    categorical = payload.get("categorical")
    if not isinstance(categorical, dict):
        raise KeyError(target)
    target_payload = categorical.get(target)
    if target_payload is None:
        raise KeyError(target)
    if not isinstance(target_payload, dict):
        raise ValueError(f"categorical[{target}] must be an object")
    weights = _parse_numeric_vector(target_payload.get("weights"))
    if not weights:
        raise ValueError(
            f"categorical[{target}].weights must be a non-empty numeric vector"
        )
    probabilities = _weights_to_probabilities(weights)
    rows: list[dict[str, JsonValue]] = [
        {
            "kind": "meta",
            "target": target,
            "family": "categorical",
            "n_options": int(len(weights)),
            "generation": int(generation),
            "plane": plane,
        }
    ]
    for option_idx, weight in enumerate(weights):
        rows.append(
            {
                "kind": "option",
                "target": target,
                "family": "categorical",
                "generation": int(generation),
                "plane": plane,
                "option_idx": int(option_idx),
                "label": f"idx:{option_idx}",
                "label_source": "unknown",
                "weight": float(weight),
                "probability": float(probabilities[option_idx]),
            }
        )
    return rows


def _parse_numeric_vector(value: object) -> list[float] | None:
    if not isinstance(value, list):
        return None
    parsed: list[float] = []
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        parsed.append(float(raw))
    return parsed


def _weights_to_probabilities(weights: list[float]) -> list[float]:
    total = float(sum(weights))
    if total <= 0.0:
        if not weights:
            return []
        uniform = 1.0 / float(len(weights))
        return [uniform for _ in weights]
    return [float(weight) / total for weight in weights]


def _plane_missing_artifact_result(
    *, message: CommandExecutionMessage, plane: str, path: Path
) -> CommandExecutionMessage:
    feedback = f"explorer {plane} missing artifact: {path}"
    if plane == "effective":
        feedback += (
            "; enable hyperpriors.enabled=true and "
            "hyperpriors.audit.capture_model_probabilities_raw=true"
        )
    return CommandExecutionMessage(
        raw_command=message.raw_command,
        command_id=message.command_id,
        phase=message.phase,
        timestamp=message.timestamp,
        status="error",
        action=message.action,
        message=feedback,
        metadata={
            "error_type": "artifact_missing",
            "plane": plane,
            "path": str(path),
        },
    )


def _bind_interactive_command_publisher(
    *, renderer: SearchRenderer, bus: RuntimeBus
) -> bool:
    attach = getattr(renderer, "attach_command_publisher", None)
    if not callable(attach):
        return False

    def _publish(raw_command: str) -> None:
        command = raw_command.strip()
        if not command:
            return
        bus.publish(CommandMessage(raw_command=command))

    try:
        typed_attach = attach
        typed_attach(_publish)
    except BaseException:
        return False
    return True


def _build_command_accepted(message: CommandMessage) -> CommandExecutionMessage:
    return CommandExecutionMessage(
        raw_command=message.raw_command,
        command_id=message.command_id,
        phase="accepted",
        timestamp=message.timestamp,
        status="ok",
        action="accepted",
        message=f"accepted: {message.raw_command}",
        metadata={},
    )


def _build_command_result_error(
    *,
    message: CommandMessage,
    exc: BaseException,
) -> CommandExecutionMessage:
    return CommandExecutionMessage(
        raw_command=message.raw_command,
        command_id=message.command_id,
        phase="result",
        timestamp=message.timestamp,
        status="error",
        action="invalid",
        message=f"command execution failed: {type(exc).__name__}: {exc}",
        metadata={"error_type": type(exc).__name__},
    )


def _resolve_graph_generation(*, state: RunViewState, requested: object) -> int | None:
    if isinstance(requested, int):
        return int(requested)

    if isinstance(requested, str) and requested == "current":
        if state.model_generation is not None:
            return int(state.model_generation)
        if state.current_generation is not None:
            return int(state.current_generation)
        if state.model_snapshots:
            return int(state.model_snapshots[-1].generation)
        return None

    return None


def _latency_since_iso(timestamp: str) -> float | None:
    try:
        started = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    now = datetime.now(tz=timezone.utc)
    return max(0.0, (now - started).total_seconds() * 1000.0)
