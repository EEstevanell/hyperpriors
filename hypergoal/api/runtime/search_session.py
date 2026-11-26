"""Search-session orchestration for operator logging modes."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Sequence, cast

import hypergoal.api.runtime.logging as runtime_logging
from hypergoal.api.runtime.model_update_catalogs import (
    encode_option_catalog,
    extract_option_catalogs_from_surface_payload,
    to_int,
)
import hypergoal.api.runtime.search_runtime_config as runtime_config
from hypergoal.api.runtime.session_observer import _SessionObserver
import hypergoal.api.runtime.stop_conditions as runtime_stop_conditions
from hypergoal.observability.events import JsonValue, RunEvent, utc_now_iso
from hypergoal.observability.observers import SearchObserver
from hypergoal.observability.renderers import (
    InteractiveTextualRenderer,
    JsonlRenderer,
    NullRenderer,
    PlainRenderer,
    RunViewState,
    SearchRenderer,
)
from hypergoal.observability.search_runtime.artifacts import SearchRuntimeArtifacts
from hypergoal.observability.search_runtime.engine import SearchRuntimeEngine
from hypergoal.observability.telemetry import (
    SearchTelemetryAggregator,
    build_telemetry_dispatcher,
)
from hypergoal.observability.telemetry.config import TelemetryConfig
from hypergoal.optimization.search.model_updates import (
    ModelDriftSummary,
    ModelUpdateRecord,
    ModelUpdateCaptureLevel,
    ModelUpdateSummaryLevel,
    normalize_model_update_capture_level,
    normalize_model_update_summary_level,
)


@dataclass(slots=True)
class SearchSession:
    """Run-scoped controller for search operator output and artifacts."""

    run_id: str
    run_root: Path
    artifacts_root: Path
    requested_mode: runtime_config.SearchLogMode
    effective_mode: runtime_config.SearchLogMode
    requested_tty_policy: runtime_config.SearchTTYPolicy
    effective_tty_policy: runtime_config.SearchTTYPolicy
    level: int
    max_generations: int
    max_evaluations: int | None
    search_timeout_s: float | None
    telemetry_mode: str
    telemetry_sinks: tuple[str, ...]
    telemetry_snapshot_period_s: float
    telemetry_hypervolume_reference: tuple[float, ...] | None
    telemetry_emit_periodic_snapshots: bool
    model_update_capture_level: ModelUpdateCaptureLevel
    model_update_summary_level: ModelUpdateSummaryLevel
    model_update_top_contexts: int
    model_update_export_to_telemetry: bool
    _console_session: runtime_logging.RunConsoleLoggingSession
    _artifacts: SearchRuntimeArtifacts
    _engine: SearchRuntimeEngine
    observer: SearchObserver
    _surface_option_catalog_cache: dict[int, dict[str, tuple[str | None, ...]]] = field(
        default_factory=dict
    )
    _surface_option_catalog_error_generations: set[int] = field(default_factory=set)
    _generation_telemetry_extensions: dict[int, dict[str, dict[str, JsonValue]]] = (
        field(default_factory=dict)
    )
    _closed: bool = False
    _run_end_emitted: bool = False

    @classmethod
    def start(
        cls,
        *,
        run_id: str,
        run_root: Path,
        artifacts_root: Path,
        mode: runtime_config.SearchLogMode,
        level: int | str,
        max_generations: int,
        max_evaluations: int | None = None,
        search_timeout_s: float | None = None,
        tty_policy: runtime_config.SearchTTYPolicy = "auto",
        telemetry_config: TelemetryConfig | None = None,
        model_update_capture_level: ModelUpdateCaptureLevel = "compact",
        model_update_summary_level: ModelUpdateSummaryLevel = "basic",
        model_update_top_contexts: int = 20,
        model_update_export_to_telemetry: bool = True,
    ) -> "SearchSession":
        resolved_level = runtime_logging.resolve_log_level(level)
        resolved_tty_policy = runtime_config.resolve_search_tty_policy(
            tty_policy,
            default_policy="auto",
        )
        resolved_model_update_capture_level = normalize_model_update_capture_level(
            model_update_capture_level
        )
        resolved_model_update_summary_level = normalize_model_update_summary_level(
            model_update_summary_level
        )
        if model_update_top_contexts <= 0:
            raise ValueError("model_update_top_contexts must be >= 1.")
        resolved_telemetry_config = (
            runtime_config.resolve_telemetry_config(
                default_mode="basic",
                default_sinks=("local",),
                default_snapshot_period_s=1.0,
                default_hypervolume_reference=None,
            )
            if telemetry_config is None
            else telemetry_config
        )
        effective_mode = _effective_mode(mode, tty_policy=resolved_tty_policy)

        console_level: int | str = resolved_level if effective_mode != "off" else 60
        console_session = runtime_logging.RunConsoleLoggingSession.start(
            level=console_level
        )

        renderer_error: BaseException | None = None
        renderer: SearchRenderer
        fallback_renderer: SearchRenderer | None = None
        if effective_mode == "interactive":
            fallback_renderer = PlainRenderer()
            try:
                renderer = _build_renderer("interactive")
            except BaseException as exc:  # pragma: no cover - defensive fallback
                renderer_error = exc
                renderer = PlainRenderer()
                fallback_renderer = None
                effective_mode = "plain"
        else:
            renderer = _build_renderer(effective_mode)

        artifacts = SearchRuntimeArtifacts.open(
            run_id=run_id,
            artifacts_root=artifacts_root,
            interactive_enabled=(effective_mode == "interactive"),
            model_updates_enabled=(resolved_model_update_capture_level != "off"),
            model_drift_summary_enabled=(
                resolved_model_update_capture_level != "off"
                and resolved_model_update_summary_level != "off"
            ),
            telemetry_enabled=(resolved_telemetry_config.mode != "off"),
        )
        telemetry = (
            SearchTelemetryAggregator(
                run_id=run_id,
                config=resolved_telemetry_config,
                include_model_updates=bool(model_update_export_to_telemetry),
            )
            if resolved_telemetry_config.mode != "off"
            else None
        )
        telemetry_dispatcher, telemetry_init_errors = build_telemetry_dispatcher(
            run_id=run_id,
            config=resolved_telemetry_config,
            artifacts=artifacts,
        )
        engine = SearchRuntimeEngine.create(
            run_id=run_id,
            mode=effective_mode,
            max_generations=max_generations,
            renderer=renderer,
            fallback_renderer=fallback_renderer,
            artifacts=artifacts,
            telemetry=telemetry,
            telemetry_dispatcher=telemetry_dispatcher,
        )

        session = cls(
            run_id=run_id,
            run_root=run_root,
            artifacts_root=artifacts_root,
            requested_mode=mode,
            effective_mode=effective_mode,
            requested_tty_policy=resolved_tty_policy,
            effective_tty_policy=resolved_tty_policy,
            level=resolved_level,
            max_generations=max_generations,
            max_evaluations=max_evaluations,
            search_timeout_s=search_timeout_s,
            telemetry_mode=resolved_telemetry_config.mode,
            telemetry_sinks=tuple(resolved_telemetry_config.sinks),
            telemetry_snapshot_period_s=float(
                resolved_telemetry_config.snapshot_period_s
            ),
            telemetry_hypervolume_reference=resolved_telemetry_config.hypervolume_reference,
            telemetry_emit_periodic_snapshots=bool(
                resolved_telemetry_config.emit_periodic_snapshots
            ),
            model_update_capture_level=resolved_model_update_capture_level,
            model_update_summary_level=resolved_model_update_summary_level,
            model_update_top_contexts=int(model_update_top_contexts),
            model_update_export_to_telemetry=bool(model_update_export_to_telemetry),
            _console_session=console_session,
            _artifacts=artifacts,
            _engine=engine,
            observer=cast(SearchObserver, None),
        )
        session.observer = _SessionObserver(session=session)
        session._engine.start()

        if renderer_error is not None:
            session.emit_error(
                message=(
                    "Interactive renderer init failed: "
                    f"{type(renderer_error).__name__}: {renderer_error}"
                ),
                category="RENDERER_ERROR",
            )
        for sink_error in telemetry_init_errors:
            session.emit_error(
                message=(
                    f"Telemetry sink initialization failed for sink={sink_error.sink_id}: "
                    f"{sink_error.error_type}: {sink_error.message}"
                ),
                category="TELEMETRY_SINK_ERROR",
            )

        return session

    @property
    def log_queue(self) -> object:
        return self._console_session.log_queue

    @property
    def state(self) -> RunViewState:
        return self._engine.snapshot_state()

    def set_population_size(self, population_size: int | None) -> None:
        self._engine.set_population_size(population_size)

    @property
    def should_stop(self) -> bool:
        return self._engine.should_stop()

    def request_stop(self) -> None:
        self._engine.request_stop()

    def supports_interactive_ui_loop(self) -> bool:
        return self._engine.supports_interactive_ui_loop()

    def run_interactive_ui_loop(self) -> None:
        self._engine.run_interactive_ui_loop()

    def publish_pipeline_sampled(
        self,
        *,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        self._engine.publish_pipeline_sampled(
            pipeline_repr=pipeline_repr,
            source=source,
            pipeline_hash=pipeline_hash,
            pipeline_json=pipeline_json,
            sample_seq=sample_seq,
        )

    def publish_search_space_graph(
        self,
        *,
        nodes: list[dict[str, JsonValue]],
        edges: list[dict[str, JsonValue]],
    ) -> None:
        self._engine.publish_search_space_graph(nodes=nodes, edges=edges)

    def publish_model_update_batch(
        self,
        *,
        summary: ModelDriftSummary,
        updates: list[ModelUpdateRecord] | None = None,
    ) -> None:
        serialized_updates = (
            [update.to_dict() for update in updates] if updates is not None else None
        )
        if serialized_updates is not None:
            self._attach_surface_option_catalogs(updates=serialized_updates)
        self._engine.publish_model_update_batch(
            summary=summary.to_dict(),
            updates=serialized_updates,
        )

    def record_model_updates(
        self,
        *,
        updates: list[ModelUpdateRecord],
        summary: ModelDriftSummary,
    ) -> None:
        if self.model_update_capture_level == "off":
            return
        for update in updates:
            self._artifacts.write_model_update(update)
        if self.model_update_summary_level != "off":
            self._artifacts.write_model_drift_summary(summary)
            self.publish_model_update_batch(summary=summary, updates=updates)

    def record_generation_telemetry_extension(
        self,
        generation: int,
        name: str,
        payload: dict[str, JsonValue],
    ) -> None:
        if int(generation) < 0:
            raise ValueError("generation must be >= 0.")
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("generation telemetry extension name must be non-empty.")
        normalized_payload = _normalize_json_object_payload(
            payload=payload,
            context=f"generation telemetry extension {normalized_name!r}",
        )
        generation_key = int(generation)
        by_name = self._generation_telemetry_extensions.setdefault(generation_key, {})
        if normalized_name in by_name:
            raise ValueError(
                "generation telemetry extension already recorded for "
                f"generation={generation_key}, name={normalized_name!r}."
            )
        by_name[normalized_name] = normalized_payload

    def consume_generation_telemetry_extensions(
        self,
        *,
        generation: int,
    ) -> dict[str, dict[str, JsonValue]]:
        payload = self._generation_telemetry_extensions.pop(int(generation), {})
        return {
            key: dict(value)
            for key, value in sorted(payload.items(), key=lambda item: item[0])
        }

    def _attach_surface_option_catalogs(
        self, *, updates: list[dict[str, JsonValue]]
    ) -> None:
        for update in updates:
            method = update.get("method")
            target = update.get("target")
            generation = to_int(update.get("generation"))
            if method not in {"categorical", "choice"}:
                continue
            if not isinstance(target, str) or not target:
                continue
            if generation is None:
                continue
            existing_catalog = update.get("option_catalog")
            if isinstance(existing_catalog, list):
                continue
            by_target = self._surface_option_catalogs_for_generation(generation)
            catalog = by_target.get(target)
            if catalog is None:
                continue
            update["option_catalog"] = encode_option_catalog(catalog)

    def _surface_option_catalogs_for_generation(
        self, generation: int
    ) -> dict[str, tuple[str | None, ...]]:
        cached = self._surface_option_catalog_cache.get(int(generation))
        if cached is not None:
            return cached

        surface_path = (
            self.artifacts_root
            / "hyperpriors"
            / f"gen_{int(generation):04d}"
            / "action_surface_index.json"
        )
        if not surface_path.exists():
            self._surface_option_catalog_cache[int(generation)] = {}
            return {}

        try:
            payload = json.loads(surface_path.read_text(encoding="utf-8"))
            catalogs = extract_option_catalogs_from_surface_payload(payload)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._surface_option_catalog_cache[int(generation)] = {}
            if int(generation) not in self._surface_option_catalog_error_generations:
                self._surface_option_catalog_error_generations.add(int(generation))
                self.emit_error(
                    message=(
                        "Failed to load hyperpriors action-surface option catalogs for "
                        f"generation={int(generation)} from {surface_path}: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    generation=int(generation),
                    category="OBSERVABILITY_ERROR",
                )
            return {}

        self._surface_option_catalog_cache[int(generation)] = catalogs
        return catalogs

    def emit(self, event: RunEvent) -> None:
        if event.event_type == "run_end":
            self._run_end_emitted = True
        self._engine.publish_event(event)

    def emit_error(
        self,
        *,
        message: str,
        generation: int | None = None,
        category: str = "ERROR",
    ) -> None:
        self.emit(
            RunEvent(
                event_type="error",
                run_id=self.run_id,
                timestamp=utc_now_iso(),
                generation=generation,
                error_category=category,
                error_message=message,
            )
        )

    def finalize_run(
        self,
        *,
        results: Sequence[object] | None,
        generation: int | None,
        termination_reason: runtime_stop_conditions.SearchTerminationReason,
        error_message: str | None = None,
    ) -> None:
        if self._run_end_emitted:
            return
        if not runtime_stop_conditions.is_termination_reason(termination_reason):
            raise ValueError(
                "termination_reason must be a canonical value "
                "('max_generations_reached', 'max_evaluations_reached', "
                "'search_timeout_reached', 'stopped', 'error')."
            )

        payload: dict[str, object] = {
            "pareto_size": len(results) if results is not None else 0,
            "stop_requested": self.should_stop,
            "termination_reason": termination_reason,
        }
        if error_message:
            payload["error_message"] = error_message

        state = self.state
        self.emit(
            RunEvent(
                event_type="run_end",
                run_id=self.run_id,
                timestamp=utc_now_iso(),
                generation=(
                    state.current_generation if generation is None else int(generation)
                ),
                payload=cast(dict[str, object], payload),
            )
        )

    def infer_termination_reason(
        self,
    ) -> runtime_stop_conditions.SearchTerminationReason:
        """Infer canonical run termination reason from current runtime state."""

        state = self.state
        return runtime_stop_conditions.resolve_termination_reason(
            explicit_reason=None,
            stop_requested=self.should_stop,
            max_generations=self.max_generations,
            current_generation=state.current_generation,
            total_evaluated=state.total_evaluated,
            max_evaluations=self.max_evaluations,
            elapsed_s=state.elapsed_s,
            search_timeout_s=self.search_timeout_s,
        )

    def close(self) -> None:
        if self._closed:
            return

        state = self._engine.shutdown()
        self.effective_mode = cast(runtime_config.SearchLogMode, state.mode)
        self._artifacts.write_best_candidates(state=state, mode=state.mode)
        self._artifacts.close()
        self._console_session.close()
        self._closed = True


def _build_renderer(mode: runtime_config.SearchLogMode) -> SearchRenderer:
    if mode == "off":
        return NullRenderer()
    if mode == "jsonl":
        return JsonlRenderer()
    if mode == "interactive":
        return InteractiveTextualRenderer()
    return PlainRenderer()


def _effective_mode(
    mode: runtime_config.SearchLogMode,
    *,
    tty_policy: runtime_config.SearchTTYPolicy,
) -> runtime_config.SearchLogMode:
    if mode != "interactive":
        return mode

    if tty_policy == "force":
        return "interactive"

    if runtime_config.is_interactive_tty_available():
        return "interactive"

    if tty_policy == "require":
        raise RuntimeError(
            "search_log_mode='interactive' requires a TTY when "
            "search_tty_policy='require'."
        )

    return "plain"


def _normalize_json_object_payload(
    *,
    payload: dict[str, JsonValue],
    context: str,
) -> dict[str, JsonValue]:
    try:
        normalized = json.loads(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be JSON-serializable.") from exc
    if not isinstance(normalized, dict):
        raise ValueError(f"{context} must normalize to a JSON object.")
    return cast(dict[str, JsonValue], normalized)
