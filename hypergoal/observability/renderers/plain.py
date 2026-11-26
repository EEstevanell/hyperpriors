"""Plain text renderer for search operator output."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState


@dataclass(slots=True)
class PlainRenderer:
    """Emit concise, human-readable progress lines via stdlib logging."""

    logger_name: str = "hypergoal.runtime.searchui"

    @property
    def _logger(self) -> logging.Logger:
        return logging.getLogger(self.logger_name)

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        if event.event_type == "run_start":
            max_gen = state.max_generations
            max_text = str(max_gen) if max_gen is not None else "?"
            objectives = (
                ", ".join(state.objective_names) if state.objective_names else "?"
            )
            self._logger.info(
                "search_start max_generations=%s objectives=%s",
                max_text,
                objectives,
                extra={"run_id": state.run_id, "generation": 0},
            )
            return

        if event.event_type == "generation_start":
            current = state.current_generation
            max_gen = state.max_generations
            current_text = str(current) if current is not None else "?"
            max_text = str(max_gen) if max_gen is not None else "?"
            self._logger.info(
                "generation_progress g=%s/%s evals=%s",
                current_text,
                max_text,
                state.generation_evaluated,
                extra={"run_id": state.run_id, "generation": current},
            )
            return

        if event.event_type == "evaluation_start":
            payload = event.payload or {}
            idx = payload.get("evaluation_index")
            total = payload.get("evaluation_total")
            if isinstance(idx, int) and isinstance(total, int) and total > 0:
                progress = f"{idx}/{total}"
            else:
                progress = "?"
            self._logger.info(
                "evaluation_start seq=%s progress=%s pipeline=%s source=%s",
                event.evaluation_seq if event.evaluation_seq is not None else "?",
                progress,
                (event.pipeline_hash or "")[:12],
                event.source or "?",
                extra={
                    "run_id": state.run_id,
                    "generation": event.generation,
                    "evaluation_seq": event.evaluation_seq,
                },
            )
            return

        if event.event_type == "evaluation_end":
            best = "n/a" if state.best_score is None else f"{state.best_score:.6f}"
            self._logger.info(
                "evaluation_progress seq=%s evals=%s success=%s error=%s best=%s",
                event.evaluation_seq if event.evaluation_seq is not None else "?",
                state.total_evaluated,
                state.success_count,
                state.error_count,
                best,
                extra={
                    "run_id": state.run_id,
                    "generation": event.generation,
                    "evaluation_id": event.evaluation_id,
                    "evaluation_seq": event.evaluation_seq,
                    "status": event.status,
                },
            )
            return

        if event.event_type == "generation_end":
            best = "n/a" if state.best_score is None else f"{state.best_score:.6f}"
            self._logger.info(
                "generation_end evals=%s success=%s error=%s best=%s",
                state.total_evaluated,
                state.success_count,
                state.error_count,
                best,
                extra={"run_id": state.run_id, "generation": event.generation},
            )
            return

        if event.event_type == "error":
            self._logger.error(
                "search_error %s",
                event.error_message or "unknown error",
                extra={
                    "run_id": state.run_id,
                    "generation": event.generation,
                    "status": event.error_category,
                },
            )
            return

        if event.event_type == "run_end":
            best = "n/a" if state.best_score is None else f"{state.best_score:.6f}"
            self._logger.info(
                "search_end evals=%s success=%s error=%s best=%s stop_requested=%s",
                state.total_evaluated,
                state.success_count,
                state.error_count,
                best,
                state.stop_requested,
                extra={"run_id": state.run_id, "generation": state.current_generation},
            )

    def on_state(self, state: RunViewState) -> None:
        _ = state

    def close(self, state: RunViewState) -> None:
        _ = state
