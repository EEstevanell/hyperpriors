"""Search-level observability via observer hooks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol, Sequence, TypeAlias

from hypergoal.observability.events import JsonValue
from hypergoal.observability.observer_compat import (
    call_evaluation_start,
    call_pipeline_sampled,
)
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence

if TYPE_CHECKING:
    from hypergoal.optimization.search.model_updates import (
        ModelDriftSummary,
        ModelUpdateRecord,
    )

_observer_logger = logging.getLogger("hypergoal.observability")

SearchState: TypeAlias = object
SearchResult: TypeAlias = object


class SearchObserver(Protocol):
    """Observer for search lifecycle events."""

    def on_run_start(self, state: SearchState) -> None: ...
    def on_generation_start(self, state: SearchState, generation: int) -> None: ...
    def on_pipeline_sampled(
        self,
        state: SearchState,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None: ...
    def on_evaluation_start(
        self,
        state: SearchState,
        generation: int,
        pipeline_hash: str,
        source: str,
        index: int,
        total: int,
        evaluation_seq: int,
        sample_seq: int | None = None,
    ) -> None: ...
    def on_evaluation_end(self, evidence: PipelineEvidence) -> None: ...
    def on_generation_end(self, generation: Generation) -> None: ...
    def on_model_update_batch(
        self,
        state: SearchState,
        generation: int,
        updates: list["ModelUpdateRecord"],
        summary: "ModelDriftSummary",
    ) -> None: ...
    def on_run_end(self, results: Sequence[SearchResult]) -> None: ...
    @property
    def should_stop(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class NullObserver:
    """No-op observer for silent runs and tests."""

    def on_run_start(self, state: SearchState) -> None:
        _ = state

    def on_generation_start(self, state: SearchState, generation: int) -> None:
        _ = state, generation

    def on_pipeline_sampled(
        self,
        state: SearchState,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        _ = state, pipeline_repr, source, pipeline_hash, pipeline_json, sample_seq

    def on_evaluation_start(
        self,
        state: SearchState,
        generation: int,
        pipeline_hash: str,
        source: str,
        index: int,
        total: int,
        evaluation_seq: int,
        sample_seq: int | None = None,
    ) -> None:
        _ = (
            state,
            generation,
            pipeline_hash,
            source,
            index,
            total,
            evaluation_seq,
            sample_seq,
        )

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        _ = evidence

    def on_generation_end(self, generation: Generation) -> None:
        _ = generation

    def on_model_update_batch(
        self,
        state: SearchState,
        generation: int,
        updates: list["ModelUpdateRecord"],
        summary: "ModelDriftSummary",
    ) -> None:
        _ = state, generation, updates, summary

    def on_run_end(self, results: Sequence[SearchResult]) -> None:
        _ = results

    @property
    def should_stop(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class LoggingObserver:
    """Emit structured stdlib logs for search lifecycle events."""

    run_id: str
    logger_name: str = "hypergoal.optimization.search"

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be a non-empty string.")

    @property
    def _logger(self) -> logging.Logger:
        return logging.getLogger(self.logger_name)

    def on_run_start(self, state: SearchState) -> None:
        _ = state
        self._logger.info("run_start", extra={"run_id": self.run_id})

    def on_generation_start(self, state: SearchState, generation: int) -> None:
        _ = state
        self._logger.info(
            "generation_start",
            extra={"run_id": self.run_id, "generation": generation},
        )

    def on_pipeline_sampled(
        self,
        state: SearchState,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        _ = state
        payload = {
            "run_id": self.run_id,
            "pipeline_repr": pipeline_repr,
            "source": source,
        }
        if pipeline_hash is not None:
            payload["pipeline_hash"] = pipeline_hash
        if pipeline_json is not None:
            payload["pipeline_json"] = pipeline_json
        if sample_seq is not None:
            payload["sample_seq"] = int(sample_seq)
        self._logger.debug("pipeline_sampled", extra=payload)

    def on_evaluation_start(
        self,
        state: SearchState,
        generation: int,
        pipeline_hash: str,
        source: str,
        index: int,
        total: int,
        evaluation_seq: int,
        sample_seq: int | None = None,
    ) -> None:
        _ = state
        payload = {
            "run_id": self.run_id,
            "generation": generation,
            "pipeline_hash": pipeline_hash,
            "source": source,
            "evaluation_index": index,
            "evaluation_total": total,
            "evaluation_seq": evaluation_seq,
        }
        if sample_seq is not None:
            payload["sample_seq"] = int(sample_seq)
        self._logger.info("evaluation_start", extra=payload)

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        self._logger.info(
            "evaluation_end",
            extra={
                "run_id": self.run_id,
                "evaluation_id": evidence.evaluation_id,
                "evaluation_seq": evidence.evaluation_seq,
                "generation": evidence.generation,
                "pipeline_hash": evidence.pipeline_hash,
                "status": evidence.status,
                "source": evidence.source,
            },
        )

    def on_generation_end(self, generation: Generation) -> None:
        self._logger.info(
            "generation_end",
            extra={
                "run_id": self.run_id,
                "generation": generation.number,
                "successful": len(generation.successful),
                "failed": len(generation.failed),
            },
        )

    def on_model_update_batch(
        self,
        state: SearchState,
        generation: int,
        updates: list["ModelUpdateRecord"],
        summary: "ModelDriftSummary",
    ) -> None:
        _ = state
        self._logger.debug(
            "model_update_batch",
            extra={
                "run_id": self.run_id,
                "generation": generation,
                "updates_total": int(summary.updates_total),
                "source_counts": dict(summary.source_counts),
                "updates_count": len(updates),
            },
        )

    def on_run_end(self, results: Sequence[SearchResult]) -> None:
        self._logger.info(
            "run_end",
            extra={"run_id": self.run_id, "pareto_size": len(results)},
        )

    @property
    def should_stop(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class _CompositeSearchObserver:
    observers: tuple[SearchObserver, ...]
    strict: bool

    def _guard(self, obs: SearchObserver, method: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except BaseException:
            if self.strict:
                raise
            _observer_logger.exception(
                "observer_error",
                extra={"observer_method": method, "observer_type": type(obs).__name__},
            )

    def on_run_start(self, state: SearchState) -> None:
        for obs in self.observers:
            self._guard(obs, "on_run_start", lambda obs=obs: obs.on_run_start(state))

    def on_generation_start(self, state: SearchState, generation: int) -> None:
        for obs in self.observers:
            self._guard(
                obs,
                "on_generation_start",
                lambda obs=obs: obs.on_generation_start(state, generation),
            )

    def on_pipeline_sampled(
        self,
        state: SearchState,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        for obs in self.observers:
            method = getattr(obs, "on_pipeline_sampled", None)
            if not callable(method):
                continue

            def _call(method=method) -> None:  # noqa: B023
                call_pipeline_sampled(
                    method,
                    state=state,
                    pipeline_repr=pipeline_repr,
                    source=source,
                    pipeline_hash=pipeline_hash,
                    pipeline_json=pipeline_json,
                    sample_seq=sample_seq,
                )

            self._guard(obs, "on_pipeline_sampled", _call)

    def on_evaluation_start(
        self,
        state: SearchState,
        generation: int,
        pipeline_hash: str,
        source: str,
        index: int,
        total: int,
        evaluation_seq: int,
        sample_seq: int | None = None,
    ) -> None:
        for obs in self.observers:
            method = getattr(obs, "on_evaluation_start", None)
            if not callable(method):
                continue
            self._guard(
                obs,
                "on_evaluation_start",
                lambda method=method: call_evaluation_start(
                    method,
                    state=state,
                    generation=generation,
                    pipeline_hash=pipeline_hash,
                    source=source,
                    index=index,
                    total=total,
                    evaluation_seq=evaluation_seq,
                    sample_seq=sample_seq,
                ),
            )

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        for obs in self.observers:
            self._guard(
                obs,
                "on_evaluation_end",
                lambda obs=obs: obs.on_evaluation_end(evidence),
            )

    def on_generation_end(self, generation: Generation) -> None:
        for obs in self.observers:
            self._guard(
                obs,
                "on_generation_end",
                lambda obs=obs: obs.on_generation_end(generation),
            )

    def on_model_update_batch(
        self,
        state: SearchState,
        generation: int,
        updates: list["ModelUpdateRecord"],
        summary: "ModelDriftSummary",
    ) -> None:
        for obs in self.observers:
            method = getattr(obs, "on_model_update_batch", None)
            if not callable(method):
                continue
            self._guard(
                obs,
                "on_model_update_batch",
                lambda method=method: method(state, generation, updates, summary),
            )

    def on_run_end(self, results: Sequence[SearchResult]) -> None:
        for obs in self.observers:
            self._guard(
                obs,
                "on_run_end",
                lambda obs=obs: obs.on_run_end(results),
            )

    @property
    def should_stop(self) -> bool:
        return any(bool(getattr(obs, "should_stop", False)) for obs in self.observers)


def combine_observers(
    observers: Sequence[SearchObserver] | None, *, strict: bool = False
) -> SearchObserver:
    """Compose many observers into one.

    Args:
        observers: Sequence of observers (may be None).
        strict: When True, exceptions raised by observers propagate; otherwise
            they are swallowed and logged as best-effort.
    """

    if not observers:
        return NullObserver()

    flattened: list[SearchObserver] = []
    for obs in observers:
        if isinstance(obs, _CompositeSearchObserver):
            flattened.extend(obs.observers)
        else:
            flattened.append(obs)

    return _CompositeSearchObserver(observers=tuple(flattened), strict=strict)
