"""Search session observer implementation and event payload helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import signal
from typing import TYPE_CHECKING, Sequence, cast

from hypergoal.observability.events import JsonValue, RunEvent, utc_now_iso
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.optimization.search.model_updates import (
    ModelDriftSummary,
    ModelUpdateRecord,
)

from hypergoal.api.runtime.search_graph_payloads import (
    extract_search_space_graph_payload,
)

if TYPE_CHECKING:
    from hypergoal.api.runtime.search_session import SearchSession


@dataclass(slots=True)
class _SessionObserver:
    """Session observer that translates search callbacks to run events."""

    session: SearchSession
    objective_names: tuple[str, ...] = ()
    pending_sampled_by_seq: dict[int, tuple[str | None, str | None]] = field(
        default_factory=dict
    )
    inflight_eval_to_sample: dict[int, int] = field(default_factory=dict)

    @property
    def should_stop(self) -> bool:
        return self.session.should_stop

    def on_run_start(self, state: object) -> None:
        self.pending_sampled_by_seq.clear()
        self.inflight_eval_to_sample.clear()
        objective_names = _objective_names(state)
        maximize = _maximize(state)
        observable_names = _observable_names(state)
        observable_maximize = _observable_maximize(state)
        self.objective_names = objective_names
        self.session.emit(
            RunEvent(
                event_type="run_start",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                payload={
                    "max_generations": self.session.max_generations,
                    "max_evaluations": self.session.max_evaluations,
                    "search_timeout_s": self.session.search_timeout_s,
                    "objectives": list(objective_names),
                    "maximize": [bool(x) for x in maximize],
                    "observables": list(observable_names),
                    "observables_maximize": [bool(x) for x in observable_maximize],
                },
            )
        )
        nodes, edges = extract_search_space_graph_payload(state)
        if edges:
            self.session.publish_search_space_graph(nodes=nodes, edges=edges)

    def on_generation_start(self, state: object, generation: int) -> None:
        _ = state
        self.session.emit(
            RunEvent(
                event_type="generation_start",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                generation=generation,
                payload={"max_generations": self.session.max_generations},
            )
        )

    def on_evaluation_start(
        self,
        state: object,
        generation: int,
        pipeline_hash: str,
        source: str,
        index: int,
        total: int,
        evaluation_seq: int,
        sample_seq: int | None = None,
    ) -> None:
        _ = state
        self._validate_evaluation_start_correlation(
            generation=generation,
            evaluation_seq=evaluation_seq,
            sample_seq=sample_seq,
            pipeline_hash=pipeline_hash,
            source=source,
        )
        self.session.emit(
            RunEvent(
                event_type="evaluation_start",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                generation=generation,
                evaluation_seq=evaluation_seq,
                sample_seq=sample_seq,
                pipeline_hash=pipeline_hash,
                source=source,
                payload={
                    "evaluation_index": int(index),
                    "evaluation_total": int(total),
                },
            )
        )

    def on_pipeline_sampled(
        self,
        state: object,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, JsonValue] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        _ = state
        if sample_seq is None or int(sample_seq) <= 0:
            self._emit_sampling_correlation_error(
                message=(
                    "pipeline_sampled callback missing valid sample_seq; expected "
                    "positive integer from search core."
                ),
                payload={
                    "stage": "pipeline_sampled",
                    "pipeline_hash": pipeline_hash,
                    "source": source,
                    "pipeline_repr": pipeline_repr,
                    "sample_seq": sample_seq,
                },
            )
        else:
            sample_key = int(sample_seq)
            existing = self.pending_sampled_by_seq.get(sample_key)
            current = (pipeline_hash, source)
            if existing is not None and existing != current:
                self._emit_sampling_correlation_error(
                    message=(
                        "Conflicting sampled candidate metadata for sample_seq "
                        f"{sample_key}: existing={existing}, incoming={current}."
                    ),
                    payload={
                        "stage": "pipeline_sampled",
                        "sample_seq": sample_key,
                        "existing_pipeline_hash": existing[0],
                        "existing_source": existing[1],
                        "incoming_pipeline_hash": pipeline_hash,
                        "incoming_source": source,
                    },
                )
            self.pending_sampled_by_seq[sample_key] = current
        self.session.emit(
            RunEvent(
                event_type="pipeline_sampled",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                sample_seq=sample_seq,
                pipeline_hash=pipeline_hash,
                source=source,
                payload=_pipeline_sampled_payload(
                    pipeline_repr=pipeline_repr,
                    pipeline_json=pipeline_json,
                ),
            )
        )
        self.session.publish_pipeline_sampled(
            pipeline_repr=pipeline_repr,
            source=source,
            pipeline_hash=pipeline_hash,
            pipeline_json=pipeline_json,
            sample_seq=sample_seq,
        )

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        sample_seq = self.inflight_eval_to_sample.pop(
            int(evidence.evaluation_seq),
            None,
        )
        if sample_seq is None:
            self._emit_sampling_correlation_error(
                message=(
                    "Missing sampling correlation for evaluation_end; no sample_seq "
                    f"found for evaluation_seq={evidence.evaluation_seq}."
                ),
                generation=evidence.generation,
                payload={
                    "stage": "evaluation_end",
                    "evaluation_seq": int(evidence.evaluation_seq),
                    "evaluation_id": evidence.evaluation_id,
                    "pipeline_hash": evidence.pipeline_hash,
                    "source": evidence.source,
                },
            )
        metrics = _fitness_metrics(
            fitness=evidence.fitness,
            objective_names=self.objective_names,
        )
        payload = _evaluation_end_payload(evidence=evidence, objectives=metrics)

        self.session.emit(
            RunEvent(
                event_type="evaluation_end",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                generation=evidence.generation,
                evaluation_id=evidence.evaluation_id,
                evaluation_seq=evidence.evaluation_seq,
                sample_seq=sample_seq,
                pipeline_hash=evidence.pipeline_hash,
                status=evidence.status,
                source=evidence.source,
                metrics=metrics or None,
                error_category=(None if evidence.is_success else evidence.status),
                error_message=(None if evidence.is_success else evidence.error_message),
                payload=payload,
            )
        )

        if evidence.is_success:
            return

        self.session.emit_error(
            message=evidence.error_message or "evaluation failed",
            generation=evidence.generation,
            category=evidence.status,
        )

    def _validate_evaluation_start_correlation(
        self,
        *,
        generation: int,
        evaluation_seq: int,
        sample_seq: int | None,
        pipeline_hash: str | None,
        source: str,
    ) -> None:
        if sample_seq is None or int(sample_seq) <= 0:
            self._emit_sampling_correlation_error(
                message=(
                    "evaluation_start callback missing valid sample_seq; expected "
                    "positive integer propagated from sampling stage."
                ),
                generation=generation,
                payload={
                    "stage": "evaluation_start",
                    "evaluation_seq": int(evaluation_seq),
                    "sample_seq": sample_seq,
                    "pipeline_hash": pipeline_hash,
                    "source": source,
                },
            )
            return

        sample_key = int(sample_seq)
        sampled = self.pending_sampled_by_seq.pop(sample_key, None)
        if sampled is None:
            self._emit_sampling_correlation_error(
                message=(
                    "evaluation_start references unknown sample_seq "
                    f"{sample_key}; expected prior pipeline_sampled event."
                ),
                generation=generation,
                payload={
                    "stage": "evaluation_start",
                    "evaluation_seq": int(evaluation_seq),
                    "sample_seq": sample_key,
                    "pipeline_hash": pipeline_hash,
                    "source": source,
                },
            )
            return

        sampled_hash, sampled_source = sampled
        if (
            sampled_hash is not None
            and pipeline_hash is not None
            and sampled_hash != pipeline_hash
        ):
            self._emit_sampling_correlation_error(
                message=(
                    "evaluation_start pipeline_hash mismatch for sample_seq "
                    f"{sample_key}: sampled={sampled_hash}, evaluation={pipeline_hash}."
                ),
                generation=generation,
                payload={
                    "stage": "evaluation_start",
                    "evaluation_seq": int(evaluation_seq),
                    "sample_seq": sample_key,
                    "sampled_pipeline_hash": sampled_hash,
                    "evaluation_pipeline_hash": pipeline_hash,
                    "source": source,
                },
            )
        if sampled_source is not None and sampled_source != source:
            self._emit_sampling_correlation_error(
                message=(
                    "evaluation_start source mismatch for sample_seq "
                    f"{sample_key}: sampled={sampled_source}, evaluation={source}."
                ),
                generation=generation,
                payload={
                    "stage": "evaluation_start",
                    "evaluation_seq": int(evaluation_seq),
                    "sample_seq": sample_key,
                    "sampled_source": sampled_source,
                    "evaluation_source": source,
                    "pipeline_hash": pipeline_hash,
                },
            )

        mapped = self.inflight_eval_to_sample.get(int(evaluation_seq))
        if mapped is not None and mapped != sample_key:
            self._emit_sampling_correlation_error(
                message=(
                    "evaluation_seq already mapped to different sample_seq: "
                    f"evaluation_seq={evaluation_seq}, existing_sample_seq={mapped}, "
                    f"incoming_sample_seq={sample_key}."
                ),
                generation=generation,
                payload={
                    "stage": "evaluation_start",
                    "evaluation_seq": int(evaluation_seq),
                    "existing_sample_seq": int(mapped),
                    "incoming_sample_seq": sample_key,
                    "pipeline_hash": pipeline_hash,
                    "source": source,
                },
            )
        self.inflight_eval_to_sample[int(evaluation_seq)] = sample_key

    def _emit_sampling_correlation_error(
        self,
        *,
        message: str,
        payload: dict[str, JsonValue],
        generation: int | None = None,
    ) -> None:
        self.session.emit(
            RunEvent(
                event_type="error",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                generation=generation,
                error_category="SAMPLING_CORRELATION_ERROR",
                error_message=message,
                payload=payload,
            )
        )

    def on_generation_end(self, generation: Generation) -> None:
        # Sampling rows may legitimately remain unevaluated when run/generation stop
        # conditions are reached; clear them to keep observer memory bounded.
        self.pending_sampled_by_seq.clear()
        payload: dict[str, JsonValue] = {
            "successful": len(generation.successful),
            "failed": len(generation.failed),
        }
        generation_extensions = self.session.consume_generation_telemetry_extensions(
            generation=generation.number
        )
        if generation_extensions:
            payload["generation_extensions"] = generation_extensions
        self.session.emit(
            RunEvent(
                event_type="generation_end",
                run_id=self.session.run_id,
                timestamp=utc_now_iso(),
                generation=generation.number,
                payload=payload,
            )
        )

    def on_model_update_batch(
        self,
        state: object,
        generation: int,
        updates: list[ModelUpdateRecord],
        summary: ModelDriftSummary,
    ) -> None:
        _ = state, generation
        if not updates:
            return
        self.session.record_model_updates(updates=updates, summary=summary)

    def on_run_end(self, results: Sequence[object]) -> None:
        _ = results
        self.pending_sampled_by_seq.clear()
        self.inflight_eval_to_sample.clear()


_CRASH_EXITCODE_PATTERN = re.compile(r"exitcode\s*=\s*(-?\d+)")
_LIKELY_SIGNAL_EXIT_CODES = frozenset({9})


def _pipeline_sampled_payload(
    *,
    pipeline_repr: str,
    pipeline_json: dict[str, JsonValue] | None,
) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {"pipeline_repr": pipeline_repr}
    if pipeline_json is not None:
        payload["pipeline_json"] = pipeline_json
    return payload


def _evaluation_end_payload(
    *,
    evidence: PipelineEvidence,
    objectives: dict[str, float],
) -> dict[str, JsonValue]:
    crash_exit_code = _parse_crash_exit_code(evidence.error_message)
    payload: dict[str, JsonValue] = {
        "objectives": {str(name): float(value) for name, value in objectives.items()},
        "observations": {
            str(name): value for name, value in sorted(evidence.observations.items())
        },
        "error_type": evidence.error_type,
        "error_message": evidence.error_message,
        "error_traceback": evidence.error_traceback,
        "warnings": [],
        "crash_exit_code": crash_exit_code,
        "crash_signal": _crash_signal_name(crash_exit_code, status=evidence.status),
        "custom": {str(name): value for name, value in sorted(evidence.custom.items())},
    }
    return payload


def _parse_crash_exit_code(message: str | None) -> int | None:
    if not isinstance(message, str) or not message:
        return None
    match = _CRASH_EXITCODE_PATTERN.search(message)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _crash_signal_name(exit_code: int | None, *, status: str) -> str | None:
    if status != "CRASH" or exit_code is None:
        return None

    signal_number: int | None = None
    if exit_code < 0:
        signal_number = -exit_code
    elif exit_code in _LIKELY_SIGNAL_EXIT_CODES:
        signal_number = exit_code

    if signal_number is None:
        return None
    try:
        return signal.Signals(signal_number).name
    except ValueError:
        return f"SIG{signal_number}"


def _objective_names(state: object) -> tuple[str, ...]:
    raw = getattr(state, "objectives", ())
    names: list[str] = []
    for item in cast(Sequence[object], raw):
        name = getattr(item, "name", None)
        if isinstance(name, str) and name:
            names.append(name)
    return tuple(names)


def _maximize(state: object) -> tuple[bool, ...]:
    raw = getattr(state, "maximize", ())
    maximize = [bool(x) for x in cast(Sequence[object], raw)]
    return tuple(maximize)


def _observable_names(state: object) -> tuple[str, ...]:
    raw = getattr(state, "observables", ())
    names: list[str] = []
    for item in cast(Sequence[object], raw):
        name = getattr(item, "name", None)
        if isinstance(name, str) and name:
            names.append(name)
    return tuple(names)


def _observable_maximize(state: object) -> tuple[bool, ...]:
    raw = getattr(state, "observables", ())
    maximize: list[bool] = []
    for item in cast(Sequence[object], raw):
        maximize.append(bool(getattr(item, "maximize", True)))
    return tuple(maximize)


def _fitness_metrics(
    *,
    fitness: tuple[float, ...] | None,
    objective_names: tuple[str, ...],
) -> dict[str, float]:
    if not fitness:
        return {}

    out: dict[str, float] = {}
    for idx, value in enumerate(fitness):
        key = objective_names[idx] if idx < len(objective_names) else f"objective_{idx}"
        out[key] = float(value)
    return out
