"""Probabilistic Grammatical Evolution (PGE) search loop (multi-objective by default)."""

from __future__ import annotations

import math
import re
import traceback
import uuid
from dataclasses import dataclass
from random import Random
from time import perf_counter
from typing import Iterable, Literal

from hypergoal.observability.observer_compat import (
    call_evaluation_start,
    call_pipeline_sampled,
)
from hypergoal.observability.observers import SearchObserver, combine_observers
from hypergoal.optimization.evidence.raising import raising_step_custom_fields
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.evidence.types import ExecutionStatusStr, PipelineEvidence
from hypergoal.optimization.hyperpriors.effective import apply_generation_proposal
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler, SamplerDecision
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.optimization.sampling.replay import ReplaySampler
from hypergoal.optimization.search.learning import (
    EliteSample,
    apply_generation_update,
    ensure_targets,
    pool_elites,
    validate_learning_factor,
)
from hypergoal.optimization.search.model_updates import (
    ModelUpdateCaptureLevel,
    ModelDriftSummary,
    ModelUpdateRecord,
    ModelUpdateSummaryLevel,
    build_model_update_record,
    capture_update_state,
    generation_update_events,
    normalize_model_update_capture_level,
    normalize_model_update_summary_level,
    summarize_generation_updates,
)
from hypergoal.optimization.search.result import (
    JsonValue,
    SearchResult,
    pipeline_snapshot,
)
from hypergoal.optimization.search.selectors import NSGAIISelector, Selector
from hypergoal.optimization.search.selectors.base import PopulationFitness
from hypergoal.optimization.search.state import GenerationState, SearchState
from hypergoal.core.pipeline import Pipeline
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationFailure,
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.runtime.evaluation.executor import ExecutionStatus

_EXECUTION_STATUS_MAP: dict[ExecutionStatus, ExecutionStatusStr] = {
    ExecutionStatus.SUCCESS: "SUCCESS",
    ExecutionStatus.TIMEOUT: "TIMEOUT",
    ExecutionStatus.OOM: "OOM",
    ExecutionStatus.CRASH: "CRASH",
    ExecutionStatus.ERROR: "ERROR",
    ExecutionStatus.REJECTED: "REJECTED",
}

_StopConditionReason = Literal[
    "max_generations_reached",
    "max_evaluations_reached",
    "search_timeout_reached",
    "stopped",
]

_CATEGORICAL_TRACE_METHODS = frozenset(
    {"categorical", "choice", "weighted_categorical", "weighted_choice"}
)
_TRACE_KEY_PATTERN = re.compile(r"^(\d{4})\.(method|handle|value|label)$")


def _execution_status_to_str(status: ExecutionStatus) -> ExecutionStatusStr:
    return _EXECUTION_STATUS_MAP[status]


def _worst_fitness(maximize: tuple[bool, ...]) -> tuple[float, ...]:
    return tuple(-math.inf if mx else math.inf for mx in maximize)


def _extract_categorical_trace_option_labels(
    trace: dict[str, str | int | float | bool],
) -> dict[tuple[str, int], list[str]]:
    indexed: dict[str, dict[str, str | int | float | bool]] = {}
    for key, value in trace.items():
        match = _TRACE_KEY_PATTERN.match(key)
        if match is None:
            continue
        prefix, suffix = match.groups()
        row = indexed.setdefault(prefix, {})
        row[suffix] = value

    labels: dict[tuple[str, int], list[str]] = {}
    for prefix in sorted(indexed):
        row = indexed[prefix]
        method = row.get("method")
        handle = row.get("handle")
        value = row.get("value")
        label = row.get("label")
        if method not in _CATEGORICAL_TRACE_METHODS:
            continue
        if not isinstance(handle, str) or not handle:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if not isinstance(label, str) or not label.strip():
            continue
        normalized_label = _normalize_trace_option_label(label)
        if not normalized_label:
            continue
        key = (handle, int(value))
        labels.setdefault(key, []).append(normalized_label)
    return labels


def _normalize_trace_option_label(label: str) -> str:
    normalized = label.strip()
    if (
        len(normalized) >= 2
        and normalized[0] == normalized[-1]
        and normalized[0] in {"'", '"'}
    ):
        normalized = normalized[1:-1].strip()
    return normalized


def _as_fitness(
    result: EvaluationResult, *, maximize: tuple[bool, ...]
) -> tuple[float, ...]:
    if isinstance(result, EvaluationSuccess):
        return tuple(float(x) for x in result.fitness)
    return _worst_fitness(maximize)


def _update_pareto_archive(
    archive: Iterable[SearchResult],
    candidates: Iterable[SearchResult],
    *,
    maximize: tuple[bool, ...],
) -> tuple[SearchResult, ...]:
    """Return the Pareto archive among ``archive ∪ candidates``.

    Convention:
        - Multi-objective: keep the non-dominated set.
        - Single-objective: keep exactly one best result (deterministic tie-break).
    """

    all_results = [*archive, *candidates]
    if not all_results:
        return ()

    if len(maximize) == 1:
        mx = maximize[0]
        best = (
            max(
                all_results,
                key=lambda r: (r.fitness[0], -r.generation, r.pipeline_hash),
            )
            if mx
            else min(
                all_results, key=lambda r: (r.fitness[0], r.generation, r.pipeline_hash)
            )
        )
        return (best,)

    keep: list[SearchResult] = []
    for r in all_results:
        dominated = False
        for other in all_results:
            if other is r:
                continue
            if other.dominates(r, maximize):
                dominated = True
                break
        if not dominated:
            keep.append(r)

    # Deterministic ordering: by generation then hash.
    keep_sorted = sorted(
        keep, key=lambda r: (r.generation, r.pipeline_hash, r.evaluation_id)
    )
    # Uniqueness by (pipeline_hash, evaluation_id).
    seen: set[tuple[str, str]] = set()
    out: list[SearchResult] = []
    for r in keep_sorted:
        key = (r.pipeline_hash, r.evaluation_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class _SampledCandidate:
    sample_seq: int
    pipeline: Pipeline
    decisions: tuple[SamplerDecision, ...]
    trace: dict[str, str | int | float | bool]
    source: str
    epsilon_greed: bool
    pipeline_repr: str
    pipeline_hash: str
    pipeline_json: dict[str, JsonValue]


class PGESearch:
    """Multi-objective PGE search with a pluggable selector (default: NSGA-II)."""

    def __init__(
        self,
        *,
        selector: Selector | None = None,
        observers: list[SearchObserver] | None = None,
        population_size: int = 20,
        selection_ratio: float = 0.2,
        learning_factor: float = 0.3,
        epsilon_greed: float = 0.1,
        model_update_capture_level: ModelUpdateCaptureLevel = "compact",
        model_update_summary_level: ModelUpdateSummaryLevel = "basic",
        model_update_top_contexts: int = 20,
        random_state: int | None = None,
    ) -> None:
        if population_size <= 0:
            raise ValueError("population_size must be >= 1.")
        if not (0.0 < selection_ratio <= 1.0):
            raise ValueError("selection_ratio must be in (0, 1].")
        if epsilon_greed < 0.0 or epsilon_greed > 1.0:
            raise ValueError("epsilon_greed must be in [0, 1].")
        if model_update_top_contexts <= 0:
            raise ValueError("model_update_top_contexts must be >= 1.")

        self.selector = selector or NSGAIISelector()
        self.observer = combine_observers(observers)
        self.population_size = int(population_size)
        self.selection_ratio = float(selection_ratio)
        self.k = max(1, int(selection_ratio * population_size))
        # Generation-level learning rate alpha (AutoGOAL PESearch ``learning_factor``).
        self.learning_factor = validate_learning_factor(learning_factor)
        self.epsilon_greed = float(epsilon_greed)
        self.model_update_capture_level = normalize_model_update_capture_level(
            model_update_capture_level
        )
        self.model_update_summary_level = normalize_model_update_summary_level(
            model_update_summary_level
        )
        self.model_update_top_contexts = int(model_update_top_contexts)
        self._rng = Random(random_state)
        self._last_termination_reason: _StopConditionReason | None = None

    @property
    def last_termination_reason(self) -> _StopConditionReason | None:
        """Return termination reason from the latest completed run."""

        return self._last_termination_reason

    @property
    def termination_reason(self) -> _StopConditionReason | None:
        """Backward-compatible alias for latest run termination reason."""

        return self._last_termination_reason

    def run(
        self,
        initial_state: SearchState,
        evaluator: Evaluator,
        *,
        max_generations: int = 100,
        max_evaluations: int | None = None,
        search_timeout_s: float | None = None,
        persistence: EvidenceStore | None = None,
    ) -> list[SearchResult]:
        state = self.run_state(
            initial_state,
            evaluator,
            max_generations=max_generations,
            max_evaluations=max_evaluations,
            search_timeout_s=search_timeout_s,
            persistence=persistence,
        )
        return list(state.archive)

    def run_state(
        self,
        initial_state: SearchState,
        evaluator: Evaluator,
        *,
        max_generations: int = 100,
        max_evaluations: int | None = None,
        search_timeout_s: float | None = None,
        persistence: EvidenceStore | None = None,
    ) -> SearchState:
        if max_generations <= 0:
            raise ValueError("max_generations must be >= 1.")
        if max_evaluations is not None and int(max_evaluations) <= 0:
            raise ValueError("max_evaluations must be >= 1.")
        if search_timeout_s is not None and float(search_timeout_s) <= 0.0:
            raise ValueError("search_timeout_s must be > 0.")

        state = initial_state
        next_evaluation_seq = 1
        next_sample_seq = 1
        completed_evaluations = 0
        run_start_t = perf_counter()
        termination_reason: _StopConditionReason = "max_generations_reached"
        self._last_termination_reason = None
        self.observer.on_run_start(state)

        for gen_num in range(max_generations):
            if bool(getattr(self.observer, "should_stop", False)):
                termination_reason = "stopped"
                break
            if max_evaluations is not None and completed_evaluations >= int(
                max_evaluations
            ):
                termination_reason = "max_evaluations_reached"
                break
            if search_timeout_s is not None and (perf_counter() - run_start_t) >= float(
                search_timeout_s
            ):
                termination_reason = "search_timeout_reached"
                break
            self.observer.on_generation_start(state, gen_num)
            gen_state = GenerationState(number=gen_num)

            # Hyperpriors generation-start hook: propose overlays to effective model.
            if state.hyperpriors_config.enabled:
                generator = state.hyperpriors_generator
                if generator is None:
                    raise RuntimeError(
                        "Invalid Hyperpriors state: hyperpriors.enabled=true but "
                        "SearchState.hyperpriors_generator is None."
                    )
                envelope = generator.propose(state, gen_state, gen_num)
                applied_proposal = apply_generation_proposal(
                    state=state,
                    generator=generator,
                    envelope=envelope,
                    generation=gen_num,
                )
                gen_state.effective_model = (
                    applied_proposal.build_result.effective_model
                )

            sampled, sampling_failures, next_sample_seq, next_evaluation_seq = (
                self._sample_population(
                    state,
                    gen_state,
                    next_sample_seq=next_sample_seq,
                    next_evaluation_seq=next_evaluation_seq,
                )
            )
            for failure in sampling_failures:
                gen_state.record(failure)
                self.observer.on_evaluation_end(failure)
            completed_evaluations += len(sampling_failures)

            if max_evaluations is not None and completed_evaluations >= int(
                max_evaluations
            ):
                results: list[EvaluationResult] = []
                evaluated_evidences: list[PipelineEvidence] = []
                generation_stop_reason: _StopConditionReason | None = (
                    "max_evaluations_reached"
                )
            elif search_timeout_s is not None and (
                perf_counter() - run_start_t
            ) >= float(search_timeout_s):
                results = []
                evaluated_evidences = []
                generation_stop_reason = "search_timeout_reached"
            else:
                (
                    results,
                    evaluated_evidences,
                    next_evaluation_seq,
                    completed_evaluations,
                    generation_stop_reason,
                ) = self._evaluate_population(
                    state,
                    evaluator,
                    sampled,
                    gen_state,
                    next_evaluation_seq=next_evaluation_seq,
                    completed_evaluations=completed_evaluations,
                    max_evaluations=max_evaluations,
                    search_timeout_s=search_timeout_s,
                    run_start_t=run_start_t,
                )

            # Learning/selection uses the objective-only fitness matrix.
            if results:
                fitness_matrix: PopulationFitness = tuple(
                    _as_fitness(r, maximize=state.maximize) for r in results
                )
                selection_k = self._selection_size(len(fitness_matrix))
                selected_indices = (
                    self.selector.select(fitness_matrix, selection_k, state.maximize)
                    if selection_k > 0
                    else []
                )

                # Update base model from the selected elites (one batch per generation).
                generation_updates, generation_summary = self._learn_from_generation(
                    state.base_model,
                    sampled[: len(results)],
                    results,
                    selected_indices,
                    evidences=evaluated_evidences,
                    run_id=state.run_id,
                    generation=gen_num,
                )
                on_model_update_batch = getattr(
                    self.observer, "on_model_update_batch", None
                )
                if (
                    callable(on_model_update_batch)
                    and generation_summary is not None
                    and generation_updates
                ):
                    on_model_update_batch(
                        state,
                        gen_num,
                        generation_updates,
                        generation_summary,
                    )

                # Update archive from successful evaluations only.
                archive_candidates: list[SearchResult] = []
                for cand, res, fit in zip(
                    sampled[: len(results)],
                    results,
                    fitness_matrix,
                    strict=True,
                ):
                    if not isinstance(res, EvaluationSuccess):
                        continue
                    archive_candidates.append(
                        SearchResult(
                            pipeline=cand.pipeline,
                            fitness=fit,
                            generation=gen_num,
                            pipeline_repr=cand.pipeline_repr,
                            pipeline_hash=cand.pipeline_hash,
                            evaluation_id=res.evaluation_id,
                            source=cand.source,
                            sampler_trace=cand.trace,
                        )
                    )

                state = state.with_archive(
                    _update_pareto_archive(
                        state.archive,
                        archive_candidates,
                        maximize=state.maximize,
                    )
                )

            generation = gen_state.finalize()
            state = state.with_generation(generation)
            if persistence is not None:
                persistence.persist(generation)
            self.observer.on_generation_end(generation)
            if bool(getattr(self.observer, "should_stop", False)):
                termination_reason = "stopped"
                break
            if generation_stop_reason is not None:
                termination_reason = generation_stop_reason
                break

        self.observer.on_run_end(state.archive)
        self._last_termination_reason = termination_reason
        return state

    def _sample_population(
        self,
        state: SearchState,
        gen_state: GenerationState,
        *,
        next_sample_seq: int,
        next_evaluation_seq: int,
    ) -> tuple[list[_SampledCandidate], list[PipelineEvidence], int, int]:
        candidates: list[_SampledCandidate] = []
        failures: list[PipelineEvidence] = []

        # "Blank" model for epsilon-greedy exploration: no learned weights.
        blank_model = ProbabilityModel(eps=float(state.base_model.eps))

        for population_index in range(1, self.population_size + 1):
            sample_seq = int(next_sample_seq)
            next_sample_seq += 1
            use_eps = self._rng.random() < self.epsilon_greed
            hyperpriors_active = state.hyperpriors_config.enabled

            if use_eps:
                sampler_model = blank_model
            elif hyperpriors_active and gen_state.effective_model is not None:
                sampler_model = gen_state.effective_model
            else:
                sampler_model = state.base_model

            sampled_source = (
                "hyperpriors_effective" if hyperpriors_active else "base_no_hyperpriors"
            )

            sampler = ModelSampler(
                model=sampler_model, random_state=self._rng.getrandbits(32)
            )
            replay = ReplaySampler(sampler)
            try:
                pipeline, trace = sample_pipeline_from_prefix_graph(state.graph, replay)
                rep, phash, pjson = pipeline_snapshot(pipeline)
            except Exception as exc:
                failure = _build_sampling_failure_evidence(
                    run_id=state.run_id,
                    generation=gen_state.number,
                    source=sampled_source,
                    sampler_trace=replay.to_trace(),
                    epsilon_greed=use_eps,
                    evaluation_seq=next_evaluation_seq,
                    error=exc,
                )
                on_pipeline_sampled = getattr(
                    self.observer, "on_pipeline_sampled", None
                )
                if callable(on_pipeline_sampled):
                    call_pipeline_sampled(
                        on_pipeline_sampled,
                        state=state,
                        pipeline_repr=failure.pipeline_repr,
                        source=sampled_source,
                        pipeline_hash=failure.pipeline_hash,
                        pipeline_json=failure.pipeline_json,
                        sample_seq=sample_seq,
                    )
                on_evaluation_start = getattr(
                    self.observer, "on_evaluation_start", None
                )
                if callable(on_evaluation_start):
                    call_evaluation_start(
                        on_evaluation_start,
                        state=state,
                        generation=gen_state.number,
                        pipeline_hash=failure.pipeline_hash,
                        source=sampled_source,
                        index=population_index,
                        total=self.population_size,
                        evaluation_seq=next_evaluation_seq,
                        sample_seq=sample_seq,
                    )
                failures.append(failure)
                next_evaluation_seq += 1
                continue
            on_pipeline_sampled = getattr(self.observer, "on_pipeline_sampled", None)
            if callable(on_pipeline_sampled):
                call_pipeline_sampled(
                    on_pipeline_sampled,
                    state=state,
                    pipeline_repr=rep,
                    source=sampled_source,
                    pipeline_hash=phash,
                    pipeline_json=pjson,
                    sample_seq=sample_seq,
                )

            candidates.append(
                _SampledCandidate(
                    sample_seq=sample_seq,
                    pipeline=pipeline,
                    decisions=sampler.decisions,
                    trace=trace,
                    source=sampled_source,
                    epsilon_greed=use_eps,
                    pipeline_repr=rep,
                    pipeline_hash=phash,
                    pipeline_json=pjson,
                )
            )

        return candidates, failures, next_sample_seq, next_evaluation_seq

    def _evaluate_population(
        self,
        state: SearchState,
        evaluator: Evaluator,
        candidates: list[_SampledCandidate],
        gen_state: GenerationState,
        *,
        next_evaluation_seq: int,
        completed_evaluations: int,
        max_evaluations: int | None,
        search_timeout_s: float | None,
        run_start_t: float,
    ) -> tuple[
        list[EvaluationResult],
        list[PipelineEvidence],
        int,
        int,
        _StopConditionReason | None,
    ]:
        results: list[EvaluationResult] = []
        evidences: list[PipelineEvidence] = []

        objective_names = [spec.name for spec in state.objectives]
        observable_names = [spec.name for spec in state.observables]

        for idx, cand in enumerate(candidates, start=1):
            if max_evaluations is not None and completed_evaluations >= int(
                max_evaluations
            ):
                return (
                    results,
                    evidences,
                    next_evaluation_seq,
                    completed_evaluations,
                    "max_evaluations_reached",
                )
            if search_timeout_s is not None and (perf_counter() - run_start_t) >= float(
                search_timeout_s
            ):
                return (
                    results,
                    evidences,
                    next_evaluation_seq,
                    completed_evaluations,
                    "search_timeout_reached",
                )

            evaluation_seq = int(next_evaluation_seq)
            next_evaluation_seq += 1
            on_evaluation_start = getattr(self.observer, "on_evaluation_start", None)
            if callable(on_evaluation_start):
                call_evaluation_start(
                    on_evaluation_start,
                    state=state,
                    generation=gen_state.number,
                    pipeline_hash=cand.pipeline_hash,
                    source=cand.source,
                    index=idx,
                    total=len(candidates),
                    evaluation_seq=evaluation_seq,
                    sample_seq=cand.sample_seq,
                )
            res = evaluator.evaluate(
                cand.pipeline,
                state.data_ref,
                objectives=objective_names,
                observables=observable_names if observable_names else None,
                evaluation_seq=evaluation_seq,
            )
            results.append(res)
            completed_evaluations += 1

            # Evidence record.
            evidence = _build_evidence(
                run_id=state.run_id,
                generation=gen_state.number,
                pipeline_repr=cand.pipeline_repr,
                pipeline_json=cand.pipeline_json,
                pipeline_hash=cand.pipeline_hash,
                source=cand.source,
                sampler_trace=cand.trace,
                result=res,
                epsilon_greed=cand.epsilon_greed,
                evaluation_seq=evaluation_seq,
            )
            gen_state.record(evidence)
            evidences.append(evidence)
            self.observer.on_evaluation_end(evidence)

            if max_evaluations is not None and completed_evaluations >= int(
                max_evaluations
            ):
                return (
                    results,
                    evidences,
                    next_evaluation_seq,
                    completed_evaluations,
                    "max_evaluations_reached",
                )
            if search_timeout_s is not None and (perf_counter() - run_start_t) >= float(
                search_timeout_s
            ):
                return (
                    results,
                    evidences,
                    next_evaluation_seq,
                    completed_evaluations,
                    "search_timeout_reached",
                )

        return results, evidences, next_evaluation_seq, completed_evaluations, None

    def _selection_size(self, evaluated: int) -> int:
        """Number of elites among ``evaluated`` pipelines of one generation.

        A full population selects ``k``. A smaller one (sampling failures, or a
        generation cut short by a stop condition) selects the same fraction of what was
        evaluated, ``int(selection_ratio * evaluated)`` as in AutoGOAL, which may be 0:
        otherwise a handful of surviving pipelines would all become elites.
        """

        if evaluated >= self.population_size:
            return self.k
        return min(self.k, int(self.selection_ratio * evaluated))

    def _learn_from_generation(
        self,
        base_model: ProbabilityModel,
        candidates: list[_SampledCandidate],
        results: list[EvaluationResult],
        selected: list[int],
        *,
        evidences: list[PipelineEvidence],
        run_id: str,
        generation: int,
    ) -> tuple[list[ModelUpdateRecord], ModelDriftSummary | None]:
        """Pool the selected, successful pipelines and update the Base model once.

        See ``hypergoal.optimization.search.learning`` for the update rule.
        """

        if len(evidences) != len(results) or len(candidates) != len(results):
            raise ValueError(
                "candidates/evidences/results length mismatch in learning path "
                f"(candidates={len(candidates)}, evidences={len(evidences)}, "
                f"results={len(results)})."
            )
        elite_indices = sorted(
            {
                int(idx)
                for idx in selected
                if not isinstance(results[int(idx)], EvaluationFailure)
            }
        )
        if not elite_indices:
            return [], None
        sources = {candidates[idx].source for idx in elite_indices}
        if len(sources) != 1:
            raise ValueError(
                "Elites of one generation must share a sampling source "
                f"(got {sorted(sources)})."
            )
        source = sources.pop()

        elites = [
            EliteSample(
                evaluation_id=evidences[idx].evaluation_id,
                evaluation_seq=evidences[idx].evaluation_seq,
                pipeline_hash=evidences[idx].pipeline_hash,
                step_names=tuple(
                    step.__class__.__name__ for step in candidates[idx].pipeline.steps
                ),
                decisions=candidates[idx].decisions,
            )
            for idx in elite_indices
        ]
        batch = pool_elites(elites)
        ensure_targets(base_model, batch)

        capture = self.model_update_capture_level != "off"
        option_labels: dict[tuple[str, int], str] = {}
        if capture:
            for idx in elite_indices:
                trace_labels = _extract_categorical_trace_option_labels(
                    candidates[idx].trace
                )
                for key, labels in trace_labels.items():
                    if labels:
                        option_labels.setdefault(key, labels[0])
        events = (
            generation_update_events(batch, elites, option_labels=option_labels)
            if capture
            else []
        )
        before_states = [capture_update_state(base_model, ev.event) for ev in events]

        apply_generation_update(base_model, batch, alpha=self.learning_factor)

        updates = [
            build_model_update_record(
                run_id=run_id,
                generation=generation,
                source=source,
                reward=1.0,
                event=ev.event,
                mode=self.model_update_capture_level,
                before=before,
                after=capture_update_state(base_model, ev.event),
                contributors=ev.contributors,
                n_observations=ev.n_observations,
            )
            for ev, before in zip(events, before_states, strict=True)
        ]
        if self.model_update_capture_level == "off" or not updates:
            return [], None
        top_targets = int(self.model_update_top_contexts)
        if self.model_update_summary_level == "basic":
            top_targets = min(top_targets, 3)
        if self.model_update_summary_level == "off":
            top_targets = 1
        summary = summarize_generation_updates(
            run_id=run_id,
            generation=generation,
            updates=updates,
            top_targets=top_targets,
            parameter_counts=base_model.distribution_counts(),
        )
        return updates, summary


def _build_evidence(
    *,
    run_id: str,
    generation: int,
    pipeline_repr: str,
    pipeline_json: dict[str, JsonValue],
    pipeline_hash: str,
    source: str,
    sampler_trace: dict[str, str | int | float | bool],
    result: EvaluationResult,
    epsilon_greed: bool,
    evaluation_seq: int,
) -> PipelineEvidence:
    evaluation_id = getattr(result, "evaluation_id", None)
    if not isinstance(evaluation_id, str) or not evaluation_id:
        # Fallback for non-upgraded evaluators: generate a deterministic ID per record.
        evaluation_id = uuid.uuid4().hex

    if isinstance(result, EvaluationSuccess):
        observations: dict[str, float | int | str | bool | None] = {
            "training_time_ms": float(result.training_time_ms),
            "inference_time_ms": float(result.inference_time_ms),
        }
        if result.peak_memory_bytes is not None:
            observations["peak_memory_bytes"] = int(result.peak_memory_bytes)
        for k, v in result.observables.items():
            observations[str(k)] = float(v)

        return PipelineEvidence(
            run_id=run_id,
            evaluation_id=evaluation_id,
            generation=generation,
            evaluation_seq=evaluation_seq,
            pipeline_repr=pipeline_repr,
            pipeline_json=pipeline_json,  # validated by evidence serialization
            pipeline_hash=pipeline_hash,
            source=source,
            sampler_trace=sampler_trace,
            status="SUCCESS",
            fitness=tuple(float(x) for x in result.fitness),
            observations={
                k: v
                for k, v in observations.items()
                if v is None or isinstance(v, (str, int, float, bool))
            },
            custom={"epsilon_greed": bool(epsilon_greed)},
        )

    # Failure path.
    assert isinstance(result, EvaluationFailure)
    return PipelineEvidence(
        run_id=run_id,
        evaluation_id=evaluation_id,
        generation=generation,
        evaluation_seq=evaluation_seq,
        pipeline_repr=pipeline_repr,
        pipeline_json=pipeline_json,  # validated by evidence serialization
        pipeline_hash=pipeline_hash,
        source=source,
        sampler_trace=sampler_trace,
        status=_execution_status_to_str(result.status),
        fitness=None,
        observations={
            "partial_time_ms": (
                float(result.partial_time_ms)
                if result.partial_time_ms is not None
                else None
            )
        },
        error_type=_execution_status_to_str(result.status),
        error_message=result.error_message,
        error_traceback=result.error_details,
        custom={
            "epsilon_greed": bool(epsilon_greed),
            **raising_step_custom_fields(result.raising_step),
        },
    )


def _build_sampling_failure_evidence(
    *,
    run_id: str,
    generation: int,
    source: str,
    sampler_trace: dict[str, str | int | float | bool],
    epsilon_greed: bool,
    evaluation_seq: int,
    error: Exception,
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id=run_id,
        evaluation_id=uuid.uuid4().hex,
        generation=generation,
        evaluation_seq=evaluation_seq,
        pipeline_repr="<sampling-failed>",
        pipeline_json={"algorithms": []},
        pipeline_hash=f"sampling-failure-{uuid.uuid4().hex}",
        source=source,
        sampler_trace=sampler_trace,
        status="REJECTED",
        fitness=None,
        observations={},
        error_type=error.__class__.__name__,
        error_message=str(error),
        error_traceback="".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
        custom={
            "epsilon_greed": bool(epsilon_greed),
            "failure_stage": "sampling",
            # No pipeline step ran: recorded, but no step to attribute the failure to.
            **raising_step_custom_fields(None),
        },
    )
