from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from time import sleep

import pytest

from hypergoal.api.runtime.search_session import SearchSession
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import build_prefix_graph
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.evidence.raising import raising_attribution
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search import pge as pge_module
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationFailure,
    EvaluationIOConfig,
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
    IsolatedEvaluator,
)
from hypergoal.runtime.evaluation.executor import ExecutionStatus, ProcessExecutor
from hypergoal.types import MatrixContinuousDense, VectorContinuous, VectorDiscrete


class Mid(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class Out(AlgorithmBase):
    def run(self, v: VectorContinuous) -> VectorDiscrete:
        _ = v
        return [0]


class Direct(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorDiscrete:
        _ = X
        return [0]


@dataclass(frozen=True, slots=True)
class _DummyRef(DataSourceRef):
    def load(self) -> object:
        raise RuntimeError("Dummy evaluator never loads data.")


class _DummyEvaluator(Evaluator):
    def evaluate(
        self,
        pipeline: Pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = data, objectives, observables, evaluation_seq
        steps = len(pipeline.steps)
        # Multi-objective example: (accuracy=maximize) and (latency=minimize)
        # creates a tradeoff between longer and shorter pipelines.
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(float(steps), float(steps)),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


@dataclass(slots=True)
class _AlternatingFailureEvaluator(Evaluator):
    fail_every: int = 2
    calls: int = 0

    def evaluate(
        self,
        pipeline: Pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = pipeline, data, objectives, observables, evaluation_seq
        self.calls += 1
        if self.calls % self.fail_every == 0:
            return EvaluationFailure(
                evaluation_id=uuid.uuid4().hex,
                status=ExecutionStatus.ERROR,
                error_message="boom",
            )
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(1.0, 1.0),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


@dataclass(slots=True)
class _SlowEvaluator(Evaluator):
    delay_s: float

    def evaluate(
        self,
        pipeline: Pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = pipeline, data, objectives, observables, evaluation_seq
        sleep(self.delay_s)
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(1.0, 1.0),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def _artifacts_root(run_id: str) -> Path:
    return Path("/tmp/hypergoal-tests/search/test_pge_search") / run_id


def _artifact_worker(
    pipeline: Pipeline,
    data_ref: DataSourceRef,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: object,
    evaluation_id: str,
    scratch_dir: str,
    artifacts_dir: str | None,
) -> EvaluationSuccess:
    _ = (
        pipeline,
        data_ref,
        objectives,
        observables,
        metric_modules,
        config,
        scratch_dir,
    )
    if artifacts_dir is None:
        raise AssertionError("artifacts_dir must be configured.")
    artifact_dir = Path(artifacts_dir)
    (artifact_dir / "artifact.txt").write_text(
        f"evaluation_id={evaluation_id}\n",
        encoding="utf-8",
    )
    return EvaluationSuccess(
        evaluation_id=evaluation_id,
        fitness=(1.0, 1.0),
        observables={},
        training_time_ms=0.0,
        inference_time_ms=0.0,
        peak_memory_bytes=None,
    )


@dataclass(slots=True)
class _StopAfterGenerationObserver:
    stop: bool = False

    @property
    def should_stop(self) -> bool:
        return self.stop

    def on_run_start(self, state: object) -> None:
        _ = state

    def on_generation_start(self, state: object, generation: int) -> None:
        _ = state, generation

    def on_pipeline_sampled(
        self, state: object, pipeline_repr: str, source: str
    ) -> None:
        _ = state, pipeline_repr, source

    def on_evaluation_end(self, evidence) -> None:  # noqa: ANN001
        _ = evidence

    def on_generation_end(self, generation) -> None:  # noqa: ANN001
        _ = generation
        self.stop = True

    def on_run_end(self, results) -> None:  # noqa: ANN001
        _ = results


@dataclass(slots=True)
class _SampleSeqObserver:
    sampled_sample_seq: list[int]
    evaluation_start_sample_seq: list[int]
    evaluation_start_evaluation_seq: list[int]

    @property
    def should_stop(self) -> bool:
        return False

    def on_run_start(self, state: object) -> None:
        _ = state

    def on_generation_start(self, state: object, generation: int) -> None:
        _ = state, generation

    def on_pipeline_sampled(
        self,
        state: object,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, object] | None = None,
        sample_seq: int | None = None,
    ) -> None:
        _ = state, pipeline_repr, source, pipeline_hash, pipeline_json
        if sample_seq is not None:
            self.sampled_sample_seq.append(int(sample_seq))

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
        _ = state, generation, pipeline_hash, source, index, total
        self.evaluation_start_evaluation_seq.append(int(evaluation_seq))
        if sample_seq is not None:
            self.evaluation_start_sample_seq.append(int(sample_seq))

    def on_evaluation_end(self, evidence) -> None:  # noqa: ANN001
        _ = evidence

    def on_generation_end(self, generation) -> None:  # noqa: ANN001
        _ = generation

    def on_run_end(self, results) -> None:  # noqa: ANN001
        _ = results


def test_pge_search_persists_evidence_and_learns_structure_weights(tmp_path) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )

    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )

    model = ProbabilityModel()
    # Force a deterministic first-step choice so the structure updates are predictable.
    model.update_pipe_node_weight("Direct", step=999.0)
    state = SearchState(
        run_id="test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=tuple(spec.maximize for spec in objectives),
        base_model=model,
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("test"),
    )

    store = EvidenceStore(tmp_path / "evidence")
    search = PGESearch(
        population_size=1,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )
    final_state = search.run_state(
        state, _DummyEvaluator(), max_generations=1, persistence=store
    )

    # Evidence persisted.
    gen0 = store.load(0)
    assert gen0 is not None
    assert len(gen0.evidence) == 1
    assert gen0.evidence[0].run_id == "test"
    assert gen0.evidence[0].generation == 0
    assert gen0.evidence[0].evaluation_seq == 1

    # Learning updated the base model for the sampled pipeline structure.
    assert final_state.base_model.ensure_pipe_node_weight("Direct") == 1001.0
    assert (
        final_state.base_model.ensure_pipe_transition_delta("__START__", "Direct")
        == 2.0
    )
    assert (
        final_state.base_model.ensure_pipe_transition_delta("Direct", "__END__") == 2.0
    )


def test_pge_search_honors_stop_requested_after_generation(tmp_path) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="stop-test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("stop-test"),
    )

    observer = _StopAfterGenerationObserver()
    search = PGESearch(
        population_size=1,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
        observers=[observer],
    )
    final_state = search.run_state(state, _DummyEvaluator(), max_generations=5)
    assert len(final_state.generations) == 1


def test_pge_search_assigns_monotonic_evaluation_seq(tmp_path) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="seq-test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("seq-test"),
    )
    store = EvidenceStore(tmp_path / "evidence")
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )
    final_state = search.run_state(
        state, _DummyEvaluator(), max_generations=2, persistence=store
    )
    assert len(final_state.generations) == 2

    seq_values = [
        evidence.evaluation_seq
        for generation in final_state.generations
        for evidence in generation.evidence
    ]
    assert seq_values == [1, 2, 3, 4]


def test_pge_search_uses_evaluation_seq_for_artifact_dir_names(tmp_path: Path) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    run_root = tmp_path / "seq-artifacts"
    state = SearchState(
        run_id="seq-artifacts",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=run_root / "artifacts",
    )
    store = EvidenceStore(run_root / "evidence")
    evaluator = IsolatedEvaluator(
        _artifact_worker,
        config=object(),
        executor=ProcessExecutor(),
        timeout_s=5.0,
        io=EvaluationIOConfig(
            artifacts_root=run_root / "artifacts",
            scratch_root=run_root / "scratch",
        ),
    )
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )

    final_state = search.run_state(
        state,
        evaluator,
        max_generations=1,
        persistence=store,
    )

    assert len(final_state.generations) == 1
    artifact_dirs = sorted(
        path.name for path in (run_root / "artifacts").glob("eval-*")
    )
    assert artifact_dirs == ["eval-1", "eval-2"]
    for dirname in artifact_dirs:
        assert (run_root / "artifacts" / dirname / "artifact.txt").exists()


def test_pge_search_assigns_monotonic_sample_seq_and_preserves_mapping() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="sample-seq",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("sample-seq"),
    )

    observer = _SampleSeqObserver(
        sampled_sample_seq=[],
        evaluation_start_sample_seq=[],
        evaluation_start_evaluation_seq=[],
    )
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
        observers=[observer],
    )

    search.run_state(state, _DummyEvaluator(), max_generations=2)

    assert observer.sampled_sample_seq == [1, 2, 3, 4]
    assert observer.evaluation_start_evaluation_seq == [1, 2, 3, 4]
    assert observer.evaluation_start_sample_seq == [1, 2, 3, 4]


def test_pge_search_sampling_exception_records_rejected_evidence_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="sampling-failure",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("sampling-failure"),
    )
    store = EvidenceStore(tmp_path / "evidence")
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )

    original_sample_pipeline = pge_module.sample_pipeline_from_prefix_graph
    calls = 0

    def _failing_sample_pipeline(*args, **kwargs):  # noqa: ANN002, ANN003
        nonlocal calls
        calls += 1
        pipeline, trace = original_sample_pipeline(*args, **kwargs)
        if calls == 1:
            raise TypeError("synthetic sampling failure")
        return pipeline, trace

    monkeypatch.setattr(
        pge_module,
        "sample_pipeline_from_prefix_graph",
        _failing_sample_pipeline,
    )

    final_state = search.run_state(
        state, _DummyEvaluator(), max_generations=1, persistence=store
    )

    assert len(final_state.generations) == 1
    generation = final_state.generations[0]
    assert len(generation.evidence) == 2
    assert len(generation.failed) == 1
    assert len(generation.successful) == 1

    failed = generation.failed[0]
    assert failed.status == "REJECTED"
    assert failed.error_type == "TypeError"
    assert failed.error_message == "synthetic sampling failure"
    assert failed.custom["failure_stage"] == "sampling"
    assert raising_attribution(failed) == "unknown"
    assert failed.evaluation_seq == 1

    successful = generation.successful[0]
    assert successful.evaluation_seq == 2
    assert len(final_state.archive) == 1

    persisted = store.load(0)
    assert persisted is not None
    assert len(persisted.failed) == 1
    assert len(persisted.successful) == 1


def test_pge_search_sampling_exception_counts_in_runtime_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    run_root = tmp_path / "run"
    artifacts_root = run_root / "artifacts"
    session = SearchSession.start(
        run_id="sampling-failure-artifacts",
        run_root=run_root,
        artifacts_root=artifacts_root,
        mode="jsonl",
        level="INFO",
        max_generations=1,
    )
    session.set_population_size(2)
    state = SearchState(
        run_id="sampling-failure-artifacts",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("sampling-failure-artifacts"),
    )
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
        observers=[session.observer],
    )

    original_sample_pipeline = pge_module.sample_pipeline_from_prefix_graph
    calls = 0

    def _failing_sample_pipeline(*args, **kwargs):  # noqa: ANN002, ANN003
        nonlocal calls
        calls += 1
        pipeline, trace = original_sample_pipeline(*args, **kwargs)
        if calls == 1:
            raise TypeError("synthetic sampling failure")
        return pipeline, trace

    monkeypatch.setattr(
        pge_module,
        "sample_pipeline_from_prefix_graph",
        _failing_sample_pipeline,
    )

    try:
        final_state = search.run_state(state, _DummyEvaluator(), max_generations=1)
        session.finalize_run(
            results=final_state.archive,
            generation=0,
            termination_reason=search.last_termination_reason
            or "max_generations_reached",
        )
    finally:
        session.close()

    errors = [
        json.loads(line)
        for line in (artifacts_root / "errors.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(
        row["event_type"] == "error" and row.get("error_category") == "REJECTED"
        for row in errors
    )
    assert not any(
        row["event_type"] == "error"
        and row.get("error_category") == "SAMPLING_CORRELATION_ERROR"
        for row in errors
    )

    events = [
        json.loads(line)
        for line in (artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    rejected_end = next(
        row
        for row in events
        if row["event_type"] == "evaluation_end" and row["status"] == "REJECTED"
    )
    assert rejected_end["payload"]["custom"]["failure_stage"] == "sampling"

    best = json.loads((artifacts_root / "best_candidates.json").read_text("utf-8"))
    assert best["success_count"] == 1
    assert best["error_count"] == 1


def test_pge_search_keeps_sampled_rows_when_eval_budget_stops_generation() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="sampled-only",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("sampled-only"),
    )

    observer = _SampleSeqObserver(
        sampled_sample_seq=[],
        evaluation_start_sample_seq=[],
        evaluation_start_evaluation_seq=[],
    )
    search = PGESearch(
        population_size=3,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
        observers=[observer],
    )

    search.run_state(state, _DummyEvaluator(), max_generations=1, max_evaluations=1)

    assert observer.sampled_sample_seq == [1, 2, 3]
    assert observer.evaluation_start_evaluation_seq == [1]
    assert observer.evaluation_start_sample_seq == [1]


def test_pge_search_pipeline_sampled_supports_extended_hash_signature() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="hash-hook",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("hash-hook"),
    )

    @dataclass(slots=True)
    class _HashObserver:
        sampled_hashes: list[str]
        sampled_json: list[dict[str, object]]

        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self,
            state: object,
            pipeline_repr: str,
            source: str,
            pipeline_hash: str | None = None,
            pipeline_json: dict[str, object] | None = None,
        ) -> None:
            _ = state, pipeline_repr, source
            if pipeline_hash is not None:
                self.sampled_hashes.append(pipeline_hash)
            if isinstance(pipeline_json, dict):
                self.sampled_json.append(pipeline_json)

        def on_evaluation_end(self, evidence) -> None:  # noqa: ANN001
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    observer = _HashObserver(sampled_hashes=[], sampled_json=[])
    search = PGESearch(
        population_size=1,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
        observers=[observer],
    )
    search.run_state(state, _DummyEvaluator(), max_generations=1)
    assert observer.sampled_hashes
    assert observer.sampled_json


def test_pge_search_max_evaluations_counts_success_and_failure(tmp_path) -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="max-evals",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("max-evals"),
    )
    store = EvidenceStore(tmp_path / "evidence")
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )
    final_state = search.run_state(
        state,
        _AlternatingFailureEvaluator(fail_every=2),
        max_generations=5,
        max_evaluations=3,
        persistence=store,
    )

    evidence = [e for gen in final_state.generations for e in gen.evidence]
    assert len(evidence) == 3
    assert len([row for row in evidence if row.is_success]) == 2
    assert len([row for row in evidence if not row.is_success]) == 1
    assert search.last_termination_reason == "max_evaluations_reached"


def test_pge_search_timeout_is_run_level_and_checkpoint_scoped() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="timeout",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("timeout"),
    )
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )
    final_state = search.run_state(
        state,
        _SlowEvaluator(delay_s=0.03),
        max_generations=5,
        search_timeout_s=0.2,
    )

    evidence = [e for gen in final_state.generations for e in gen.evidence]
    assert len(evidence) >= 1
    assert search.last_termination_reason == "search_timeout_reached"


def test_pge_search_stop_precedence_prefers_eval_budget_over_timeout() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="precedence",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("precedence"),
    )
    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )
    _ = search.run_state(
        state,
        _SlowEvaluator(delay_s=0.06),
        max_generations=5,
        max_evaluations=1,
        search_timeout_s=0.05,
    )
    assert search.last_termination_reason == "max_evaluations_reached"


def test_pge_search_emits_model_update_batch_summary() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="updates",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("updates"),
    )

    @dataclass(slots=True)
    class _ModelObserver:
        summaries: list[object]
        updates_total: int = 0

        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self,
            state: object,
            pipeline_repr: str,
            source: str,
            pipeline_hash: str | None = None,
        ) -> None:
            _ = state, pipeline_repr, source, pipeline_hash

        def on_evaluation_end(self, evidence) -> None:  # noqa: ANN001
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_model_update_batch(  # noqa: ANN001
            self,
            state: object,
            generation: int,
            updates: list[object],
            summary: object,
        ) -> None:
            _ = state, generation
            self.summaries.append(summary)
            self.updates_total += len(updates)

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    observer = _ModelObserver(summaries=[])
    search = PGESearch(
        population_size=1,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        model_update_capture_level="compact",
        random_state=0,
        observers=[observer],
    )
    search.run_state(state, _DummyEvaluator(), max_generations=1)

    assert observer.summaries
    first_summary = observer.summaries[0]
    assert getattr(first_summary, "updates_total") >= 1
    assert getattr(first_summary, "parameter_counts")["pipe_transition"] >= 1
    assert observer.updates_total >= 1


def test_pge_search_model_updates_off_does_not_emit_batch() -> None:
    graph = build_prefix_graph(
        algorithms=[Mid, Out, Direct],
        input_types=[MatrixContinuousDense],
        output_type=VectorDiscrete,
        include_target=False,
    )
    objectives = (
        MetricSpec(name="acc", module="x", maximize=True, signature={}),
        MetricSpec(name="lat", module="x", maximize=False, signature={}),
    )
    state = SearchState(
        run_id="updates-off",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True, False),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("updates-off"),
    )

    @dataclass(slots=True)
    class _ModelObserver:
        calls: int = 0

        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self,
            state: object,
            pipeline_repr: str,
            source: str,
            pipeline_hash: str | None = None,
        ) -> None:
            _ = state, pipeline_repr, source, pipeline_hash

        def on_evaluation_end(self, evidence) -> None:  # noqa: ANN001
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_model_update_batch(  # noqa: ANN001
            self,
            state: object,
            generation: int,
            updates: list[object],
            summary: object,
        ) -> None:
            _ = state, generation, updates, summary
            self.calls += 1

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    observer = _ModelObserver()
    search = PGESearch(
        population_size=1,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        learning_factor=1.0,
        model_update_capture_level="off",
        random_state=0,
        observers=[observer],
    )
    search.run_state(state, _DummyEvaluator(), max_generations=1)

    assert observer.calls == 0
