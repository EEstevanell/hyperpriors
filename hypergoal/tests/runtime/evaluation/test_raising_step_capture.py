"""Raising-step capture: pipeline record, executors, evaluators, marker and evidence encoding.

Algorithms are defined at module level so `ProcessExecutor` workers can unpickle them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
import gc
import logging
import os
from pathlib import Path
import time
from typing import cast
import weakref

import pytest

from hypergoal.core.algorithms import Algorithm, AlgorithmBase
from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
from hypergoal.core.pipeline import Pipeline, RaisingStep, raising_step_of
from hypergoal.optimization.evidence import (
    RAISING_ALGORITHM_KEY,
    RAISING_STEP_INDEX_KEY,
    RAISING_STEP_KEY,
    JsonScalar,
    JsonValue,
    PipelineEvidence,
    pipeline_evidence_from_dict,
    pipeline_evidence_to_dict,
    raising_attribution,
)
from hypergoal.optimization.search.pge import _build_evidence
from hypergoal.runtime.evaluation import (
    CrossValidationEvaluator,
    EvaluationFailure,
    EvaluationSuccess,
    ExecutionResult,
    ExecutionStatus,
    HoldoutEvaluator,
    InlineExecutor,
    ProcessExecutor,
)
from hypergoal.runtime.evaluation import step_marker as step_marker_module
from hypergoal.runtime.evaluation.evaluator import _convert_execution_to_evaluation
from hypergoal.runtime.evaluation.step_marker import (
    RunningStepMarker,
    read_running_step,
    run_with_step_marker,
)
from hypergoal.types import (
    MatrixContinuousDense,
    Target,
    VectorCategorical,
    VectorDiscrete,
)

_ROOTS: dict[type, object] = {MatrixContinuousDense: [[1.0], [2.0]]}


class _SealedError(RuntimeError):
    """Exception type that rejects every attribute assignment."""

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} rejects attribute {name!r}.")


class _OpaqueError(RuntimeError):
    """Exception type whose attribute lookup fails with a non-AttributeError."""

    def __getattribute__(self, name: str) -> object:
        if name == "_hypergoal_raising_step":
            raise RuntimeError("opaque")
        return super().__getattribute__(name)


class Passthrough(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
        return X


class Raises(AlgorithmBase):
    def __init__(self) -> None:
        self.raised = ValueError("step failed")

    def run(self, X: MatrixContinuousDense) -> VectorCategorical:
        _ = X
        raise self.raised


class RaisesSealed(AlgorithmBase):
    def __init__(self) -> None:
        self.raised = _SealedError("sealed")

    def run(self, X: MatrixContinuousDense) -> VectorCategorical:
        _ = X
        raise self.raised


class Inner(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
        _ = X
        raise MemoryError("synthetic allocation failure")


class Outer(AlgorithmBase):
    """Step holding a nested algorithm, as a preprocessing step holds its vectorizer."""

    def __init__(self) -> None:
        self._inner = Inner()

    def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
        return self._inner.run(X=X)


class NeedsTarget(AlgorithmBase):
    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = (X, y)
        return [0]


class ConstantClassifier(AlgorithmBase):
    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = y
        return [0] * len(cast(Sequence[object], X))


class Sleeper(AlgorithmBase):
    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = (X, y)
        time.sleep(300.0)
        return []


class Exiter(AlgorithmBase):
    """Terminates the worker without a result, as a native crash does."""

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = (X, y)
        os._exit(3)


class WrongTypeClassifier(AlgorithmBase):
    """Succeeds, but its output cannot be bound to the accuracy metric."""

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorDiscrete:
        _ = y
        return [0] * len(cast(Sequence[object], X))


def _run_steps(steps: list[Algorithm]) -> dict[type, object]:
    return Pipeline(steps).run(root_values=_ROOTS)


def _classification_data() -> ArrowDataSource:
    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=MatrixContinuousDense),
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
        }
    )
    return ArrowDataSource.from_dict(
        {"input": [[float(i)] for i in range(10)], "target": [0] * 8 + [1] * 2},
        schema=schema,
    )


# --- Pipeline.run -------------------------------------------------------------------------


def test_top_level_raise_is_recorded_and_propagates_unchanged() -> None:
    raiser = Raises()
    with pytest.raises(ValueError) as exc_info:
        Pipeline([Passthrough(), raiser]).run(root_values=_ROOTS)

    exc = exc_info.value
    assert exc is raiser.raised
    assert type(exc) is ValueError
    assert str(exc) == "step failed"
    assert exc.__cause__ is None
    assert exc.__context__ is None
    assert raising_step_of(exc) == RaisingStep(
        index=1, step="Raises", algorithm="Raises"
    )


def test_nested_component_raise_names_innermost_algorithm() -> None:
    with pytest.raises(MemoryError) as exc_info:
        Pipeline([Outer()]).run(root_values=_ROOTS)

    assert raising_step_of(exc_info.value) == RaisingStep(
        index=0, step="Outer", algorithm="Inner"
    )


class _Intermediate(list[list[float]]):
    """Weak-referenceable step output."""


class ProducesIntermediate(AlgorithmBase):
    def __init__(self) -> None:
        self.outputs: list[weakref.ref[_Intermediate]] = []

    def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
        output = _Intermediate(cast(list[list[float]], X))
        self.outputs.append(weakref.ref(output))
        return output


class RaisesFresh(AlgorithmBase):
    """Raises a new exception on each run, so the algorithm holds no traceback."""

    def run(self, X: MatrixContinuousDense) -> VectorCategorical:
        _ = X
        raise ValueError("step failed")


def test_recording_the_raising_step_keeps_no_intermediate_values_alive() -> None:
    producer = ProducesIntermediate()
    gc.disable()
    try:
        try:
            Pipeline([producer, RaisesFresh()]).run(root_values=_ROOTS)
        except ValueError as exc:
            assert raising_step_of(exc) is not None
        # Without a reference cycle, the value store is freed without a cyclic collection.
        assert producer.outputs[0]() is None
    finally:
        gc.enable()


def test_input_resolution_error_has_no_raising_step() -> None:
    with pytest.raises(
        TypeError, match="Cannot find compatible input value"
    ) as exc_info:
        Pipeline([NeedsTarget()]).run(root_values=_ROOTS)

    assert raising_step_of(exc_info.value) is None


def test_exception_rejecting_attributes_is_reraised_unchanged() -> None:
    raiser = RaisesSealed()
    with pytest.raises(_SealedError) as exc_info:
        Pipeline([raiser]).run(root_values=_ROOTS)

    exc = exc_info.value
    assert exc is raiser.raised
    assert exc.__cause__ is None
    assert exc.__context__ is None
    assert raising_step_of(exc) is None


def test_raising_step_of_tolerates_failing_attribute_lookup() -> None:
    assert raising_step_of(_OpaqueError("opaque")) is None


def test_on_step_start_sees_each_step_before_it_runs() -> None:
    seen: list[tuple[int, str]] = []
    Pipeline([Passthrough(), Passthrough()]).run(
        root_values=_ROOTS,
        on_step_start=lambda index, step: seen.append((index, type(step).__name__)),
    )

    assert seen == [(0, "Passthrough"), (1, "Passthrough")]


def test_raising_step_rejects_invalid_records() -> None:
    with pytest.raises(ValueError, match="index"):
        RaisingStep(index=-1, step="A", algorithm="A")
    with pytest.raises(ValueError, match="step"):
        RaisingStep(index=0, step="", algorithm="A")
    with pytest.raises(ValueError, match="algorithm"):
        RaisingStep(index=0, step="A", algorithm="")


# --- Executors ----------------------------------------------------------------------------


@pytest.mark.parametrize("executor", [InlineExecutor(), ProcessExecutor()])
def test_executors_carry_raising_step_for_error(
    executor: InlineExecutor | ProcessExecutor,
) -> None:
    result = executor.execute(_run_steps, args=([Passthrough(), Raises()],))

    assert result.status is ExecutionStatus.ERROR
    assert result.raising_step == RaisingStep(
        index=1, step="Raises", algorithm="Raises"
    )


@pytest.mark.parametrize("executor", [InlineExecutor(), ProcessExecutor()])
def test_executors_carry_raising_step_for_memory_error(
    executor: InlineExecutor | ProcessExecutor,
) -> None:
    result = executor.execute(_run_steps, args=([Passthrough(), Outer()],))

    assert result.status is ExecutionStatus.OOM
    assert result.raising_step == RaisingStep(index=1, step="Outer", algorithm="Inner")


def test_executor_success_has_no_raising_step() -> None:
    result = InlineExecutor().execute(_run_steps, args=([Passthrough()],))

    assert result.status is ExecutionStatus.SUCCESS
    assert result.raising_step is None


# --- Evaluators ---------------------------------------------------------------------------


def test_holdout_error_failure_carries_raising_step() -> None:
    evaluator = HoldoutEvaluator(
        test_size=0.2, shuffle=False, executor=InlineExecutor()
    )
    result = evaluator.evaluate(
        Pipeline([Passthrough(), Raises()]),
        _classification_data(),
        objectives=["accuracy"],
    )

    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.ERROR
    assert result.raising_step == RaisingStep(
        index=1, step="Raises", algorithm="Raises"
    )


def test_holdout_timeout_names_the_running_step() -> None:
    # The limit must exceed worker start-up so the worker reaches the sleeping step.
    evaluator = HoldoutEvaluator(
        test_size=0.2, shuffle=False, executor=ProcessExecutor(), timeout_s=10.0
    )
    result = evaluator.evaluate(
        Pipeline([Passthrough(), Sleeper()]),
        _classification_data(),
        objectives=["accuracy"],
    )

    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.TIMEOUT
    assert result.raising_step == RaisingStep(
        index=1, step="Sleeper", algorithm="Sleeper"
    )


def test_holdout_crash_names_the_running_step() -> None:
    evaluator = HoldoutEvaluator(
        test_size=0.2, shuffle=False, executor=ProcessExecutor()
    )
    result = evaluator.evaluate(
        Pipeline([Passthrough(), Exiter()]),
        _classification_data(),
        objectives=["accuracy"],
    )

    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.CRASH
    assert result.raising_step == RaisingStep(
        index=1, step="Exiter", algorithm="Exiter"
    )


def test_cv_crash_names_the_running_step() -> None:
    evaluator = CrossValidationEvaluator(
        n_folds=2, shuffle=False, executor=ProcessExecutor()
    )
    result = evaluator.evaluate(
        Pipeline([Passthrough(), Exiter()]),
        _classification_data(),
        objectives=["accuracy"],
    )

    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.CRASH
    assert result.raising_step == RaisingStep(
        index=1, step="Exiter", algorithm="Exiter"
    )


def test_failure_outside_pipeline_steps_has_no_raising_step() -> None:
    evaluator = HoldoutEvaluator(
        test_size=0.2, shuffle=False, executor=InlineExecutor()
    )
    result = evaluator.evaluate(
        Pipeline([WrongTypeClassifier()]),
        _classification_data(),
        objectives=["accuracy"],
    )

    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.ERROR
    assert result.raising_step is None


def test_success_is_unaffected_by_the_marker() -> None:
    evaluator = HoldoutEvaluator(
        test_size=0.2, shuffle=False, executor=InlineExecutor()
    )
    result = evaluator.evaluate(
        Pipeline([Passthrough(), ConstantClassifier()]),
        _classification_data(),
        objectives=["accuracy"],
    )

    assert isinstance(result, EvaluationSuccess)


def test_unreadable_marker_leaves_limit_failure_unattributed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "running_step.json").write_text("{not json", encoding="utf-8")
    exec_result: ExecutionResult[EvaluationSuccess] = ExecutionResult(
        status=ExecutionStatus.TIMEOUT, error="Timeout after 1 seconds."
    )

    with caplog.at_level(logging.WARNING):
        result = _convert_execution_to_evaluation(
            exec_result, evaluation_id="eval-1", scratch_dir=tmp_path
        )

    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.TIMEOUT
    assert result.raising_step is None
    assert "running-step marker" in caplog.text


def test_exception_record_wins_over_marker(tmp_path: Path) -> None:
    RunningStepMarker(tmp_path).enter(0, Passthrough())
    recorded = RaisingStep(index=1, step="Outer", algorithm="Inner")
    exec_result: ExecutionResult[EvaluationSuccess] = ExecutionResult(
        status=ExecutionStatus.OOM, error="MemoryError", raising_step=recorded
    )

    result = _convert_execution_to_evaluation(
        exec_result, evaluation_id="eval-1", scratch_dir=tmp_path
    )

    assert isinstance(result, EvaluationFailure)
    assert result.raising_step == recorded


# --- RunningStepMarker --------------------------------------------------------------------


def test_marker_round_trip(tmp_path: Path) -> None:
    marker = RunningStepMarker(tmp_path)
    assert read_running_step(tmp_path) is None

    marker.enter(2, Sleeper())
    assert read_running_step(tmp_path) == RaisingStep(
        index=2, step="Sleeper", algorithm="Sleeper"
    )

    marker.clear()
    assert read_running_step(tmp_path) is None


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"index": 0}',
        '{"index": 0, "step": "A", "extra": 1}',
        '{"index": true, "step": "A"}',
        '{"index": -1, "step": "A"}',
        '{"index": 0, "step": ""}',
        '{"index": null, "step": "A"}',
    ],
)
def test_malformed_marker_raises(tmp_path: Path, content: str) -> None:
    (tmp_path / "running_step.json").write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed running-step marker"):
        read_running_step(tmp_path)


def test_marker_write_failure_disables_marker_and_removes_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = RunningStepMarker(tmp_path)
    marker.enter(0, Passthrough())

    def _failing_replace(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(step_marker_module.os, "replace", _failing_replace)
    marker.enter(1, Sleeper())
    monkeypatch.undo()

    assert not (tmp_path / "running_step.json").exists()
    assert not (tmp_path / "running_step.json.tmp").exists()
    marker.enter(2, Sleeper())
    assert read_running_step(tmp_path) is None


def test_run_with_step_marker_clears_only_on_success(tmp_path: Path) -> None:
    marker = RunningStepMarker(tmp_path)

    values = run_with_step_marker(
        Pipeline([Passthrough()]), root_values=_ROOTS, marker=marker
    )
    assert values[MatrixContinuousDense] == _ROOTS[MatrixContinuousDense]
    assert (tmp_path / "running_step.json").exists()
    assert read_running_step(tmp_path) is None

    with pytest.raises(ValueError):
        run_with_step_marker(
            Pipeline([Passthrough(), Raises()]), root_values=_ROOTS, marker=marker
        )
    assert read_running_step(tmp_path) == RaisingStep(
        index=1, step="Raises", algorithm="Raises"
    )


# --- Evidence encoding --------------------------------------------------------------------

_PIPELINE_JSON: dict[str, JsonValue] = {
    "algorithms": [
        {"name": "Passthrough", "module": __name__, "params": {}},
        {"name": "Outer", "module": __name__, "params": {}},
    ]
}


def _evidence_for(result: EvaluationSuccess | EvaluationFailure) -> PipelineEvidence:
    evidence = _build_evidence(
        run_id="run-1",
        generation=0,
        pipeline_repr="Passthrough -> Outer",
        pipeline_json=_PIPELINE_JSON,
        pipeline_hash="abc123",
        source="base",
        sampler_trace={
            "0000.method": "choice",
            "0000.handle": "model",
            "0000.value": 1,
        },
        result=result,
        epsilon_greed=False,
        evaluation_seq=0,
    )
    return replace(evidence, timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))


def _failure(raising_step: RaisingStep | None) -> EvaluationFailure:
    return EvaluationFailure(
        evaluation_id="eval-1",
        status=ExecutionStatus.OOM,
        error_message="synthetic allocation failure",
        raising_step=raising_step,
    )


def test_failure_evidence_records_raising_step_and_round_trips() -> None:
    record = RaisingStep(index=1, step="Outer", algorithm="Inner")
    evidence = _evidence_for(_failure(record))

    assert evidence.custom == {
        "epsilon_greed": False,
        RAISING_STEP_INDEX_KEY: 1,
        RAISING_STEP_KEY: "Outer",
        RAISING_ALGORITHM_KEY: "Inner",
    }
    restored = pipeline_evidence_from_dict(pipeline_evidence_to_dict(evidence))
    assert restored == evidence
    assert raising_attribution(restored) == record


def test_failure_evidence_without_step_records_unknown() -> None:
    evidence = _evidence_for(_failure(None))

    assert evidence.custom == {
        "epsilon_greed": False,
        RAISING_STEP_INDEX_KEY: None,
        RAISING_STEP_KEY: None,
        RAISING_ALGORITHM_KEY: None,
    }
    assert raising_attribution(evidence) == "unknown"


def test_success_evidence_has_no_raising_keys() -> None:
    success = EvaluationSuccess(
        evaluation_id="eval-1",
        fitness=(0.5,),
        observables={},
        training_time_ms=1.0,
        inference_time_ms=1.0,
        peak_memory_bytes=None,
    )
    evidence = _evidence_for(success)

    assert evidence.custom == {"epsilon_greed": False}
    assert raising_attribution(evidence) == "not_recorded"


@pytest.mark.parametrize(
    ("custom", "match"),
    [
        ({RAISING_STEP_INDEX_KEY: 1, RAISING_STEP_KEY: "Outer"}, "records only"),
        (
            {
                RAISING_STEP_INDEX_KEY: None,
                RAISING_STEP_KEY: "Outer",
                RAISING_ALGORITHM_KEY: None,
            },
            "malformed",
        ),
        (
            {
                RAISING_STEP_INDEX_KEY: True,
                RAISING_STEP_KEY: "Outer",
                RAISING_ALGORITHM_KEY: "Outer",
            },
            "malformed",
        ),
        (
            {
                RAISING_STEP_INDEX_KEY: 2,
                RAISING_STEP_KEY: "Outer",
                RAISING_ALGORITHM_KEY: "Outer",
            },
            "outside",
        ),
        (
            {
                RAISING_STEP_INDEX_KEY: 0,
                RAISING_STEP_KEY: "Outer",
                RAISING_ALGORITHM_KEY: "Outer",
            },
            "does not match",
        ),
    ],
)
def test_raising_attribution_rejects_invalid_records(
    custom: dict[str, JsonScalar], match: str
) -> None:
    evidence = replace(_evidence_for(_failure(None)), custom=dict(custom))

    with pytest.raises(ValueError, match=match):
        raising_attribution(evidence)


def test_raising_attribution_reports_not_recorded_for_old_runs() -> None:
    evidence = replace(_evidence_for(_failure(None)), custom={"epsilon_greed": False})

    assert raising_attribution(evidence) == "not_recorded"
