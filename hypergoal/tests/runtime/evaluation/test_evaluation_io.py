from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
from hypergoal.core.data.ref import ArrowDataSourceRef
from hypergoal.core.pipeline import Pipeline
from hypergoal.runtime.evaluation import (
    EvaluationFailure,
    EvaluationIOConfig,
    EvaluationSuccess,
    ExecutionStatus,
    IsolatedEvaluator,
    ProcessExecutor,
)
from hypergoal.types import Target, Vector


@dataclass(frozen=True, slots=True)
class DummyConfig:
    pass


ISOLATED_EVAL_TIMEOUT_S = 20.0


def _tiny_datasource() -> ArrowDataSource:
    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=Vector),
            "target": FieldSpec(name="target", semantic_type=Target[Vector]),
        }
    )
    return ArrowDataSource.from_dict(
        {"input": ["a", "b", "c"], "target": [0, 1, 0]},
        schema=schema,
    )


def _success_worker(
    pipeline: Pipeline,
    data_ref: object,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: DummyConfig,
    evaluation_id: str,
    scratch_dir: str,
    artifacts_dir: str | None,
) -> EvaluationSuccess:
    _ = pipeline, observables, metric_modules, config, evaluation_id, artifacts_dir
    _ = data_ref
    os.environ["HYPERGOAL_EVAL_SCRATCH_DIR"] = scratch_dir
    return EvaluationSuccess(
        evaluation_id=evaluation_id,
        fitness=tuple(0.0 for _ in objectives),
        observables={},
        training_time_ms=0.0,
        inference_time_ms=0.0,
        peak_memory_bytes=None,
    )


def _artifact_writer_worker(
    pipeline: Pipeline,
    data_ref: object,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: DummyConfig,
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
        raise AssertionError(
            "artifacts_dir must be configured for artifact writer worker."
        )
    artifact_path = Path(artifacts_dir) / "artifact.txt"
    artifact_path.write_text(f"evaluation_id={evaluation_id}\n", encoding="utf-8")
    return EvaluationSuccess(
        evaluation_id=evaluation_id,
        fitness=(1.0,),
        observables={},
        training_time_ms=0.0,
        inference_time_ms=0.0,
        peak_memory_bytes=None,
    )


def _timeout_worker(
    pipeline: Pipeline,
    data_ref: object,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: DummyConfig,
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
        evaluation_id,
    )
    _ = scratch_dir, artifacts_dir
    time.sleep(10.0)
    return EvaluationSuccess(
        evaluation_id=evaluation_id,
        fitness=(),
        observables={},
        training_time_ms=0.0,
        inference_time_ms=0.0,
        peak_memory_bytes=None,
    )


def _crash_worker(
    pipeline: Pipeline,
    data_ref: object,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: DummyConfig,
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
        evaluation_id,
    )
    _ = scratch_dir, artifacts_dir
    os._exit(1)  # noqa: S606


def _load_ref_worker(
    pipeline: Pipeline,
    data_ref: ArrowDataSourceRef,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: DummyConfig,
    evaluation_id: str,
    scratch_dir: str,
    artifacts_dir: str | None,
) -> EvaluationSuccess:
    _ = (
        pipeline,
        observables,
        metric_modules,
        config,
        evaluation_id,
        scratch_dir,
        artifacts_dir,
    )
    data = data_ref.load()
    return EvaluationSuccess(
        evaluation_id=evaluation_id,
        fitness=tuple(float(len(data)) for _ in objectives),
        observables={},
        training_time_ms=0.0,
        inference_time_ms=0.0,
        peak_memory_bytes=None,
    )


def test_scratch_is_cleaned_on_timeout(tmp_path: Path) -> None:
    scratch_root = tmp_path / "scratch"
    io = EvaluationIOConfig(scratch_root=scratch_root)

    evaluator = IsolatedEvaluator(
        _timeout_worker,
        config=DummyConfig(),
        executor=ProcessExecutor(),
        timeout_s=0.5,
        io=io,
    )

    res = evaluator.evaluate(Pipeline(steps=[]), _tiny_datasource(), objectives=["x"])
    assert isinstance(res, EvaluationFailure)
    assert res.status is ExecutionStatus.TIMEOUT
    assert scratch_root.exists()
    assert list(scratch_root.iterdir()) == []


def test_scratch_is_cleaned_on_crash(tmp_path: Path) -> None:
    scratch_root = tmp_path / "scratch"
    io = EvaluationIOConfig(scratch_root=scratch_root)

    evaluator = IsolatedEvaluator(
        _crash_worker,
        config=DummyConfig(),
        executor=ProcessExecutor(),
        timeout_s=ISOLATED_EVAL_TIMEOUT_S,
        io=io,
    )

    res = evaluator.evaluate(Pipeline(steps=[]), _tiny_datasource(), objectives=["x"])
    assert isinstance(res, EvaluationFailure)
    assert res.status is ExecutionStatus.CRASH
    assert scratch_root.exists()
    assert list(scratch_root.iterdir()) == []


def test_empty_artifacts_are_pruned_by_default(tmp_path: Path) -> None:
    scratch_root = tmp_path / "scratch"
    artifacts_root = tmp_path / "artifacts"
    io = EvaluationIOConfig(scratch_root=scratch_root, artifacts_root=artifacts_root)

    evaluator = IsolatedEvaluator(
        _success_worker,
        config=DummyConfig(),
        executor=ProcessExecutor(),
        timeout_s=ISOLATED_EVAL_TIMEOUT_S,
        io=io,
    )

    res = evaluator.evaluate(Pipeline(steps=[]), _tiny_datasource(), objectives=["x"])
    assert isinstance(res, EvaluationSuccess)

    assert list(scratch_root.iterdir()) == []
    assert artifacts_root.exists()
    assert list(artifacts_root.iterdir()) == []


def test_non_empty_artifacts_persist_by_default(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "artifacts"
    io = EvaluationIOConfig(
        artifacts_root=artifacts_root, scratch_root=tmp_path / "scratch"
    )

    evaluator = IsolatedEvaluator(
        _artifact_writer_worker,
        config=DummyConfig(),
        executor=ProcessExecutor(),
        timeout_s=ISOLATED_EVAL_TIMEOUT_S,
        io=io,
    )

    res = evaluator.evaluate(
        Pipeline(steps=[]),
        _tiny_datasource(),
        objectives=["x"],
        evaluation_seq=7,
    )
    assert isinstance(res, EvaluationSuccess)
    artifact_dir = artifacts_root / "eval-7"
    assert artifact_dir.is_dir()
    assert (
        (artifact_dir / "artifact.txt")
        .read_text(encoding="utf-8")
        .startswith("evaluation_id=")
    )


def test_artifact_dir_falls_back_to_evaluation_id_when_sequence_is_absent(
    tmp_path: Path,
) -> None:
    artifacts_root = tmp_path / "artifacts"
    io = EvaluationIOConfig(
        artifacts_root=artifacts_root, scratch_root=tmp_path / "scratch"
    )

    evaluator = IsolatedEvaluator(
        _artifact_writer_worker,
        config=DummyConfig(),
        executor=ProcessExecutor(),
        timeout_s=ISOLATED_EVAL_TIMEOUT_S,
        io=io,
    )

    res = evaluator.evaluate(Pipeline(steps=[]), _tiny_datasource(), objectives=["x"])
    assert isinstance(res, EvaluationSuccess)
    artifact_dir = artifacts_root / f"eval-{res.evaluation_id}"
    assert artifact_dir.is_dir()
    assert (artifact_dir / "artifact.txt").exists()


def test_datasource_ref_round_trips_in_worker(tmp_path: Path) -> None:
    raw = _tiny_datasource()
    ds_path = tmp_path / "dataset"
    raw.save(ds_path)
    ref = ArrowDataSourceRef(path=ds_path, schema=raw.schema, num_rows=raw.num_rows)

    io = EvaluationIOConfig(scratch_root=tmp_path / "scratch")
    evaluator = IsolatedEvaluator(
        _load_ref_worker,
        config=DummyConfig(),
        executor=ProcessExecutor(),
        timeout_s=ISOLATED_EVAL_TIMEOUT_S,
        io=io,
    )

    res = evaluator.evaluate(Pipeline(steps=[]), ref, objectives=["x", "y"])
    assert isinstance(res, EvaluationSuccess)
    assert res.fitness == (3.0, 3.0)
