"""Evaluator result ADT and isolation wrapper.

This module implements the Evaluator-facing ADT.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, Protocol, Sequence, TypeVar

from hypergoal.core.data.protocols import DataSource
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.data.ref import ArrowDataSourceRef
from hypergoal.core.pipeline import Pipeline, RaisingStep
from hypergoal.runtime.evaluation.executor import (
    ExecutionResult,
    ExecutionStatus,
    Executor,
    ProcessExecutor,
)
from hypergoal.runtime.evaluation.io import EvaluationIOConfig, evaluation_workspace
from hypergoal.runtime.evaluation.step_marker import read_running_step
from hypergoal.runtime.execution_policy import ExecutionPolicy
from hypergoal.runtime.seeding import derive_seed

logger = logging.getLogger(__name__)

# Failures detected by the parent after the worker stopped: no exception carries a RaisingStep.
_LIMIT_STATUSES = frozenset(
    {ExecutionStatus.TIMEOUT, ExecutionStatus.CRASH, ExecutionStatus.OOM}
)


@dataclass(frozen=True, slots=True)
class EvaluationSuccess:
    """Successful pipeline evaluation."""

    evaluation_id: str
    fitness: tuple[float, ...]
    observables: dict[str, float]
    training_time_ms: float
    inference_time_ms: float
    peak_memory_bytes: int | None


@dataclass(frozen=True, slots=True)
class EvaluationFailure:
    """Failed pipeline evaluation."""

    evaluation_id: str
    status: ExecutionStatus
    error_message: str | None = None
    error_details: str | None = None
    partial_time_ms: float | None = None
    warnings: tuple[str, ...] = ()
    # Step that raised (ERROR/in-process OOM) or was running when a limit stopped the worker
    # (TIMEOUT/CRASH/process-kill OOM); None when unknown or outside the pipeline steps.
    raising_step: RaisingStep | None = None


EvaluationResult = EvaluationSuccess | EvaluationFailure


class Evaluator(Protocol):
    """Protocol for pipeline evaluation strategies."""

    def evaluate(
        self,
        pipeline: Pipeline,
        data: DataSource | DataSourceRef,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult: ...


ConfigT = TypeVar("ConfigT")


class IsolatedEvaluator(Generic[ConfigT]):
    """Evaluator wrapper that enforces process isolation via an Executor.

    This wrapper is intentionally "string-only" across the process boundary:
    - objectives/observables are metric names (`list[str]`)
    - metric modules are import paths (`Sequence[str]`) to populate the registry in-worker
    """

    def __init__(
        self,
        worker: Callable[
            [
                Pipeline,
                DataSourceRef,
                list[str],
                list[str],
                tuple[str, ...],
                ConfigT,
                str,
                str,
                str | None,
            ],
            EvaluationSuccess,
        ],
        *,
        config: ConfigT,
        executor: Executor | None = None,
        timeout_s: float | None = 300.0,
        memory_limit_bytes: int | None = None,
        metric_modules: Sequence[str] = (),
        io: EvaluationIOConfig | None = None,
        execution_policy: ExecutionPolicy | None = None,
    ) -> None:
        self._worker = worker
        self._config = config
        self._executor = executor or ProcessExecutor()
        self._timeout_s = timeout_s
        self._memory_limit_bytes = memory_limit_bytes
        self._metric_modules = tuple(dict.fromkeys(metric_modules))
        self._io = io or EvaluationIOConfig()
        self._execution_policy = execution_policy

    def evaluate(
        self,
        pipeline: Pipeline,
        data: DataSource | DataSourceRef,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        with evaluation_workspace(self._io, evaluation_seq=evaluation_seq) as ws:
            data_ref = _coerce_datasource_ref(data, scratch_dir=ws.scratch_dir)
            exec_result: ExecutionResult[EvaluationSuccess] = self._executor.execute(
                self._worker,
                args=(
                    pipeline,
                    data_ref,
                    objectives,
                    list(observables) if observables is not None else [],
                    self._metric_modules,
                    self._config,
                    ws.evaluation_id,
                    str(ws.scratch_dir),
                    str(ws.artifacts_dir) if ws.artifacts_dir is not None else None,
                ),
                timeout=self._timeout_s,
                memory_limit=self._memory_limit_bytes,
                seed=derive_seed(
                    getattr(self._config, "random_state", None),
                    "evaluation",
                    "worker",
                ),
                execution_policy=self._execution_policy,
            )
            # Converted inside the workspace: the running-step marker lives in scratch.
            return _convert_execution_to_evaluation(
                exec_result,
                evaluation_id=ws.evaluation_id,
                scratch_dir=ws.scratch_dir,
            )


def _coerce_datasource_ref(
    data: DataSource | DataSourceRef, *, scratch_dir: Path
) -> DataSourceRef:
    try:
        from hypergoal.core.data.datasource import ArrowDataSource
    except Exception:
        ArrowDataSource = None  # type: ignore[assignment]

    if ArrowDataSource is not None and isinstance(data, ArrowDataSource):
        path = scratch_dir / "data"
        data.save(path)
        return ArrowDataSourceRef(path=path, schema=data.schema, num_rows=data.num_rows)

    if isinstance(data, DataSourceRef):
        return data

    raise TypeError(
        "Process isolation requires a disk-backed DataSourceRef. "
        "Persist your dataset (e.g., ArrowDataSource.save) and pass an ArrowDataSourceRef."
    )


def _convert_execution_to_evaluation(
    exec_result: ExecutionResult[EvaluationSuccess],
    *,
    evaluation_id: str,
    scratch_dir: Path,
) -> EvaluationResult:
    if exec_result.status is ExecutionStatus.SUCCESS and exec_result.value is not None:
        return exec_result.value

    raising_step = exec_result.raising_step
    if raising_step is None and exec_result.status in _LIMIT_STATUSES:
        # Stopped from outside (time limit, kill, crash): the last step the worker marked was
        # running.
        raising_step = _running_step_at_stop(scratch_dir)

    return EvaluationFailure(
        evaluation_id=evaluation_id,
        status=exec_result.status,
        error_message=exec_result.error,
        error_details=exec_result.error_details,
        partial_time_ms=(
            float(exec_result.execution_time_ms)
            if exec_result.execution_time_ms is not None
            else None
        ),
        warnings=exec_result.warnings,
        raising_step=raising_step,
    )


def _running_step_at_stop(scratch_dir: Path) -> RaisingStep | None:
    """Read the running-step marker; an unreadable marker leaves the step unknown."""

    try:
        return read_running_step(scratch_dir)
    except (OSError, ValueError):
        # Diagnostic metadata must never turn a recorded failure into a failed search.
        logger.warning(
            "Ignoring unreadable running-step marker in %s.", scratch_dir, exc_info=True
        )
        return None
