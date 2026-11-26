"""Holdout evaluator."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from importlib import import_module
from random import Random
from time import perf_counter
from typing import Callable, Sequence

from hypergoal.core.data import DataSource, DataSourceRef
from hypergoal.core.pipeline import Pipeline
from hypergoal.metrics import MetricResolver
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.callbacks import (
    EvaluationCallback,
    EvaluationCallbackConfig,
    build_callback,
)
from hypergoal.runtime.evaluation._worker_noise import (
    worker_noise_controls,
    worker_output_redirect,
)
from hypergoal.runtime.evaluation.binding import bind_metric_arguments
from hypergoal.runtime.evaluation.evaluator import EvaluationSuccess, IsolatedEvaluator
from hypergoal.runtime.evaluation.executor import Executor
from hypergoal.runtime.evaluation.io import EvaluationIOConfig
from hypergoal.runtime.evaluation.leakage_guard import (
    guard_eval_targets,
    restore_eval_targets,
)
from hypergoal.runtime.evaluation.step_marker import (
    RunningStepMarker,
    run_with_step_marker,
)
from hypergoal.runtime.seeding import derive_seed
from hypergoal.runtime.evaluation.stratification import (
    StratifyMode,
    normalize_stratify_mode,
    resolve_stratification_labels,
    stratified_holdout_indices,
)


@dataclass(frozen=True, slots=True)
class HoldoutConfig:
    test_size: float = 0.2
    stratify: StratifyMode = "auto"
    shuffle: bool = True
    random_state: int | None = None
    log_artifacts: bool = False
    callback_config: EvaluationCallbackConfig | None = None
    # Fixed split: rows [0, validation_start) train, rows [validation_start, n) score.
    validation_start: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedMetric:
    name: str
    spec: MetricSpec
    fn: Callable[..., float]


class HoldoutEvaluator(IsolatedEvaluator[HoldoutConfig]):
    """Single train/test split evaluator (isolated by default)."""

    def __init__(
        self,
        *,
        test_size: float = 0.2,
        stratify: StratifyMode = "auto",
        shuffle: bool = True,
        random_state: int | None = None,
        log_artifacts: bool = False,
        callback_config: EvaluationCallbackConfig | None = None,
        validation_start: int | None = None,
        executor: Executor | None = None,
        timeout_s: float | None = 300.0,
        memory_limit_bytes: int | None = None,
        metric_modules: Sequence[str] = (),
        io: EvaluationIOConfig | None = None,
    ) -> None:
        config = HoldoutConfig(
            test_size=test_size,
            stratify=normalize_stratify_mode(stratify),
            shuffle=shuffle,
            random_state=random_state,
            log_artifacts=log_artifacts,
            callback_config=callback_config,
            validation_start=validation_start,
        )
        super().__init__(
            _holdout_worker,
            config=config,
            executor=executor,
            timeout_s=timeout_s,
            memory_limit_bytes=memory_limit_bytes,
            metric_modules=metric_modules,
            io=io,
        )


def _holdout_worker(
    pipeline: Pipeline,
    data_ref: DataSourceRef,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: HoldoutConfig,
    evaluation_id: str,
    scratch_dir: str,
    artifacts_dir: str | None,
) -> EvaluationSuccess:
    _configure_worker_environment(
        evaluation_id=evaluation_id,
        scratch_dir=scratch_dir,
        artifacts_dir=artifacts_dir,
    )
    with worker_output_redirect(
        artifacts_dir=artifacts_dir,
        capture=config.log_artifacts,
    ):
        with worker_noise_controls():
            _import_metric_modules(metric_modules)
            objective_metrics = _resolve_metrics(objectives)
            observable_metrics = _resolve_metrics(observables)
            callback = build_callback(
                config.callback_config, evaluation_id=evaluation_id
            )
            data = data_ref.load()
            return _evaluate_holdout_inline(
                pipeline=pipeline,
                data=data,
                objectives=objective_metrics,
                observables=observable_metrics,
                config=config,
                callback=callback,
                evaluation_id=evaluation_id,
                step_marker=RunningStepMarker(scratch_dir),
            )


def _holdout_indices(
    data: DataSource, *, config: HoldoutConfig
) -> tuple[list[int], list[int]]:
    """Return `(train_idx, val_idx)` for one holdout evaluation."""

    n = len(data)
    start = config.validation_start
    if start is not None:
        if not (0 < start < n):
            raise ValueError(
                "validation_start must leave at least one training and one "
                f"validation row (got {start} for {n} rows)."
            )
        return list(range(start)), list(range(start, n))

    if not (0.0 < config.test_size < 1.0):
        raise ValueError(f"test_size must be between 0 and 1 (got {config.test_size}).")

    if n < 2:
        raise ValueError(f"Need at least 2 samples for holdout (got {n}).")

    indices = list(range(n))
    n_test = int(round(n * config.test_size))
    n_test = max(1, min(n - 1, n_test))
    split_seed = derive_seed(config.random_state, "holdout", "split")

    labels = resolve_stratification_labels(
        data,
        stratify=config.stratify,
        context="HoldoutEvaluator",
    )
    if labels is None:
        indices = list(range(n))
        if config.shuffle:
            Random(split_seed).shuffle(indices)
        val_idx = indices[:n_test]
        train_idx = indices[n_test:]
    else:
        train_idx, val_idx = stratified_holdout_indices(
            indices,
            labels=labels,
            n_test=n_test,
            shuffle=config.shuffle,
            random_state=split_seed,
        )
    return train_idx, val_idx


def _evaluate_holdout_inline(
    *,
    pipeline: Pipeline,
    data: DataSource,
    objectives: list[ResolvedMetric],
    observables: list[ResolvedMetric],
    config: HoldoutConfig,
    callback: EvaluationCallback,
    evaluation_id: str,
    step_marker: RunningStepMarker | None = None,
) -> EvaluationSuccess:
    train_idx, val_idx = _holdout_indices(data, config=config)
    train_data = data.select(train_idx)
    val_data = data.select(val_idx)

    train_roots = _typed_roots(train_data)
    val_roots = _typed_roots(val_data)
    guarded_val_roots, true_val_targets = guard_eval_targets(
        val_roots, context="holdout validation"
    )

    pipeline.reset().train()
    t0 = perf_counter()
    run_with_step_marker(pipeline, root_values=train_roots, marker=step_marker)
    training_ms = (perf_counter() - t0) * 1000.0

    pipeline.eval()
    callback.on_validation_start()
    t0 = perf_counter()
    val_values = run_with_step_marker(
        pipeline, root_values=guarded_val_roots, marker=step_marker
    )
    restore_eval_targets(val_values, true_val_targets)
    inference_ms = (perf_counter() - t0) * 1000.0

    fitness = tuple(
        metric.fn(**bind_metric_arguments(spec=metric.spec, values=val_values))
        for metric in objectives
    )
    obs_out = {
        metric.name: metric.fn(
            **bind_metric_arguments(spec=metric.spec, values=val_values)
        )
        for metric in observables
    }

    val_metrics: dict[str, float] = {
        metric.name: float(score) for metric, score in zip(objectives, fitness)
    }
    for k, v in obs_out.items():
        val_metrics[k] = float(v)
    callback.on_validation_end(val_metrics)

    return EvaluationSuccess(
        evaluation_id=evaluation_id,
        fitness=fitness,
        observables=obs_out,
        training_time_ms=training_ms,
        inference_time_ms=inference_ms,
        peak_memory_bytes=_peak_memory_bytes(),
    )


def _typed_roots(data: DataSource) -> dict[type, object]:
    roots: dict[type, object] = {}
    for name, field in data.schema.fields.items():
        st = field.semantic_type
        if st in roots:
            raise ValueError(
                "Duplicate semantic type in DataSchema is not supported "
                f"(got {st!r} for column {name!r})."
            )
        roots[st] = data.column(name)
    return roots


def _import_metric_modules(metric_modules: tuple[str, ...]) -> None:
    import_module("hypergoal.metrics")
    for mod in metric_modules:
        import_module(mod)


def _resolve_metrics(names: list[str]) -> list[ResolvedMetric]:
    resolver = MetricResolver()
    resolved: list[ResolvedMetric] = []
    for name in names:
        spec = resolver.resolve(name)
        resolved.append(ResolvedMetric(name=spec.name, spec=spec, fn=spec.resolve()))
    return resolved


def _configure_worker_environment(
    *, evaluation_id: str, scratch_dir: str, artifacts_dir: str | None
) -> None:
    os.environ["HYPERGOAL_EVAL_ID"] = evaluation_id
    os.environ["HYPERGOAL_EVAL_SCRATCH_DIR"] = scratch_dir
    # Worker subprocesses already provide execution isolation. Disabling nested joblib
    # multiprocessing avoids leaked semaphore warnings when timed-out candidates are terminated.
    os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
    if artifacts_dir is not None:
        os.environ["HYPERGOAL_EVAL_ARTIFACTS_DIR"] = artifacts_dir


def _peak_memory_bytes() -> int | None:
    try:
        import resource  # Unix only
    except Exception:  # pragma: no cover - Windows
        return None

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        return int(rss * 1024)
    if sys.platform == "darwin":
        return int(rss)
    return None
