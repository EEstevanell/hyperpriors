"""Cross-validation evaluator."""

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
from hypergoal.runtime.seeding import derive_seed, seed_process
from hypergoal.runtime.evaluation.stratification import (
    StratifyMode,
    normalize_stratify_mode,
    resolve_stratification_labels,
    stratified_kfold_indices,
)


@dataclass(frozen=True, slots=True)
class CrossValidationConfig:
    n_folds: int = 5
    aggregation: str = "median"  # "mean" | "median" | "min"
    stratify: StratifyMode = "auto"
    shuffle: bool = True
    random_state: int | None = None
    log_artifacts: bool = False
    callback_config: EvaluationCallbackConfig | None = None


@dataclass(frozen=True, slots=True)
class ResolvedMetric:
    name: str
    spec: MetricSpec
    fn: Callable[..., float]


class CrossValidationEvaluator(IsolatedEvaluator[CrossValidationConfig]):
    """K-fold cross-validation evaluator (isolated by default)."""

    def __init__(
        self,
        *,
        n_folds: int = 5,
        aggregation: str = "median",
        stratify: StratifyMode = "auto",
        shuffle: bool = True,
        random_state: int | None = None,
        log_artifacts: bool = False,
        callback_config: EvaluationCallbackConfig | None = None,
        executor: Executor | None = None,
        timeout_s: float | None = 300.0,
        memory_limit_bytes: int | None = None,
        metric_modules: Sequence[str] = (),
        io: EvaluationIOConfig | None = None,
    ) -> None:
        config = CrossValidationConfig(
            n_folds=n_folds,
            aggregation=aggregation,
            stratify=normalize_stratify_mode(stratify),
            shuffle=shuffle,
            random_state=random_state,
            log_artifacts=log_artifacts,
            callback_config=callback_config,
        )
        super().__init__(
            _cv_worker,
            config=config,
            executor=executor,
            timeout_s=timeout_s,
            memory_limit_bytes=memory_limit_bytes,
            metric_modules=metric_modules,
            io=io,
        )


def _cv_worker(
    pipeline: Pipeline,
    data_ref: DataSourceRef,
    objectives: list[str],
    observables: list[str],
    metric_modules: tuple[str, ...],
    config: CrossValidationConfig,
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
            return _evaluate_cv_inline(
                pipeline=pipeline,
                data=data,
                objectives=objective_metrics,
                observables=observable_metrics,
                config=config,
                callback=callback,
                evaluation_id=evaluation_id,
                step_marker=RunningStepMarker(scratch_dir),
            )


def _evaluate_cv_inline(
    *,
    pipeline: Pipeline,
    data: DataSource,
    objectives: list[ResolvedMetric],
    observables: list[ResolvedMetric],
    config: CrossValidationConfig,
    callback: EvaluationCallback,
    evaluation_id: str,
    step_marker: RunningStepMarker | None = None,
) -> EvaluationSuccess:
    if config.n_folds <= 1:
        raise ValueError(f"n_folds must be > 1 (got {config.n_folds}).")

    n = len(data)
    if config.n_folds > n:
        raise ValueError(
            f"n_folds must be <= num_rows (got n_folds={config.n_folds}, num_rows={n})."
        )

    indices = list(range(n))
    labels = resolve_stratification_labels(
        data,
        stratify=config.stratify,
        context="CrossValidationEvaluator",
    )
    split_seed = derive_seed(config.random_state, "cv", "split")
    if labels is None:
        if config.shuffle:
            Random(split_seed).shuffle(indices)
        splits = _kfold_indices(indices, n_folds=config.n_folds)
    else:
        splits = stratified_kfold_indices(
            indices,
            labels=labels,
            n_folds=config.n_folds,
            shuffle=config.shuffle,
            random_state=split_seed,
        )

    fold_obj: list[list[float]] = []
    fold_obs: list[dict[str, float]] = []
    training_ms = 0.0
    inference_ms = 0.0

    # Fold hygiene: reconstruct a fresh, untrained pipeline instance per fold to prevent
    # leakage through mutable algorithm state.
    #
    # We use cloudpickle here (rather than relying on Algorithm.reset implementations) so
    # fold isolation does not depend on each algorithm correctly clearing learned state.
    try:
        import cloudpickle
    except BaseException as e:  # pragma: no cover - required dependency
        raise RuntimeError(
            "CrossValidationEvaluator requires cloudpickle for per-fold pipeline cloning."
        ) from e

    try:
        pipeline_blob = cloudpickle.dumps(pipeline)
    except BaseException as e:
        raise TypeError(
            "CrossValidationEvaluator requires the pipeline to be cloudpickle-serializable "
            "to guarantee fold isolation."
        ) from e

    for fold, (train_idx, val_idx) in enumerate(splits):
        callback.on_fold_start(fold, config.n_folds)
        seed_process(derive_seed(config.random_state, "cv", "fold", fold))
        fold_pipeline: Pipeline = cloudpickle.loads(pipeline_blob)
        train_data = data.select(train_idx)
        val_data = data.select(val_idx)

        train_roots = _typed_roots(train_data)
        val_roots = _typed_roots(val_data)
        guarded_val_roots, true_val_targets = guard_eval_targets(
            val_roots, context=f"cv fold {fold} validation"
        )

        fold_pipeline.reset().train()
        t0 = perf_counter()
        run_with_step_marker(fold_pipeline, root_values=train_roots, marker=step_marker)
        training_ms += (perf_counter() - t0) * 1000.0

        fold_pipeline.eval()
        t0 = perf_counter()
        val_values = run_with_step_marker(
            fold_pipeline, root_values=guarded_val_roots, marker=step_marker
        )
        restore_eval_targets(val_values, true_val_targets)
        inference_ms += (perf_counter() - t0) * 1000.0

        obj_scores = [
            metric.fn(**bind_metric_arguments(spec=metric.spec, values=val_values))
            for metric in objectives
        ]
        obs_scores = {
            metric.name: metric.fn(
                **bind_metric_arguments(spec=metric.spec, values=val_values)
            )
            for metric in observables
        }

        fold_metrics: dict[str, float] = {
            metric.name: float(score) for metric, score in zip(objectives, obj_scores)
        }
        for k, v in obs_scores.items():
            fold_metrics[k] = float(v)
        callback.on_fold_end(fold, fold_metrics)

        fold_obj.append(obj_scores)
        fold_obs.append(obs_scores)

    fitness = tuple(
        _aggregate([scores[i] for scores in fold_obj], aggregation=config.aggregation)
        for i in range(len(objectives))
    )

    obs_out: dict[str, float] = {}
    for metric in observables:
        obs_out[metric.name] = _aggregate(
            [d[metric.name] for d in fold_obs],
            aggregation=config.aggregation,
        )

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


def _kfold_indices(
    indices: list[int], *, n_folds: int
) -> list[tuple[list[int], list[int]]]:
    n = len(indices)
    fold_sizes = [n // n_folds] * n_folds
    for i in range(n % n_folds):
        fold_sizes[i] += 1

    splits: list[tuple[list[int], list[int]]] = []
    current = 0
    for fold_size in fold_sizes:
        start = current
        stop = current + fold_size
        val_idx = indices[start:stop]
        train_idx = indices[:start] + indices[stop:]
        splits.append((train_idx, val_idx))
        current = stop
    return splits


def _aggregate(values: list[float], *, aggregation: str) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty list of values.")

    if aggregation == "mean":
        return sum(values) / len(values)
    if aggregation == "min":
        return min(values)
    if aggregation != "median":
        raise ValueError(
            f"Unknown aggregation '{aggregation}'. Expected 'mean', 'median', or 'min'."
        )

    sorted_vals = sorted(values)
    mid = len(sorted_vals) // 2
    if len(sorted_vals) % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0


def _import_metric_modules(metric_modules: tuple[str, ...]) -> None:
    # Importing `hypergoal.metrics` registers built-ins.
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
