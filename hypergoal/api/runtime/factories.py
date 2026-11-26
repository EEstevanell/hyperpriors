"""Factory helpers for SearchAlgorithm and Evaluator runtime wiring."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from hypergoal.observability.observers import SearchObserver
from hypergoal.optimization.search import PGESearch, SearchAlgorithm
from hypergoal.optimization.search.learning import LEARNING_RULE
from hypergoal.optimization.search.model_updates import (
    ModelUpdateCaptureLevel,
    ModelUpdateSummaryLevel,
)
from hypergoal.runtime.seeding import derive_seed
from hypergoal.runtime.evaluation import (
    CrossValidationEvaluator,
    EvaluationIOConfig,
    Evaluator,
    HoldoutEvaluator,
)
from hypergoal.runtime.evaluation.executor import Executor, ProcessExecutor
from hypergoal.runtime.evaluation.stratification import StratifyMode

EvaluationMode = Literal["cv", "holdout"]


def resolve_max_generations(
    *, default_max_generations: int, max_generations: int | None
) -> int:
    resolved = default_max_generations if max_generations is None else max_generations
    if resolved <= 0:
        raise ValueError("max_generations must be >= 1.")
    return int(resolved)


def resolve_random_state(
    *, default_random_state: int | None, random_state: int | None
) -> int | None:
    return default_random_state if random_state is None else random_state


def resolve_search_algorithm(
    *,
    default_search_algorithm: SearchAlgorithm | None,
    default_population_size: int,
    default_selection_ratio: float,
    default_epsilon_greed: float,
    default_learning_factor: float,
    default_model_update_capture_level: ModelUpdateCaptureLevel,
    default_model_update_summary_level: ModelUpdateSummaryLevel,
    default_model_update_top_contexts: int,
    default_search_observers: Sequence[SearchObserver] | None,
    search_algorithm: SearchAlgorithm | None,
    population_size: int | None,
    selection_ratio: float | None,
    epsilon_greed: float | None,
    learning_factor: float | None,
    random_state: int | None,
    observers: Sequence[SearchObserver] | None,
) -> tuple[SearchAlgorithm, dict[str, object]]:
    resolved_algorithm = (
        search_algorithm if search_algorithm is not None else default_search_algorithm
    )

    if resolved_algorithm is not None:
        conflicts: list[str] = []
        if population_size is not None:
            conflicts.append("population_size")
        if selection_ratio is not None:
            conflicts.append("selection_ratio")
        if epsilon_greed is not None:
            conflicts.append("epsilon_greed")
        if learning_factor is not None:
            conflicts.append("learning_factor")
        if observers is not None:
            conflicts.append("observers")
        if conflicts:
            raise ValueError(
                "search_algorithm is provided; configure search hyperparameters on the "
                f"algorithm instance instead (conflicting arguments: {', '.join(conflicts)})."
            )
        return resolved_algorithm, {
            "kind": "custom",
            "search_algorithm_class": _class_name(resolved_algorithm),
            "population_size": None,
            "selection_ratio": None,
            "epsilon_greed": None,
            "learning_factor": None,
            "learning_rule": None,
            "model_update_capture_level": None,
            "model_update_summary_level": None,
            "model_update_top_contexts": None,
            "observers_count": None,
        }

    resolved_population_size = (
        default_population_size if population_size is None else population_size
    )
    resolved_selection_ratio = (
        default_selection_ratio if selection_ratio is None else selection_ratio
    )
    resolved_epsilon_greed = (
        default_epsilon_greed if epsilon_greed is None else epsilon_greed
    )
    resolved_learning_factor = (
        default_learning_factor if learning_factor is None else learning_factor
    )
    resolved_model_update_capture_level = default_model_update_capture_level
    resolved_model_update_summary_level = default_model_update_summary_level
    resolved_model_update_top_contexts = int(default_model_update_top_contexts)
    resolved_observers = (
        tuple(default_search_observers or ()) if observers is None else tuple(observers)
    )
    pge = PGESearch(
        population_size=resolved_population_size,
        selection_ratio=resolved_selection_ratio,
        epsilon_greed=resolved_epsilon_greed,
        learning_factor=resolved_learning_factor,
        model_update_capture_level=resolved_model_update_capture_level,
        model_update_summary_level=resolved_model_update_summary_level,
        model_update_top_contexts=resolved_model_update_top_contexts,
        random_state=derive_seed(random_state, "search"),
        observers=list(resolved_observers) if resolved_observers else None,
    )
    return pge, {
        "kind": "pge",
        "search_algorithm_class": _class_name(pge),
        "population_size": int(resolved_population_size),
        "selection_ratio": float(resolved_selection_ratio),
        "epsilon_greed": float(resolved_epsilon_greed),
        "learning_factor": float(resolved_learning_factor),
        "learning_rule": LEARNING_RULE,
        "model_update_capture_level": resolved_model_update_capture_level,
        "model_update_summary_level": resolved_model_update_summary_level,
        "model_update_top_contexts": resolved_model_update_top_contexts,
        "observers_count": len(resolved_observers),
    }


def resolve_evaluator(
    *,
    default_evaluator: Evaluator | None,
    default_executor: Executor | None,
    default_evaluation_mode: EvaluationMode,
    default_n_folds: int,
    default_test_size: float,
    default_evaluation_stratify: StratifyMode,
    default_evaluation_timeout_s: float | None,
    default_evaluation_memory_limit_bytes: int | None,
    default_evaluation_log_artifacts: bool,
    evaluator: Evaluator | None,
    executor: Executor | None,
    evaluation_mode: EvaluationMode | None,
    n_folds: int | None,
    test_size: float | None,
    stratify: StratifyMode | None,
    validation_start: int | None,
    evaluation_timeout_s: float | None,
    evaluation_memory_limit_bytes: int | None,
    evaluation_log_artifacts: bool | None,
    random_state: int | None,
    metric_modules: tuple[str, ...],
    io: EvaluationIOConfig,
    num_rows: int,
) -> tuple[Evaluator, dict[str, object]]:
    resolved_evaluator = evaluator if evaluator is not None else default_evaluator
    if resolved_evaluator is not None:
        conflicts: list[str] = []
        if executor is not None:
            conflicts.append("executor")
        if evaluation_mode is not None:
            conflicts.append("evaluation_mode")
        if n_folds is not None:
            conflicts.append("n_folds")
        if test_size is not None:
            conflicts.append("test_size")
        if stratify is not None:
            conflicts.append("stratify")
        if validation_start is not None:
            conflicts.append("validation_start")
        if evaluation_timeout_s is not None:
            conflicts.append("evaluation_timeout_s")
        if evaluation_memory_limit_bytes is not None:
            conflicts.append("evaluation_memory_limit_bytes")
        if evaluation_log_artifacts is not None:
            conflicts.append("evaluation_log_artifacts")
        if conflicts:
            raise ValueError(
                "evaluator is provided; evaluator-construction arguments must not be "
                f"set (conflicting arguments: {', '.join(conflicts)})."
            )
        return resolved_evaluator, {
            "mode": "custom",
            "evaluator_class": _class_name(resolved_evaluator),
            "executor_class": None,
            "n_folds": None,
            "test_size": None,
            "stratify": None,
            "validation_start": None,
            "timeout_s": None,
            "memory_limit_bytes": None,
            "log_artifacts": None,
        }

    resolved_mode = (
        default_evaluation_mode if evaluation_mode is None else evaluation_mode
    )
    if resolved_mode not in ("cv", "holdout"):
        raise ValueError(
            "evaluation_mode must be either 'cv' or 'holdout' "
            f"(got {resolved_mode!r})."
        )
    if validation_start is not None:
        _validate_validation_start(
            validation_start,
            evaluation_mode=resolved_mode,
            test_size=test_size,
            stratify=stratify,
            num_rows=num_rows,
        )

    resolved_executor = (
        executor if executor is not None else default_executor or ProcessExecutor()
    )
    resolved_stratify = default_evaluation_stratify if stratify is None else stratify
    resolved_timeout = (
        default_evaluation_timeout_s
        if evaluation_timeout_s is None
        else evaluation_timeout_s
    )
    resolved_memory_limit = (
        default_evaluation_memory_limit_bytes
        if evaluation_memory_limit_bytes is None
        else evaluation_memory_limit_bytes
    )
    resolved_log_artifacts = (
        default_evaluation_log_artifacts
        if evaluation_log_artifacts is None
        else evaluation_log_artifacts
    )

    if resolved_mode == "cv":
        if test_size is not None:
            raise ValueError("test_size is only supported for holdout evaluation_mode.")
        resolved_n_folds = default_n_folds if n_folds is None else n_folds
        resolved = CrossValidationEvaluator(
            n_folds=resolved_n_folds,
            stratify=resolved_stratify,
            executor=resolved_executor,
            metric_modules=metric_modules,
            io=io,
            random_state=random_state,
            timeout_s=resolved_timeout,
            memory_limit_bytes=resolved_memory_limit,
            log_artifacts=resolved_log_artifacts,
        )
        return resolved, {
            "mode": "cv",
            "evaluator_class": _class_name(resolved),
            "executor_class": _class_name(resolved_executor),
            "n_folds": int(resolved_n_folds),
            "test_size": None,
            "stratify": resolved_stratify,
            "validation_start": None,
            "timeout_s": resolved_timeout,
            "memory_limit_bytes": resolved_memory_limit,
            "log_artifacts": bool(resolved_log_artifacts),
        }

    if n_folds is not None:
        raise ValueError("n_folds is only supported for cv evaluation_mode.")
    resolved_test_size = default_test_size if test_size is None else test_size
    resolved = HoldoutEvaluator(
        test_size=resolved_test_size,
        stratify=resolved_stratify,
        validation_start=validation_start,
        executor=resolved_executor,
        metric_modules=metric_modules,
        io=io,
        random_state=random_state,
        timeout_s=resolved_timeout,
        memory_limit_bytes=resolved_memory_limit,
        log_artifacts=resolved_log_artifacts,
    )
    return resolved, {
        "mode": "holdout",
        "evaluator_class": _class_name(resolved),
        "executor_class": _class_name(resolved_executor),
        "n_folds": None,
        # A fixed split ignores test_size and stratify, so they are not recorded.
        "test_size": (
            None if validation_start is not None else float(resolved_test_size)
        ),
        "stratify": None if validation_start is not None else resolved_stratify,
        "validation_start": validation_start,
        "timeout_s": resolved_timeout,
        "memory_limit_bytes": resolved_memory_limit,
        "log_artifacts": bool(resolved_log_artifacts),
    }


def _validate_validation_start(
    validation_start: int,
    *,
    evaluation_mode: EvaluationMode,
    test_size: float | None,
    stratify: StratifyMode | None,
    num_rows: int,
) -> None:
    if isinstance(validation_start, bool) or not isinstance(validation_start, int):
        raise TypeError(
            f"validation_start must be an int (got {type(validation_start).__name__})."
        )
    if evaluation_mode != "holdout":
        raise ValueError(
            "validation_start is only supported for holdout evaluation_mode."
        )
    if test_size is not None or stratify is not None:
        raise ValueError(
            "validation_start defines a fixed holdout split; test_size and "
            "stratify must not be set."
        )
    if not (0 < validation_start < num_rows):
        raise ValueError(
            "validation_start must leave at least one training and one validation "
            f"row (got {validation_start} for {num_rows} rows)."
        )


def _class_name(instance: object) -> str:
    cls = instance.__class__
    return f"{cls.__module__}.{cls.__name__}"
