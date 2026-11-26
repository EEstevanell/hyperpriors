"""Search workflow orchestration extracted from `AutoML.search(...)`."""

from __future__ import annotations

from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Callable, Sequence

import hypergoal.api.runtime.bootstrap as runtime_bootstrap
import hypergoal.api.runtime.factories as runtime_factories
import hypergoal.api.runtime.metadata as runtime_metadata
import hypergoal.api.runtime.search_runner as runtime_search_runner
import hypergoal.api.runtime.search_wiring as runtime_search_wiring
import hypergoal.api.runtime.stop_conditions as runtime_stop_conditions
import hypergoal.config.resolver as runtime_config_resolver
from hypergoal.api.runtime.hyperpriors_runtime_wiring import (
    resolve_hyperpriors_runtime_dependencies,
)
from hypergoal.api.runtime.terminal_artifacts import (
    build_run_config_metadata,
    build_search_summary,
    build_terminal_outcome,
    ensure_metadata_files,
    persist_canonical_search_summary,
)
from hypergoal.api.runtime.workflow_types import SearchExecutionOutcome
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.runtime.evaluation import EvaluationIOConfig
from hypergoal.runtime.evaluation.executor import ProcessExecutor

if TYPE_CHECKING:
    from hypergoal.api.automl import AutoML, PreparedRun, SearchRun
    from hypergoal.api.run_config import RunConfig
    from hypergoal.api.runtime.search_runtime_config import SearchObservabilityConfig
    from hypergoal.api.runtime.search_session import SearchSession
    from hypergoal.core.algorithms.base import AlgorithmBase
    from hypergoal.observability.observers import SearchObserver
    from hypergoal.optimization.search import SearchAlgorithm, SearchResult
    from hypergoal.runtime.evaluation import EvaluationMode, Evaluator
    from hypergoal.runtime.evaluation.executor import Executor


SearchRunBuilder = Callable[[SearchExecutionOutcome], "SearchRun"]
SearchFailureBuilder = Callable[[SearchExecutionOutcome, Exception], BaseException]
SearchWorkflowCallable = Callable[[], "SearchRun"]
RunSearchAlgorithmCallable = Callable[..., list["SearchResult"]]


def execute_search_workflow(
    *,
    automl: AutoML,
    prepared: PreparedRun,
    resolved_run: RunConfig,
    rid: str,
    root: Path,
    evidence_root: Path,
    artifacts_root: Path,
    algorithms: tuple[type[AlgorithmBase], ...],
    search_space_metadata: dict[str, object],
    search_registry_manifest: dict[str, object],
    resolved_random_state: int | None,
    resolved_max_generations: int,
    resolved_max_evaluations: int | None,
    resolved_search_timeout_s: float | None,
    resolved_default_log_artifacts: bool,
    resolved_observability: SearchObservabilityConfig,
    resolved_search_log_mode: str,
    resolved_search_tty_policy: str,
    evaluator: Evaluator | None,
    executor: Executor | None,
    evaluation_mode: EvaluationMode,
    n_folds: int,
    test_size: float,
    stratify: object | None,
    validation_start: int | None,
    evaluation_timeout_s: float | None,
    evaluation_memory_limit_bytes: int | None,
    evaluation_log_artifacts: bool | None,
    search_algorithm: SearchAlgorithm | None,
    population_size: int,
    selection_ratio: float,
    epsilon_greed: float,
    learning_factor: float,
    observers: Sequence[SearchObserver] | None,
    hyperpriors_generator: object | None,
    search_session: SearchSession,
    run_search_algorithm: RunSearchAlgorithmCallable,
    build_search_run: SearchRunBuilder,
    build_search_failed_error: SearchFailureBuilder,
) -> SearchRun:
    """Execute one search workflow and return a `SearchRun` or raise."""

    results: list[SearchResult] | None = None
    state = None
    terminal_reason: runtime_stop_conditions.SearchTerminationReason = (
        "max_generations_reached"
    )
    terminal_error_message: str | None = None
    terminal_generation: int | None = None
    caught_error: BaseException | None = None
    should_wrap_error = False
    search_execution_started = False
    metadata_path = root / "meta" / "search_space.json"
    search_registry_manifest_path = root / "meta" / "search_registry_manifest.json"
    run_config_path = root / "meta" / "run_config.json"
    run_config_metadata: dict[str, object] = {"run_id": rid}
    search_summary_path = root / "meta" / "search_summary.json"

    try:
        hyperpriors_runtime = resolve_hyperpriors_runtime_dependencies(
            resolved_run=resolved_run
        )
        default_observers: Sequence[SearchObserver] | None = (
            automl.default_search_observers
        )
        observer_argument = observers
        if search_algorithm is None and automl.default_search_algorithm is None:
            base_observers = (
                tuple(automl.default_search_observers or ())
                if observers is None
                else tuple(observers)
            )
            observer_argument = (*base_observers, search_session.observer)
            default_observers = tuple(automl.default_search_observers or ())

        resolved_search_algorithm, resolved_search_metadata = (
            runtime_factories.resolve_search_algorithm(
                default_search_algorithm=automl.default_search_algorithm,
                default_population_size=automl.default_population_size,
                default_selection_ratio=automl.default_selection_ratio,
                default_epsilon_greed=automl.default_epsilon_greed,
                default_learning_factor=automl.default_learning_factor,
                default_model_update_capture_level=(
                    resolved_observability.model_updates.capture_level
                ),
                default_model_update_summary_level=(
                    resolved_observability.model_updates.summary_level
                ),
                default_model_update_top_contexts=(
                    resolved_observability.model_updates.top_contexts
                ),
                default_search_observers=default_observers,
                search_algorithm=search_algorithm,
                population_size=population_size,
                selection_ratio=selection_ratio,
                epsilon_greed=epsilon_greed,
                learning_factor=learning_factor,
                random_state=resolved_random_state,
                observers=observer_argument,
            )
        )
        search_metadata = dict(resolved_search_metadata)
        if search_metadata.get("kind") == "custom":
            observers_count = runtime_search_wiring.wire_custom_search_observer(
                search_algorithm=resolved_search_algorithm,
                session_observer=search_session.observer,
                search_log_mode=resolved_search_log_mode,
            )
            if observers_count is not None:
                search_metadata["observers_count"] = observers_count

        search_session.set_population_size(
            int(search_metadata["population_size"])
            if search_metadata.get("population_size") is not None
            else None
        )

        state = runtime_bootstrap.build_search_state(
            run_id=rid,
            run_root=root,
            algorithms=algorithms,
            input_types=tuple(automl.input_types),
            output_type=automl.output_type,
            data=prepared.data,
            objectives=tuple(prepared.objectives),
            observables=tuple(prepared.observables),
            population_size=search_metadata.get("population_size"),
            hyperpriors_config=hyperpriors_runtime.resolved_hyperpriors_config,
            hyperpriors_generator=hyperpriors_generator,
            hyperpriors_effective_builder=hyperpriors_runtime.hyperpriors_effective_builder,
            hyperpriors_llm_runtime_config=hyperpriors_runtime.hyperpriors_llm_runtime_config,
            hyperpriors_llm_executor=hyperpriors_runtime.hyperpriors_llm_executor,
            generation_telemetry_recorder=(
                search_session.record_generation_telemetry_extension
            ),
            evaluation_timeout_s=evaluation_timeout_s,
            evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
            max_generations=resolved_max_generations,
            search_timeout_s=resolved_search_timeout_s,
        )

        metric_modules = tuple(
            dict.fromkeys(
                [
                    *(s.module for s in prepared.objectives),
                    *(s.module for s in prepared.observables),
                ]
            )
        )
        io = EvaluationIOConfig(run_root=root)
        default_executor = automl.default_executor
        if (
            evaluator is None
            and executor is None
            and default_executor is None
            and automl.default_evaluator is None
        ):
            default_executor = ProcessExecutor(
                log_queue=search_session.log_queue,
                log_level=search_session.level,
            )
        resolved_evaluator, evaluation_metadata = runtime_factories.resolve_evaluator(
            default_evaluator=automl.default_evaluator,
            default_executor=default_executor,
            default_evaluation_mode=automl.default_evaluation_mode,
            default_n_folds=automl.default_n_folds,
            default_test_size=automl.default_test_size,
            default_evaluation_stratify=automl.default_evaluation_stratify,
            default_evaluation_timeout_s=automl.default_evaluation_timeout_s,
            default_evaluation_memory_limit_bytes=automl.default_evaluation_memory_limit_bytes,
            default_evaluation_log_artifacts=resolved_default_log_artifacts,
            evaluator=evaluator,
            executor=executor,
            evaluation_mode=evaluation_mode,
            n_folds=n_folds,
            test_size=test_size,
            stratify=stratify,
            validation_start=validation_start,
            evaluation_timeout_s=evaluation_timeout_s,
            evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
            evaluation_log_artifacts=evaluation_log_artifacts,
            random_state=resolved_random_state,
            metric_modules=metric_modules,
            io=io,
            num_rows=len(prepared.data),
        )

        metadata_path = runtime_metadata.persist_search_space_metadata(
            run_root=root,
            run_id=rid,
            metadata=search_space_metadata,
        )
        run_config_metadata = build_run_config_metadata(
            run_id=rid,
            objective_names=[spec.name for spec in prepared.objectives],
            maximize=[bool(spec.maximize) for spec in prepared.objectives],
            max_generations=resolved_max_generations,
            max_evaluations=resolved_max_evaluations,
            search_timeout_s=resolved_search_timeout_s,
            random_state=resolved_random_state,
            search_metadata=search_metadata,
            evaluation_metadata=evaluation_metadata,
            search_session_level=search_session.level,
            resolved_search_log_mode=resolved_search_log_mode,
            effective_search_log_mode=search_session.state.mode,
            resolved_search_tty_policy=resolved_search_tty_policy,
            effective_search_tty_policy=search_session.effective_tty_policy,
            observability_payload=resolved_observability.to_dict(),
            telemetry_mode=search_session.telemetry_mode,
            telemetry_sinks=search_session.telemetry_sinks,
            telemetry_snapshot_period_s=search_session.telemetry_snapshot_period_s,
            telemetry_hypervolume_reference=search_session.telemetry_hypervolume_reference,
            telemetry_emit_periodic_snapshots=(
                search_session.telemetry_emit_periodic_snapshots
            ),
            external_config_payload=runtime_config_resolver.resolved_config_export_payload(
                hyperpriors_runtime.resolved_external_config
            ),
        )
        run_config_path = runtime_metadata.persist_run_config_metadata(
            run_root=root,
            run_id=rid,
            metadata=run_config_metadata,
        )

        store = EvidenceStore(evidence_root)
        search_execution_started = True
        results = run_search_algorithm(
            search_algorithm=resolved_search_algorithm,
            state=state,
            evaluator=resolved_evaluator,
            max_generations=resolved_max_generations,
            max_evaluations=resolved_max_evaluations,
            search_timeout_s=resolved_search_timeout_s,
            persistence=store,
        )
        state_snapshot = search_session.state
        terminal_generation = state_snapshot.current_generation
        terminal_reason = runtime_stop_conditions.resolve_termination_reason(
            explicit_reason=runtime_search_runner.read_search_termination_reason(
                resolved_search_algorithm
            ),
            stop_requested=search_session.should_stop,
            max_generations=resolved_max_generations,
            current_generation=state_snapshot.current_generation,
            total_evaluated=state_snapshot.total_evaluated,
            max_evaluations=resolved_max_evaluations,
            elapsed_s=state_snapshot.elapsed_s,
            search_timeout_s=resolved_search_timeout_s,
        )
        if terminal_reason == "error":
            raise RuntimeError(
                "Search algorithm reported termination_reason='error' "
                "without raising an exception."
            )
    except BaseException as exc:
        terminal_reason = "error"
        terminal_error_message = f"{type(exc).__name__}: {exc}"
        terminal_generation = search_session.state.current_generation
        caught_error = exc
        should_wrap_error = search_execution_started
        try:
            search_session.emit_error(
                message=terminal_error_message,
                generation=terminal_generation,
                category="ERROR",
            )
        except BaseException:
            pass

    terminal = build_terminal_outcome(
        termination_reason=terminal_reason,
        error_message=terminal_error_message,
    )

    search_session.finalize_run(
        results=results,
        generation=terminal_generation,
        termination_reason=terminal.termination_reason,
        error_message=terminal.error_message,
    )
    final_state = search_session.state
    metadata_path, search_registry_manifest_path, run_config_path = (
        ensure_metadata_files(
            run_root=root,
            run_id=rid,
            search_space_metadata=search_space_metadata,
            search_space_metadata_path=metadata_path,
            search_registry_manifest=search_registry_manifest,
            search_registry_manifest_path=search_registry_manifest_path,
            run_config_metadata=run_config_metadata,
            run_config_metadata_path=run_config_path,
        )
    )

    results_count = (
        int(len(results)) if results is not None else int(final_state.pareto_front_size)
    )
    summary = build_search_summary(
        run_id=rid,
        run_root=root,
        evidence_root=evidence_root,
        artifacts_root=artifacts_root,
        run_config_path=run_config_path,
        state=final_state,
        results_count=results_count,
        terminal=terminal,
    )
    search_summary_path = persist_canonical_search_summary(
        run_root=root, summary=summary
    )

    close_error: BaseException | None = None
    try:
        search_session.close()
    except BaseException as exc:
        close_error = exc
    else:
        # Re-persist so telemetry artifact pointers are refreshed after close side effects.
        summary = build_search_summary(
            run_id=rid,
            run_root=root,
            evidence_root=evidence_root,
            artifacts_root=artifacts_root,
            run_config_path=run_config_path,
            state=final_state,
            results_count=results_count,
            terminal=terminal,
        )
        search_summary_path = persist_canonical_search_summary(
            run_root=root, summary=summary
        )

    outcome = SearchExecutionOutcome(
        run_id=rid,
        run_root=root,
        evidence_root=evidence_root,
        artifacts_root=artifacts_root,
        results=[] if results is None else results,
        search_space_metadata_path=metadata_path,
        run_config_metadata=run_config_metadata,
        run_config_metadata_path=run_config_path,
        search_summary_path=search_summary_path,
        terminal=terminal,
    )

    if close_error is not None and caught_error is None:
        raise RuntimeError(
            "Search session close failed after summary persistence: "
            f"{type(close_error).__name__}: {close_error}"
        ) from close_error

    if caught_error is not None:
        if should_wrap_error and isinstance(caught_error, Exception):
            wrapped = build_search_failed_error(outcome, caught_error)
            raise wrapped from caught_error
        raise caught_error

    return build_search_run(outcome)


def execute_with_optional_ui(
    *,
    search_session: SearchSession,
    run_workflow: SearchWorkflowCallable,
) -> SearchRun:
    """Run workflow directly or via interactive UI worker loop."""

    if search_session.supports_interactive_ui_loop():
        worker_result: SearchRun | None = None
        worker_error: BaseException | None = None

        def _worker() -> None:
            nonlocal worker_result, worker_error
            try:
                worker_result = run_workflow()
            except BaseException as exc:
                worker_error = exc

        worker = Thread(target=_worker, name="hypergoal-search-execution")
        worker.start()

        ui_error: BaseException | None = None
        try:
            search_session.run_interactive_ui_loop()
        except BaseException as exc:
            ui_error = exc
            search_session.request_stop()
        finally:
            worker.join()

        if worker_error is not None:
            raise worker_error
        if ui_error is not None:
            raise ui_error
        if worker_result is None:  # pragma: no cover - defensive
            raise RuntimeError("Search worker completed without a result.")
        return worker_result

    return run_workflow()
