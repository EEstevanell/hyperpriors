"""Public AutoML API.

Stage-accurate surface:
- `AutoML.prepare(...)`: normalize data + resolve/validate metrics.
- `AutoML.search(...)`: run optimization from a prepared stage.
- `AutoML.fit(...)`: convenience wrapper that runs `prepare + search`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import uuid
from typing import Callable, Literal, Sequence

from hypergoal.api.inference import PipelineCandidate, TrainedPipeline
import hypergoal.api.runtime.bootstrap as runtime_bootstrap
import hypergoal.api.runtime.factories as runtime_factories
import hypergoal.api.runtime.search_runtime_config as runtime_search_runtime_config
import hypergoal.api.runtime.logging as runtime_logging
import hypergoal.api.runtime.metrics as runtime_metrics
import hypergoal.api.runtime.run_paths as runtime_run_paths
import hypergoal.api.runtime.search_runner as runtime_search_runner
import hypergoal.api.runtime.search_workflow as runtime_search_workflow
import hypergoal.api.runtime.stop_conditions as runtime_stop_conditions
import hypergoal.api.runtime.search_session as runtime_search_session
import hypergoal.api.runtime.search_summary as runtime_search_summary
import hypergoal.api.runtime.workflow_types as runtime_workflow_types
from hypergoal.api.search_manifest import (
    load_manifest_candidates,
    load_objective_metadata,
)
from hypergoal.api.search_run_ops import (
    RankedManifestCandidateRecord,
    rank_manifest_candidates,
    validate_front,
    validate_top_k,
)
from hypergoal.api.data import ParsedFitData, parse_fit_data, to_arrow_datasource
from hypergoal.api.data.validate import validate_fit_semantics
from hypergoal.api.run_config import RunConfig
from hypergoal.core.data import ArrowDataSource
from hypergoal.core.typesystem.base import SemanticType
from hypergoal.config.paths import resolve_hypergoal_home
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.observers import SearchObserver
from hypergoal.observability.search_runtime.model_graph import (
    ModelGraphArtifact,
    build_model_graph_filenames,
    load_model_graph_artifact,
)
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.evidence.types import Generation
from hypergoal.optimization.search.model_updates import (
    ModelDriftSummary,
    ModelUpdateRecord,
    load_model_drift_summaries,
    load_model_update_records,
)
from hypergoal.optimization.search import SearchAlgorithm, SearchResult
from hypergoal.runtime.evaluation import Evaluator
from hypergoal.runtime.evaluation.executor import Executor
from hypergoal.runtime.evaluation.stratification import (
    StratifyMode,
    normalize_stratify_mode,
)

MetricRef = str | Callable[..., float]
EvaluationMode = Literal["cv", "holdout"]
SearchLogMode = runtime_search_runtime_config.SearchLogMode
SearchTTYPolicy = runtime_search_runtime_config.SearchTTYPolicy


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Output of `AutoML.prepare` (pre-search stage)."""

    data: ArrowDataSource
    objectives: list[MetricSpec]
    observables: list[MetricSpec]


@dataclass(frozen=True, slots=True)
class SearchRun:
    """Output of `AutoML.search` / `AutoML.fit` (post-search stage)."""

    run_id: str
    run_root: Path
    evidence_root: Path
    artifacts_root: Path
    results: list[SearchResult]
    search_space_metadata: dict[str, object]
    search_space_metadata_path: Path
    run_config_metadata: dict[str, object]
    run_config_metadata_path: Path
    success: bool
    termination_reason: runtime_stop_conditions.SearchTerminationReason
    error_message: str | None
    search_summary_path: Path
    input_types: tuple[type[SemanticType], ...] = ()
    output_type: type[SemanticType] | None = None

    def load_generations(self) -> list[Generation]:
        """Load all persisted generations."""

        store = EvidenceStore(self.evidence_root)
        return store.load_all()

    def load_search_space_metadata(self) -> dict[str, object]:
        """Load search-space metadata from disk."""

        payload = json.loads(
            self.search_space_metadata_path.read_text(encoding="utf-8")
        )
        if not isinstance(payload, dict):
            raise ValueError("search-space metadata payload must be a JSON object.")
        return payload

    def load_run_config_metadata(self) -> dict[str, object]:
        """Load resolved run configuration metadata from disk."""

        payload = json.loads(self.run_config_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("run-config metadata payload must be a JSON object.")
        return payload

    def load_search_summary(self) -> dict[str, object]:
        """Load canonical terminal status summary from disk."""

        summary = runtime_search_summary.load_search_summary(self.search_summary_path)
        return runtime_search_summary.serialize_search_summary(summary)

    def load_model_updates(self) -> list[ModelUpdateRecord]:
        """Load per-decision model update rows from run artifacts."""

        return load_model_update_records(self.artifacts_root / "model_updates.jsonl")

    def load_model_drift_summaries(self) -> list[ModelDriftSummary]:
        """Load per-generation model drift summaries from run artifacts."""

        return load_model_drift_summaries(
            self.artifacts_root / "model_drift_summary.jsonl"
        )

    def load_model_graph(
        self,
        generation: int,
        *,
        mode: Literal["overlay", "space", "explored"] = "overlay",
    ) -> ModelGraphArtifact:
        """Load model graph artifact for a specific generation."""

        filenames = build_model_graph_filenames(
            generation=int(generation),
            graph_mode=mode,
        )
        return load_model_graph_artifact(self.artifacts_root / filenames["json"])

    def best(self) -> PipelineCandidate:
        """Return the top-ranked manifest-backed successful candidate."""

        return self.top_k(1)[0]

    def top_k(self, k: int) -> list[PipelineCandidate]:
        """Return top-k manifest-backed successful candidates."""

        validate_top_k(k)
        ranked, objective_names = self._rank_manifest_candidates()
        return [
            self._to_pipeline_candidate(item, objective_names=objective_names)
            for item in ranked[: min(k, len(ranked))]
        ]

    def pareto(self, front: int = 1) -> list[PipelineCandidate]:
        """Return candidates that belong to a specific Pareto front."""

        validate_front(front)
        ranked, objective_names = self._rank_manifest_candidates()
        max_front = max(item.front for item in ranked)
        if front > max_front:
            raise ValueError(f"front must be between 1 and {max_front} (got {front}).")
        selected = [item for item in ranked if item.front == front]
        return [
            self._to_pipeline_candidate(item, objective_names=objective_names)
            for item in selected
        ]

    def refit_best(
        self,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
        y: object | None = None,
    ) -> TrainedPipeline:
        """Refit the best manifest-backed candidate on user-provided data."""

        return self.best().refit(*inputs, X=X, y=y)

    def refit_top_k(
        self,
        k: int,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
        y: object | None = None,
    ) -> list[TrainedPipeline]:
        """Refit top-k manifest-backed candidates on user-provided data."""

        return [candidate.refit(*inputs, X=X, y=y) for candidate in self.top_k(k)]

    def _rank_manifest_candidates(
        self,
    ) -> tuple[list[RankedManifestCandidateRecord], tuple[str, ...]]:
        records = load_manifest_candidates(evidence_root=self.evidence_root)
        objective_names, maximize = load_objective_metadata(
            run_config_metadata_path=self.run_config_metadata_path
        )
        ranked = rank_manifest_candidates(records=records, maximize=maximize)
        if not ranked:
            raise ValueError(
                "No successful evidence records available for manifest-backed selection."
            )
        return ranked, objective_names

    def _to_pipeline_candidate(
        self,
        ranked_record: RankedManifestCandidateRecord,
        *,
        objective_names: tuple[str, ...],
    ) -> PipelineCandidate:
        input_types, output_type = self._require_runtime_types()
        record = ranked_record.candidate
        return PipelineCandidate(
            evaluation_id=record.evaluation_id,
            generation=record.generation,
            fitness=record.fitness,
            front=ranked_record.front,
            pipeline_hash=record.pipeline_hash,
            pipeline_repr=record.pipeline_repr,
            spec=record.spec,
            source=record.source,
            _input_types=input_types,
            _output_type=output_type,
            _default_metric_names=objective_names,
        )

    def _require_runtime_types(
        self,
    ) -> tuple[tuple[type[SemanticType], ...], type[SemanticType]]:
        if not self.input_types:
            raise ValueError(
                "SearchRun is missing runtime input_types context for inference APIs."
            )
        if self.output_type is None:
            raise ValueError(
                "SearchRun is missing runtime output_type context for inference APIs."
            )
        return self.input_types, self.output_type


class SearchRunFailedError(RuntimeError):
    """Typed terminal search failure with attached failed-run metadata."""

    def __init__(
        self,
        *,
        run: SearchRun,
        cause_type: str,
        cause_message: str,
    ) -> None:
        self.run = run
        self.cause_type = cause_type
        self.cause_message = cause_message
        super().__init__(
            f"Search run {run.run_id!r} failed with {cause_type}: {cause_message}"
        )


@dataclass(frozen=True, slots=True)
class AutoML:
    """AutoML entry point with stage-accurate public API names."""

    input_types: Sequence[type[SemanticType]]
    output_type: type[SemanticType]
    default_search_algorithm: SearchAlgorithm | None = None
    default_max_generations: int = 10
    default_population_size: int = 20
    default_selection_ratio: float = 0.2
    default_epsilon_greed: float = 0.1
    default_learning_factor: float = 0.3
    default_random_state: int | None = None
    default_search_observers: Sequence[SearchObserver] | None = None
    default_evaluator: Evaluator | None = None
    default_executor: Executor | None = None
    default_evaluation_mode: EvaluationMode = "cv"
    default_n_folds: int = 5
    default_test_size: float = 0.2
    default_evaluation_stratify: StratifyMode = "auto"
    default_evaluation_timeout_s: float | None = 300.0
    default_evaluation_memory_limit_bytes: int | None = None
    default_console_log_level: int | str = "INFO"
    default_evaluation_log_artifacts: bool = False
    default_search_log_mode: SearchLogMode = "interactive"
    default_search_tty_policy: SearchTTYPolicy = "auto"

    def __post_init__(self) -> None:
        if not self.input_types:
            raise ValueError("input_types must not be empty.")

        input_types = tuple(self.input_types)
        for t in input_types:
            if not isinstance(t, type) or not issubclass(t, SemanticType):
                raise TypeError(
                    "Each element of input_types must be a SemanticType subclass "
                    f"(got {t!r})."
                )

        counts: dict[type[SemanticType], int] = {}
        for t in input_types:
            counts[t] = counts.get(t, 0) + 1
        duplicates = {t for t, count in counts.items() if count > 1}
        if duplicates:
            dup_str = ", ".join(sorted(repr(t) for t in duplicates))
            raise ValueError(
                "Duplicate semantic types in input_types are not supported "
                f"(got duplicates: {dup_str})."
            )

        if not isinstance(self.output_type, type) or not issubclass(
            self.output_type, SemanticType
        ):
            raise TypeError(
                "output_type must be a SemanticType subclass "
                f"(got {self.output_type!r})."
            )

        object.__setattr__(self, "input_types", input_types)
        object.__setattr__(
            self,
            "default_search_observers",
            tuple(self.default_search_observers or ()),
        )

        if self.default_max_generations <= 0:
            raise ValueError("default_max_generations must be >= 1.")
        if self.default_population_size <= 0:
            raise ValueError("default_population_size must be >= 1.")
        if not (0.0 < self.default_selection_ratio <= 1.0):
            raise ValueError("default_selection_ratio must be in (0, 1].")
        if not (0.0 <= self.default_epsilon_greed <= 1.0):
            raise ValueError("default_epsilon_greed must be in [0, 1].")
        if not (0.0 <= self.default_learning_factor <= 1.0):
            raise ValueError("default_learning_factor must be in [0, 1].")
        if self.default_evaluation_mode not in ("cv", "holdout"):
            raise ValueError(
                "default_evaluation_mode must be either 'cv' or 'holdout'."
            )
        if self.default_n_folds <= 1:
            raise ValueError("default_n_folds must be > 1.")
        if not (0.0 < self.default_test_size < 1.0):
            raise ValueError("default_test_size must be between 0 and 1.")
        normalize_stratify_mode(self.default_evaluation_stratify)
        runtime_logging.resolve_log_level(self.default_console_log_level)
        runtime_search_runtime_config.resolve_search_log_mode(
            self.default_search_log_mode,
            default_mode="plain",
        )
        runtime_search_runtime_config.resolve_search_tty_policy(
            self.default_search_tty_policy,
            default_policy="auto",
        )

    def prepare(
        self,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
        y: object | None = None,
        objectives: Sequence[MetricRef],
        observables: Sequence[MetricRef] | None = None,
    ) -> PreparedRun:
        """Normalize user data and validate metric references."""

        if not objectives:
            raise ValueError("objectives must not be empty.")

        parsed: ParsedFitData = parse_fit_data(
            inputs=inputs,
            X=X,
            y=y,
            n_inputs=len(self.input_types),
        )

        data = to_arrow_datasource(
            parsed,
            input_types=self.input_types,
            output_type=self.output_type,
        )

        validate_fit_semantics(
            data=data,
            input_types=self.input_types,
            output_type=self.output_type,
        )

        objective_specs = runtime_metrics.resolve_metrics(objectives)
        observable_specs = runtime_metrics.resolve_metrics(observables or ())

        available = set(data.schema.semantic_types())
        available.add(self.output_type)

        from hypergoal.metrics import validate_metric_satisfiable

        for spec in objective_specs:
            validate_metric_satisfiable(spec=spec, available_types=available)
        for spec in observable_specs:
            validate_metric_satisfiable(spec=spec, available_types=available)

        return PreparedRun(
            data=data,
            objectives=objective_specs,
            observables=observable_specs,
        )

    def search(
        self,
        prepared: PreparedRun,
        *,
        run: RunConfig | None = None,
    ) -> SearchRun:
        """Run search on a prepared dataset."""

        resolved_run = RunConfig() if run is None else run
        io = resolved_run.io
        search = resolved_run.search
        evaluation = resolved_run.evaluation
        logging = resolved_run.logging

        search_space = search.search_space
        search_algorithm = search.search_algorithm
        max_generations = search.max_generations
        max_evaluations = search.max_evaluations
        search_timeout_s = search.search_timeout_s
        population_size = search.population_size
        selection_ratio = search.selection_ratio
        epsilon_greed = search.epsilon_greed
        learning_factor = search.learning_factor
        random_state = search.random_state

        run_id = io.run_id
        run_root = io.run_root
        delete_existing = io.delete_existing

        evaluator = evaluation.evaluator
        executor = evaluation.executor
        evaluation_mode = evaluation.evaluation_mode
        n_folds = evaluation.n_folds
        test_size = evaluation.test_size
        stratify = evaluation.stratify
        validation_start = evaluation.validation_start
        evaluation_timeout_s = evaluation.evaluation_timeout_s
        evaluation_memory_limit_bytes = evaluation.evaluation_memory_limit_bytes
        evaluation_log_artifacts = evaluation.evaluation_log_artifacts

        console_log_level = logging.console_log_level
        search_log_mode = logging.search_log_mode
        search_tty_policy = logging.search_tty_policy

        observability = resolved_run.observability
        observers = resolved_run.observers
        hyperpriors_generator = resolved_run.hyperpriors.generator

        algorithms, search_space_metadata, search_registry_manifest = (
            runtime_bootstrap.resolve_search_space_or_raise(search_space)
        )
        resolved_random_state = runtime_factories.resolve_random_state(
            default_random_state=self.default_random_state,
            random_state=random_state,
        )
        resolved_max_generations = runtime_factories.resolve_max_generations(
            default_max_generations=self.default_max_generations,
            max_generations=max_generations,
        )
        resolved_max_evaluations = runtime_stop_conditions.resolve_max_evaluations(
            max_evaluations
        )
        resolved_search_timeout_s = runtime_stop_conditions.resolve_search_timeout_s(
            search_timeout_s
        )

        if not isinstance(delete_existing, bool):
            raise TypeError("run.io.delete_existing must be a boolean.")

        rid = (
            runtime_run_paths.validate_run_id(run_id)
            if run_id is not None
            else "run-" + uuid.uuid4().hex
        )
        root = run_root or (resolve_hypergoal_home() / "runs" / rid)
        root = runtime_run_paths.prepare_run_root(
            run_root=Path(root), delete_existing=delete_existing
        )

        evidence_root = root / "evidence"
        artifacts_root = root / "artifacts"
        resolved_console_log_level = (
            self.default_console_log_level
            if console_log_level is None
            else console_log_level
        )
        resolved_search_log_mode = (
            runtime_search_runtime_config.resolve_search_log_mode(
                search_log_mode,
                default_mode=self.default_search_log_mode,
            )
        )
        resolved_search_tty_policy = (
            runtime_search_runtime_config.resolve_search_tty_policy(
                search_tty_policy,
                default_policy=self.default_search_tty_policy,
            )
        )
        resolved_default_log_artifacts = (
            runtime_search_runtime_config.resolve_evaluation_log_artifacts(
                default_value=self.default_evaluation_log_artifacts
            )
        )
        resolved_observability = (
            runtime_search_runtime_config.resolve_search_observability_config(
                observability=observability,
                default_telemetry_mode="basic",
                default_telemetry_sinks=("local",),
                default_telemetry_snapshot_period_s=1.0,
                default_telemetry_hypervolume_reference=None,
                default_model_update_capture_level="compact",
                default_model_update_summary_level="basic",
                default_model_update_top_contexts=20,
                default_model_update_export_to_telemetry=True,
            )
        )
        search_session = runtime_search_session.SearchSession.start(
            run_id=rid,
            run_root=root,
            artifacts_root=artifacts_root,
            mode=resolved_search_log_mode,
            level=(
                resolved_console_log_level if resolved_search_log_mode != "off" else 60
            ),
            max_generations=resolved_max_generations,
            max_evaluations=resolved_max_evaluations,
            search_timeout_s=resolved_search_timeout_s,
            tty_policy=resolved_search_tty_policy,
            telemetry_config=resolved_observability.telemetry,
            model_update_capture_level=resolved_observability.model_updates.capture_level,
            model_update_summary_level=resolved_observability.model_updates.summary_level,
            model_update_top_contexts=resolved_observability.model_updates.top_contexts,
            model_update_export_to_telemetry=(
                resolved_observability.model_updates.export_to_telemetry
            ),
        )

        def _build_search_run(
            outcome: runtime_workflow_types.SearchExecutionOutcome,
        ) -> SearchRun:
            return SearchRun(
                run_id=outcome.run_id,
                run_root=outcome.run_root,
                evidence_root=outcome.evidence_root,
                artifacts_root=outcome.artifacts_root,
                results=outcome.results,
                search_space_metadata=search_space_metadata,
                search_space_metadata_path=outcome.search_space_metadata_path,
                run_config_metadata=outcome.run_config_metadata,
                run_config_metadata_path=outcome.run_config_metadata_path,
                success=outcome.terminal.success,
                termination_reason=outcome.terminal.termination_reason,
                error_message=outcome.terminal.error_message,
                search_summary_path=outcome.search_summary_path,
                input_types=tuple(self.input_types),
                output_type=self.output_type,
            )

        def _build_search_failed_error(
            outcome: runtime_workflow_types.SearchExecutionOutcome,
            cause: Exception,
        ) -> BaseException:
            failed_terminal = runtime_workflow_types.TerminalOutcome(
                success=False,
                termination_reason="error",
                error_message=(
                    outcome.terminal.error_message
                    if outcome.terminal.error_message is not None
                    else f"{type(cause).__name__}: {cause}"
                ),
            )
            failed_outcome = runtime_workflow_types.SearchExecutionOutcome(
                run_id=outcome.run_id,
                run_root=outcome.run_root,
                evidence_root=outcome.evidence_root,
                artifacts_root=outcome.artifacts_root,
                results=outcome.results,
                search_space_metadata_path=outcome.search_space_metadata_path,
                run_config_metadata=outcome.run_config_metadata,
                run_config_metadata_path=outcome.run_config_metadata_path,
                search_summary_path=outcome.search_summary_path,
                terminal=failed_terminal,
            )
            failed_run = _build_search_run(failed_outcome)
            return SearchRunFailedError(
                run=failed_run,
                cause_type=type(cause).__name__,
                cause_message=str(cause),
            )

        def _run_workflow() -> SearchRun:
            return runtime_search_workflow.execute_search_workflow(
                automl=self,
                prepared=prepared,
                resolved_run=resolved_run,
                rid=rid,
                root=root,
                evidence_root=evidence_root,
                artifacts_root=artifacts_root,
                algorithms=algorithms,
                search_space_metadata=search_space_metadata,
                search_registry_manifest=search_registry_manifest,
                resolved_random_state=resolved_random_state,
                resolved_max_generations=resolved_max_generations,
                resolved_max_evaluations=resolved_max_evaluations,
                resolved_search_timeout_s=resolved_search_timeout_s,
                resolved_default_log_artifacts=resolved_default_log_artifacts,
                resolved_observability=resolved_observability,
                resolved_search_log_mode=resolved_search_log_mode,
                resolved_search_tty_policy=resolved_search_tty_policy,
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
                search_algorithm=search_algorithm,
                population_size=population_size,
                selection_ratio=selection_ratio,
                epsilon_greed=epsilon_greed,
                learning_factor=learning_factor,
                observers=observers,
                hyperpriors_generator=hyperpriors_generator,
                search_session=search_session,
                run_search_algorithm=runtime_search_runner.run_search_algorithm,
                build_search_run=_build_search_run,
                build_search_failed_error=_build_search_failed_error,
            )

        return runtime_search_workflow.execute_with_optional_ui(
            search_session=search_session,
            run_workflow=_run_workflow,
        )

    def fit(
        self,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
        y: object | None = None,
        objectives: Sequence[MetricRef],
        observables: Sequence[MetricRef] | None = None,
        run: RunConfig | None = None,
    ) -> SearchRun:
        """Convenience path equivalent to `prepare(...)` + `search(...)`."""

        prepared = self.prepare(
            *inputs,
            X=X,
            y=y,
            objectives=objectives,
            observables=observables,
        )
        return self.search(prepared, run=run)
