"""Manifest-driven recovery for failed benchmark official-test runs."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import queue
import signal
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, cast

from hypergoal.api import SearchRun
import hypergoal.api.runtime.search_summary as runtime_search_summary
from hypergoal.api.inference import PipelineCandidate
from hypergoal.api.pipeline_codec import PipelineCodec
from hypergoal.api.pipeline_replay import normalize_pipeline_step_params_for_replay
from hypergoal.api.search_manifest import load_manifest_candidates
from hypergoal.experiments.catalog import (
    ExperimentSuiteValidationError,
    ExperimentSuiteTask,
    resolve_experiment_run_id,
)
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.evidence.types import PipelineJson
from hypergoal.types import Document, GeneratedText, Prompt, Seq, VectorCategorical

from .benchmark_artifacts import (
    BenchmarkArtifactPaths,
    build_benchmark_summary_payload,
    canonical_benchmark_artifact_paths,
    write_completed_benchmark_artifacts,
)
from .example_utils import extract_search_status
from .experiments.text_classification_experiment_common import (
    resolve_official_test_top_k,
)
from .experiments.text_generation_experiment_common import (
    resolve_text_generation_protocol,
    score_generation_candidate_on_official_test,
)
from .imdb_benchmark import OfficialTestEvaluation, rank_official_test_rows
from .ag_news_data import AG_NEWS_DATASET_DESCRIPTION, load_ag_news_benchmark
from .imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION, load_imdb_full
from .liar_data import LIAR_DATASET_DESCRIPTION, load_liar_benchmark
from .movie_reviews_data import configure_example_runtime, write_json
from .olid_data import load_olid_benchmark
from .squad_v2_data import load_squad_v2_benchmark
from .sst2_data import SST2_DATASET_DESCRIPTION, load_sst2_benchmark
from .text_classification_data import (
    resolve_search_partition,
    validation_partition_protocol,
)
from .trec6_data import load_trec6_benchmark
from .twenty_newsgroups_data import load_twenty_newsgroups_benchmark
from .xsum_data import load_xsum_benchmark

RECOVERY_MANIFEST_FILENAME = "official_test_recovery_manifest.json"
RECOVERY_AUDIT_FILENAME = "official_test_recovery.json"
FAILED_RESULTS_BACKUP_FILENAME = "official_test_results.pre_recovery_failed.json"
_STAGING_DIRNAME = ".official_test_recovery_staging"
_SELECTOR_NON_LLM_APPROACHES = frozenset(
    {
        "no-hyperpriors",
        "heuristic",
        "hierarchical",
        "hierarchical-redacted",
        "hierarchical-20b",
        "hierarchical-glm",
        "hierarchical-nemotron",
        "hierarchical-redacted-nemotron",
    }
)
_CLASSICAL_RECOVERY_PROFILE_BY_SUITE = {
    "imdb": "recovery-60m",
    "liar": "recovery-60m",
    "sst2": "recovery-90m",
    "ag-news": "recovery-128g",
}
_ENCODER_FINETUNE_SUITES = frozenset(
    {
        "imdb-encoder-finetune",
        "liar-encoder-finetune",
        "sst2-encoder-finetune",
        "ag-news-encoder-finetune",
    }
)
_COMBINED_RECOVERY_SUITES = frozenset(
    {
        "imdb-combined",
        "liar-combined",
        "sst2-combined",
        "ag-news-combined",
    }
)
_ENCODER_FINETUNE_RECOVERY_APPROACHES = frozenset(
    {"no-hyperpriors", "heuristic", "hierarchical"}
)
_SUPPLEMENTAL_CLASSICAL_RECOVERY_SUITES = frozenset(
    {"trec-6", "olid", "twenty-newsgroups"}
)
_TEXT_GENERATION_RECOVERY_SUITES = frozenset({"xsum", "squad-v2"})
_TEXT_GENERATION_RECOVERY_APPROACHES = frozenset(
    {"no-hyperpriors", "heuristic", "hierarchical"}
)
_SELECTOR_RECOVERY_SUITES = frozenset(
    set(_CLASSICAL_RECOVERY_PROFILE_BY_SUITE) | set(_TEXT_GENERATION_RECOVERY_SUITES)
)
_SELECTOR_RECOVERABLE_STATUSES = ("failed",)
_EXACT_RUN_RECOVERABLE_STATUSES = ("failed", "in_progress", "completed")
_OFFICIAL_TEST_REQUEST_SOURCE_RESULTS_JSON = "official_test_results_json"
_OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED = "reconstructed_from_search_run"
_MISSING_OFFICIAL_TEST_STATUS = "missing"
_RECOVERY_REASON_MISSING_OFFICIAL_TEST_ARTIFACTS = "missing_official_test_artifacts"
_ENCODER_FINETUNE_OFFICIAL_TEST_TOP_K = 1
_ENCODER_FINETUNE_OFFICIAL_TEST_METRICS = ("f1_macro", "accuracy")
_VALIDATION_PROTOCOL_KEYS = (
    "protocol_id",
    "validation_split_name",
    "validation_samples",
)
_CLASSIFICATION_DATASET_DESCRIPTIONS = {
    "imdb": IMDB_SENTIMENT_DATASET_DESCRIPTION,
    "liar": LIAR_DATASET_DESCRIPTION,
    "sst2": SST2_DATASET_DESCRIPTION,
    "ag-news": AG_NEWS_DATASET_DESCRIPTION,
}


class OfficialTestRecoveryValidationError(ValueError):
    """Raised when a recovery selector or run root is invalid."""


@dataclass(frozen=True, slots=True)
class RecoveryTask:
    """One eligible recovery submission task."""

    selector_leaf: str
    suite: str
    approach: str
    seed: int
    logical_run_id: str
    example_name: str
    run_root: Path
    manifest_path: Path
    slurm_run_dir: Path
    slurm_stdout_path: Path
    slurm_stderr_path: Path
    profile_name: str
    payload_command: tuple[str, ...]
    recovery_kind: str

    def to_dict(self) -> dict[str, object]:
        return {
            "selector_leaf": self.selector_leaf,
            "suite": self.suite,
            "approach": self.approach,
            "seed": self.seed,
            "logical_run_id": self.logical_run_id,
            "example_name": self.example_name,
            "run_root": str(self.run_root),
            "manifest_path": str(self.manifest_path),
            "slurm_run_dir": str(self.slurm_run_dir),
            "slurm_stdout_path": str(self.slurm_stdout_path),
            "slurm_stderr_path": str(self.slurm_stderr_path),
            "profile_name": self.profile_name,
            "payload_command": list(self.payload_command),
            "recovery_kind": self.recovery_kind,
        }


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """Full planning result for one CLI selector."""

    tasks: tuple[RecoveryTask, ...]
    excluded: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class _PlannedRecoveryTask:
    """One validated recovery task plus its not-yet-written manifest."""

    task: RecoveryTask
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class _OfficialTestRequest:
    """Official-test replay request recovered from prior artifacts or search state."""

    requested_top_k: int
    metric_names: list[str]
    dataset_protocol: dict[str, object]
    status: str
    source: str
    recovery_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RecoveryBenchmarkDataset:
    """Benchmark split payload normalized for official-test replay."""

    search_inputs: list[str]
    search_targets: list[str]
    official_test_inputs: list[str]
    official_test_targets: list[str] | list[tuple[str, ...]]
    train_split_names: tuple[str, ...]
    test_split_name: str
    train_includes_eval_split: bool | None
    task_kind: str | None = None
    # `validation_partition_protocol` keys; empty without a predefined
    # validation partition. `search_inputs` then already holds train + validation.
    validation_protocol: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _CandidateEvaluationResult:
    success: bool
    metrics: dict[str, float] | None = None
    failure_kind: str | None = None
    error: str | None = None


def plan_official_test_recovery(
    *,
    selector: str | None,
    run_ids: Sequence[str],
    project_root: Path,
    write_manifests: bool,
) -> RecoveryPlan:
    """Plan manifest-backed recovery tasks for selector or exact-run targeting."""

    normalized_run_ids = _normalize_run_ids(run_ids)
    normalized_selector = selector.strip() if selector is not None else None
    if normalized_selector == "":
        normalized_selector = None

    if normalized_selector is not None and normalized_run_ids:
        raise OfficialTestRecoveryValidationError(
            "Recover-official-test accepts either <selector> or one or more "
            "`--run-id` values, but not both."
        )
    if normalized_selector is None and not normalized_run_ids:
        raise OfficialTestRecoveryValidationError(
            "Recover-official-test requires either <selector> or at least one "
            "`--run-id`."
        )

    if normalized_run_ids:
        return _plan_exact_run_recovery(
            run_ids=normalized_run_ids,
            project_root=project_root,
            write_manifests=write_manifests,
        )

    assert normalized_selector is not None
    return _plan_selector_recovery(
        selector=normalized_selector,
        project_root=project_root,
        write_manifests=write_manifests,
    )


def _plan_selector_recovery(
    *,
    selector: str,
    project_root: Path,
    write_manifests: bool,
) -> RecoveryPlan:
    suite, approach = _parse_recovery_selector(selector)
    selector_leaf = f"{suite}/{approach}"
    run_roots = _discover_selector_run_roots(
        project_root=project_root, suite=suite, approach=approach
    )
    if not run_roots:
        raise OfficialTestRecoveryValidationError(
            f"No run roots found for recovery selector {selector_leaf!r}."
        )

    tasks: list[RecoveryTask] = []
    excluded: list[dict[str, object]] = []
    for run_root in run_roots:
        seed = _extract_seed_from_logical_run_root(
            run_root,
            suite=suite,
            approach=approach,
        )
        logical_run_id = run_root.name
        try:
            experiment_task = resolve_experiment_run_id(
                logical_run_id,
                project_root=project_root,
            )
        except ExperimentSuiteValidationError as exc:
            raise OfficialTestRecoveryValidationError(str(exc)) from exc
        try:
            recovery_task = _plan_manifest_backed_recovery_task(
                experiment_task=experiment_task,
                run_root=run_root,
                profile_name=_resolve_recovery_profile_name(experiment_task),
                write_manifests=write_manifests,
                enforce_canonical_top_k=not _is_text_generation_recovery_suite(
                    experiment_task.suite
                ),
                accepted_statuses=_SELECTOR_RECOVERABLE_STATUSES,
                project_root=project_root,
                allow_missing_official_test_results=False,
            )
        except Exception as exc:
            excluded.append(
                {
                    "selector_leaf": selector_leaf,
                    "suite": suite,
                    "approach": approach,
                    "seed": seed,
                    "logical_run_id": logical_run_id,
                    "run_root": str(run_root),
                    "reason": str(exc),
                }
            )
            continue
        tasks.append(recovery_task)

    return RecoveryPlan(tasks=tuple(tasks), excluded=tuple(excluded))


def _plan_exact_run_recovery(
    *,
    run_ids: tuple[str, ...],
    project_root: Path,
    write_manifests: bool,
) -> RecoveryPlan:
    planned_tasks: list[_PlannedRecoveryTask] = []
    for logical_run_id in run_ids:
        try:
            experiment_task = resolve_experiment_run_id(
                logical_run_id,
                project_root=project_root,
            )
        except ExperimentSuiteValidationError as exc:
            raise OfficialTestRecoveryValidationError(str(exc)) from exc
        _validate_exact_run_support(experiment_task)
        run_root = _logical_run_root(
            project_root=project_root,
            logical_run_id=logical_run_id,
        )
        if not run_root.is_dir():
            raise OfficialTestRecoveryValidationError(
                f"No run root found for logical run id {logical_run_id!r}: {run_root}."
            )
        planned_tasks.append(
            _build_manifest_backed_recovery_task(
                experiment_task=experiment_task,
                run_root=run_root,
                profile_name=_resolve_recovery_profile_name(experiment_task),
                enforce_canonical_top_k=False,
                accepted_statuses=_EXACT_RUN_RECOVERABLE_STATUSES,
                project_root=project_root,
                allow_missing_official_test_results=True,
            )
        )

    if write_manifests:
        for planned_task in planned_tasks:
            _write_recovery_manifest(
                manifest_path=planned_task.task.manifest_path,
                manifest=planned_task.manifest,
            )

    return RecoveryPlan(
        tasks=tuple(planned_task.task for planned_task in planned_tasks),
        excluded=tuple(),
    )


def _logical_run_root(*, project_root: Path, logical_run_id: str) -> Path:
    return project_root / ".hypergoal" / "runs" / logical_run_id


def _plan_manifest_backed_recovery_task(
    *,
    experiment_task: ExperimentSuiteTask,
    run_root: Path,
    profile_name: str,
    write_manifests: bool,
    enforce_canonical_top_k: bool,
    accepted_statuses: tuple[str, ...],
    project_root: Path,
    allow_missing_official_test_results: bool,
) -> RecoveryTask:
    planned_task = _build_manifest_backed_recovery_task(
        experiment_task=experiment_task,
        run_root=run_root,
        profile_name=profile_name,
        enforce_canonical_top_k=enforce_canonical_top_k,
        accepted_statuses=accepted_statuses,
        project_root=project_root,
        allow_missing_official_test_results=allow_missing_official_test_results,
    )
    if write_manifests:
        _write_recovery_manifest(
            manifest_path=planned_task.task.manifest_path,
            manifest=planned_task.manifest,
        )
    return planned_task.task


def _build_manifest_backed_recovery_task(
    *,
    experiment_task: ExperimentSuiteTask,
    run_root: Path,
    profile_name: str,
    enforce_canonical_top_k: bool,
    accepted_statuses: tuple[str, ...],
    project_root: Path,
    allow_missing_official_test_results: bool,
) -> _PlannedRecoveryTask:
    manifest = build_recovery_manifest(
        run_root=run_root,
        logical_run_id=experiment_task.logical_run_id,
        suite=experiment_task.suite,
        approach=experiment_task.approach,
        seed=experiment_task.seed,
        profile_name=profile_name,
        example_name=experiment_task.example_name,
        enforce_canonical_top_k=enforce_canonical_top_k,
        accepted_statuses=accepted_statuses,
        allow_missing_official_test_results=allow_missing_official_test_results,
    )
    manifest_path = run_root / RECOVERY_MANIFEST_FILENAME

    slurm_run_dir = (
        project_root
        / ".hypergoal"
        / "runs"
        / "slurm"
        / experiment_task.suite
        / experiment_task.approach
        / f"seed-{experiment_task.seed}"
        / "recover-official-test"
    )
    return _PlannedRecoveryTask(
        task=RecoveryTask(
            selector_leaf=experiment_task.selector_leaf,
            suite=experiment_task.suite,
            approach=experiment_task.approach,
            seed=experiment_task.seed,
            logical_run_id=experiment_task.logical_run_id,
            example_name=experiment_task.example_name,
            run_root=run_root,
            manifest_path=manifest_path,
            slurm_run_dir=slurm_run_dir,
            slurm_stdout_path=slurm_run_dir / "logs" / "%j.out",
            slurm_stderr_path=slurm_run_dir / "logs" / "%j.err",
            profile_name=profile_name,
            payload_command=(
                "python3",
                "-m",
                "hypergoal.examples.official_test_recovery",
                str(manifest_path),
            ),
            recovery_kind="non_llm_completed_search",
        ),
        manifest=manifest,
    )


def _write_recovery_manifest(
    *, manifest_path: Path, manifest: dict[str, object]
) -> None:
    write_json(manifest_path, manifest)


def build_recovery_manifest(
    *,
    run_root: Path,
    logical_run_id: str,
    suite: str,
    approach: str,
    seed: int,
    profile_name: str,
    example_name: str,
    enforce_canonical_top_k: bool,
    accepted_statuses: tuple[str, ...],
    allow_missing_official_test_results: bool,
) -> dict[str, object]:
    """Build one recovery manifest from an existing recoverable benchmark run root."""

    if approach == "llm":
        raise OfficialTestRecoveryValidationError(
            f"Selector {suite}/llm is out of scope for official-test recovery because search failed."
        )
    if (
        approach not in _SELECTOR_NON_LLM_APPROACHES
        and approach not in _ENCODER_FINETUNE_RECOVERY_APPROACHES
    ):
        raise OfficialTestRecoveryValidationError(
            f"Unsupported recovery approach {approach!r} for {logical_run_id}."
        )

    request = _load_official_test_request_for_recovery(
        run_root=run_root,
        suite=suite,
        logical_run_id=logical_run_id,
        allow_missing_official_test_results=allow_missing_official_test_results,
    )
    request_is_reconstructed_missing = (
        request.status == _MISSING_OFFICIAL_TEST_STATUS
        and request.source == _OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED
    )
    if request.status not in accepted_statuses and not request_is_reconstructed_missing:
        accepted_statuses_text = ", ".join(repr(item) for item in accepted_statuses)
        raise OfficialTestRecoveryValidationError(
            f"Run {logical_run_id} is not eligible for recovery because official_test_results.json "
            f"has status {request.status!r}; accepted statuses are {accepted_statuses_text}."
        )
    if request_is_reconstructed_missing and suite not in _ENCODER_FINETUNE_SUITES:
        raise OfficialTestRecoveryValidationError(
            f"Run {logical_run_id} has a reconstructed missing official-test request, "
            "but missing-artifact recovery is limited to encoder-finetune exact runs."
        )
    canonical_top_k = resolve_official_test_top_k(suite)
    if enforce_canonical_top_k and request.requested_top_k != canonical_top_k:
        raise OfficialTestRecoveryValidationError(
            f"Run {logical_run_id} requested top_k={request.requested_top_k}, but official-test "
            f"recovery only supports the canonical top-{canonical_top_k} {suite} benchmark contract."
        )

    try:
        run = load_existing_search_run(run_root=run_root, suite=suite)
    except Exception as exc:
        if request.source == _OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED:
            raise OfficialTestRecoveryValidationError(
                f"Run {logical_run_id} is not recoverable because the successful "
                "search summary could not be loaded; resubmit search instead."
            ) from exc
        raise
    if not run.success:
        raise OfficialTestRecoveryValidationError(
            f"Run {logical_run_id} is not recoverable because search_summary reports "
            "success=false; resubmit search instead."
        )

    objective_names = _load_objective_names(run.run_config_metadata_path)
    try:
        candidates = run.top_k(request.requested_top_k)
    except Exception as exc:
        if request.source == _OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED:
            raise OfficialTestRecoveryValidationError(
                f"Run {logical_run_id} is not recoverable because the "
                "manifest-backed top-1 candidate could not be loaded; resubmit "
                "search instead."
            ) from exc
        raise
    if len(candidates) != request.requested_top_k:
        if request.source == _OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED:
            raise OfficialTestRecoveryValidationError(
                f"Run {logical_run_id} is not recoverable because search did not "
                "produce a manifest-backed top-1 candidate; resubmit search instead."
            )
        raise OfficialTestRecoveryValidationError(
            f"Run {logical_run_id} has only {len(candidates)} manifest-backed candidates, "
            f"expected {request.requested_top_k}."
        )

    evidence_by_evaluation_id = _load_successful_evidence_by_evaluation_id(
        evidence_root=run.evidence_root
    )
    manifest_candidates: list[dict[str, object]] = []
    all_actions: list[dict[str, object]] = []
    for requested_rank, candidate in enumerate(candidates, start=1):
        evidence = evidence_by_evaluation_id.get(candidate.evaluation_id)
        if evidence is None:
            if request.source == _OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED:
                raise OfficialTestRecoveryValidationError(
                    f"Run {logical_run_id} is not recoverable because the top-1 "
                    f"candidate evaluation_id={candidate.evaluation_id!r} is missing "
                    "successful evidence; resubmit search instead."
                )
            raise OfficialTestRecoveryValidationError(
                f"Missing successful evidence record for evaluation_id={candidate.evaluation_id!r} "
                f"in {logical_run_id}."
            )
        legacy_actions = _collect_pipeline_json_normalization_actions(
            evidence.pipeline_json
        )
        for action in legacy_actions:
            all_actions.append(
                {
                    **action,
                    "requested_rank": int(requested_rank),
                    "evaluation_id": candidate.evaluation_id,
                    "pipeline_hash": candidate.pipeline_hash,
                }
            )
        manifest_candidates.append(
            {
                "requested_rank": int(requested_rank),
                "pipeline_hash": candidate.pipeline_hash,
                "evaluation_id": candidate.evaluation_id,
                "generation": int(candidate.generation),
                "source": str(candidate.source),
                "pipeline_repr": candidate.pipeline_repr,
                "pipeline_spec": PipelineCodec.spec_to_dict(candidate.spec),
                "legacy_normalization_actions": legacy_actions,
            }
        )

    manifest: dict[str, object] = {
        "logical_run_id": logical_run_id,
        "run_root": str(run_root),
        "suite": suite,
        "approach": approach,
        "profile_name": profile_name,
        "seed": int(seed),
        "example_name": example_name,
        "requested_top_k": int(request.requested_top_k),
        "metric_names": request.metric_names,
        "objective_names": objective_names,
        "dataset_protocol": request.dataset_protocol,
        "official_test_request_source": request.source,
        "executor_module": "hypergoal.examples.official_test_recovery",
        "recovery_kind": "non_llm_completed_search",
        "candidates": manifest_candidates,
        "legacy_normalization_actions": all_actions,
    }
    if request.recovery_reason is not None:
        manifest["recovery_reason"] = request.recovery_reason
    return manifest


def execute_recovery_manifest(manifest_path: Path) -> dict[str, object]:
    """Execute one persisted recovery manifest and replace canonical artifacts on success."""

    manifest = _read_json_object(manifest_path, context="recovery manifest")
    run_root = Path(_require_str(manifest.get("run_root"), field="manifest.run_root"))
    logical_run_id = _require_str(
        manifest.get("logical_run_id"), field="manifest.logical_run_id"
    )
    suite = _require_str(manifest.get("suite"), field="manifest.suite")
    profile_name = _require_str(
        manifest.get("profile_name"), field="manifest.profile_name"
    )
    example_name = _require_str(
        manifest.get("example_name"), field="manifest.example_name"
    )
    requested_top_k = _require_positive_int(
        manifest.get("requested_top_k"),
        field="manifest.requested_top_k",
    )
    metric_names = _require_non_empty_str_list(
        manifest.get("metric_names"), field="manifest.metric_names"
    )
    objective_names = _require_non_empty_str_list(
        manifest.get("objective_names"), field="manifest.objective_names"
    )
    dataset_protocol = _require_json_object(
        manifest.get("dataset_protocol"),
        field="manifest.dataset_protocol",
    )
    raw_candidates = manifest.get("candidates")
    if not isinstance(raw_candidates, list) or len(raw_candidates) != requested_top_k:
        raise ValueError(
            "manifest.candidates must be a list whose length matches requested_top_k."
        )

    canonical_paths = canonical_benchmark_artifact_paths(run_root)
    original_failed_results = _load_original_official_test_results_for_recovery(
        results_path=canonical_paths.results_path,
        manifest=manifest,
        requested_top_k=requested_top_k,
        metric_names=metric_names,
        dataset_protocol=dataset_protocol,
    )
    official_test_request_source = _optional_str(
        manifest.get("official_test_request_source"),
        field="manifest.official_test_request_source",
    )
    recovery_reason = _optional_str(
        manifest.get("recovery_reason"), field="manifest.recovery_reason"
    )
    invalid_candidates: list[dict[str, object]] = []
    replacement_steps_completed: list[str] = []
    audit_payload: dict[str, object] = {
        "status": "failed",
        "logical_run_id": logical_run_id,
        "manifest_path": str(manifest_path),
        "run_root": str(run_root),
        "profile_name": profile_name,
        "requested_top_k": requested_top_k,
        "selection_policy": "first_successful_distinct_pipelines_benchmark_ranked",
        "candidate_failures": invalid_candidates,
        "invalid_candidates": invalid_candidates,
        "legacy_normalization_actions": list(
            cast(list[object], manifest.get("legacy_normalization_actions", []))
        ),
        "official_test_request_source": official_test_request_source,
        "recovery_reason": recovery_reason,
        "original_failed_status": {
            "status": original_failed_results.get("status"),
            "completed_count": original_failed_results.get("completed_count"),
            "requested_top_k": original_failed_results.get("requested_top_k"),
        },
        "replacements_completed": replacement_steps_completed,
    }

    try:
        configure_example_runtime()
        run = load_existing_search_run(run_root=run_root, suite=suite)
        run_config_metadata = run.load_run_config_metadata()
        benchmark_data = load_benchmark_dataset_for_suite(
            suite=suite,
            dataset_protocol=dataset_protocol,
        )
        staged_paths = _staged_benchmark_artifact_paths(run_root)
        manifest_records = load_manifest_candidates(evidence_root=run.evidence_root)
        ranked_candidates = run.top_k(len(manifest_records))
        expected_candidates = ranked_candidates[:requested_top_k]
        validated_candidates = _validate_manifest_matches_ranked_candidates(
            raw_manifest_candidates=raw_candidates,
            runtime_candidates=expected_candidates,
        )
    except Exception as exc:
        audit_payload["error"] = (
            "Recovery aborted before official-test evaluation could start: " f"{exc}"
        )
        write_json(run_root / RECOVERY_AUDIT_FILENAME, audit_payload)
        return audit_payload

    manifest_candidate_by_rank = {
        cast(int, candidate["requested_rank"]): candidate
        for candidate in validated_candidates
    }
    evaluation_timeout_s = _require_float(
        _require_json_object(
            run_config_metadata.get("evaluation"), field="run_config.evaluation"
        ).get("timeout_s"),
        field="run_config.evaluation.timeout_s",
    )
    successful_rows: list[OfficialTestEvaluation] = []
    recovered_candidates: list[dict[str, object]] = []
    duplicate_candidates: list[dict[str, object]] = []
    audit_payload["duplicate_candidates"] = duplicate_candidates
    for requested_rank, runtime_candidate in enumerate(ranked_candidates, start=1):
        if len(successful_rows) >= requested_top_k:
            break

        manifest_candidate = manifest_candidate_by_rank.get(requested_rank)
        if any(
            row.pipeline_hash == runtime_candidate.pipeline_hash
            for row in successful_rows
        ):
            # The same pipeline can appear under several evaluation ids; the
            # leaderboard counts distinct pipelines toward top_k.
            duplicate_candidates.append(
                {
                    "requested_rank": int(requested_rank),
                    "pipeline_hash": runtime_candidate.pipeline_hash,
                    "evaluation_id": runtime_candidate.evaluation_id,
                    "pinned_by_manifest": manifest_candidate is not None,
                }
            )
            continue
        evaluation_result = _evaluate_candidate_for_recovery(
            candidate=runtime_candidate,
            benchmark_data=benchmark_data,
            metric_names=metric_names,
            timeout_s=evaluation_timeout_s,
        )
        if not evaluation_result.success:
            invalid_candidates.append(
                {
                    "requested_rank": int(requested_rank),
                    "pipeline_hash": runtime_candidate.pipeline_hash,
                    "evaluation_id": runtime_candidate.evaluation_id,
                    "failure_kind": evaluation_result.failure_kind,
                    "error": evaluation_result.error,
                    "pinned_by_manifest": manifest_candidate is not None,
                }
            )
            continue

        official_metrics = cast(dict[str, float], evaluation_result.metrics)

        successful_rows.append(
            OfficialTestEvaluation(
                pipeline_hash=runtime_candidate.pipeline_hash,
                pipeline_repr=runtime_candidate.pipeline_repr,
                generation=int(runtime_candidate.generation),
                source=str(runtime_candidate.source),
                evaluation_id=runtime_candidate.evaluation_id,
                search_validation_fitness=tuple(
                    float(value) for value in runtime_candidate.fitness
                ),
                official_test_metrics={
                    metric_name: float(score)
                    for metric_name, score in official_metrics.items()
                },
            )
        )
        recovered_candidates.append(
            {
                "requested_rank": int(requested_rank),
                "pipeline_hash": runtime_candidate.pipeline_hash,
                "evaluation_id": runtime_candidate.evaluation_id,
            }
        )

    if len(successful_rows) != requested_top_k:
        audit_payload["error"] = (
            "Recovery aborted because fewer than the requested number of ranked candidates "
            "completed successfully."
        )
        write_json(run_root / RECOVERY_AUDIT_FILENAME, audit_payload)
        return audit_payload

    # Recovered leaderboards use the benchmark ranking (official-test score first),
    # so summary.official_test.best_metrics has the same meaning as on the normal path.
    ranked_rows = rank_official_test_rows(
        rows=successful_rows, objective_names=objective_names
    )
    results_count = len(manifest_records)
    best_candidate = ranked_candidates[0]
    observables = [name for name in metric_names if name not in set(objective_names)]
    summary_payload = build_benchmark_summary_payload(
        example_name=example_name,
        run_id=_require_str(
            run_config_metadata.get("run_id"), field="run_config.run_id"
        ),
        seed=_require_positive_int(
            run_config_metadata.get("random_state"), field="run_config.random_state"
        ),
        run_root=run_root,
        artifacts_root=run.artifacts_root,
        results_count=results_count,
        best_search_validation_fitness=best_candidate.fitness,
        best_search_pipeline_hash=best_candidate.pipeline_hash,
        max_generations=_require_optional_int(
            run_config_metadata.get("max_generations"),
            field="run_config.max_generations",
        ),
        population_size=_require_positive_int(
            _require_json_object(
                run_config_metadata.get("search"), field="run_config.search"
            ).get("population_size"),
            field="run_config.search.population_size",
        ),
        search_timeout_s=_require_float(
            run_config_metadata.get("search_timeout_s"),
            field="run_config.search_timeout_s",
        ),
        evaluation_timeout_s=evaluation_timeout_s,
        evaluation_memory_limit_bytes=_require_optional_int(
            _require_json_object(
                run_config_metadata.get("evaluation"), field="run_config.evaluation"
            ).get("memory_limit_bytes"),
            field="run_config.evaluation.memory_limit_bytes",
        ),
        console_log_level=_require_json_object(
            run_config_metadata.get("logging"), field="run_config.logging"
        ).get("console_log_level", "INFO"),
        search_log_mode=_require_str(
            _require_json_object(
                run_config_metadata.get("logging"), field="run_config.logging"
            ).get("search_log_mode"),
            field="run_config.logging.search_log_mode",
        ),
        observability=_require_json_object(
            run_config_metadata.get("observability"),
            field="run_config.observability",
        ),
        model_probabilities_artifacts_dir=run.artifacts_root
        / "model_probabilities_raw",
        objectives=objective_names,
        observables=observables,
        evaluation_mode=_require_str(
            _require_json_object(
                run_config_metadata.get("evaluation"), field="run_config.evaluation"
            ).get("mode"),
            field="run_config.evaluation.mode",
        ),
        n_folds=_require_optional_int(
            _require_json_object(
                run_config_metadata.get("evaluation"), field="run_config.evaluation"
            ).get("n_folds"),
            field="run_config.evaluation.n_folds",
        ),
        test_size=_require_optional_float(
            _require_json_object(
                run_config_metadata.get("evaluation"), field="run_config.evaluation"
            ).get("test_size"),
            field="run_config.evaluation.test_size",
        ),
        stratify=_require_json_object(
            run_config_metadata.get("evaluation"), field="run_config.evaluation"
        ).get("stratify"),
        dataset_protocol=dataset_protocol,
        official_test_rows=ranked_rows,
        metric_names=metric_names,
        official_test_top_k=requested_top_k,
        search_status=extract_search_status(run),
        official_results_path=canonical_paths.results_path,
        official_leaderboard_csv_path=canonical_paths.leaderboard_path,
    )

    write_completed_benchmark_artifacts(
        paths=staged_paths,
        dataset_protocol=dataset_protocol,
        metric_names=metric_names,
        requested_top_k=requested_top_k,
        rows=ranked_rows,
        summary_payload=summary_payload,
    )

    backup_path = run_root / FAILED_RESULTS_BACKUP_FILENAME
    replacements = (
        (
            "official_test_results.json",
            staged_paths.results_path,
            canonical_paths.results_path,
        ),
        (
            "official_test_status.json",
            staged_paths.status_path,
            canonical_paths.status_path,
        ),
        (
            "official_test_leaderboard.csv",
            staged_paths.leaderboard_path,
            canonical_paths.leaderboard_path,
        ),
        ("summary.json", staged_paths.summary_path, canonical_paths.summary_path),
    )

    try:
        write_json(backup_path, original_failed_results)
        replacement_steps_completed.append(FAILED_RESULTS_BACKUP_FILENAME)
        for label, staged_path, canonical_path in replacements:
            os.replace(staged_path, canonical_path)
            replacement_steps_completed.append(label)
    except Exception as exc:
        audit_payload["error"] = (
            "Recovery replacement failed after staging canonical artifacts: " f"{exc}"
        )
        audit_payload["status"] = "failed"
        write_json(run_root / RECOVERY_AUDIT_FILENAME, audit_payload)
        raise

    audit_payload.update(
        {
            "status": "completed",
            "recovered_candidates": recovered_candidates,
            "selected_ranks": [
                cast(int, candidate["requested_rank"])
                for candidate in recovered_candidates
            ],
            "summary_path": str(canonical_paths.summary_path),
        }
    )
    write_json(run_root / RECOVERY_AUDIT_FILENAME, audit_payload)
    return audit_payload


def _evaluate_candidate_for_recovery(
    *,
    candidate: PipelineCandidate,
    benchmark_data: RecoveryBenchmarkDataset,
    metric_names: Sequence[str],
    timeout_s: float,
) -> _CandidateEvaluationResult:
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(
        target=_evaluate_candidate_for_recovery_child,
        args=(
            candidate,
            benchmark_data.search_inputs,
            benchmark_data.search_targets,
            benchmark_data.official_test_inputs,
            benchmark_data.official_test_targets,
            benchmark_data.task_kind,
            tuple(metric_names),
            result_queue,
        ),
    )
    process.start()
    process.join(timeout_s)

    if process.is_alive():
        process.terminate()
        process.join()
        return _CandidateEvaluationResult(
            success=False,
            failure_kind="timeout",
            error=f"Candidate evaluation exceeded timeout_s={timeout_s}.",
        )

    if process.exitcode is None:
        return _CandidateEvaluationResult(
            success=False,
            failure_kind="process_error",
            error="Candidate evaluation exited without a final process status.",
        )

    payload = _read_candidate_result_queue(result_queue)
    if process.exitcode != 0:
        if process.exitcode < 0:
            try:
                signal_name = signal.Signals(-process.exitcode).name
            except ValueError:
                signal_name = f"SIG{-process.exitcode}"
            return _CandidateEvaluationResult(
                success=False,
                failure_kind="signal",
                error=f"Candidate evaluation exited by signal {signal_name}.",
            )
        error = "Candidate evaluation subprocess exited non-zero."
        if payload is not None and payload.get("error"):
            error = cast(str, payload["error"])
        return _CandidateEvaluationResult(
            success=False,
            failure_kind="process_error",
            error=error,
        )

    if payload is None:
        return _CandidateEvaluationResult(
            success=False,
            failure_kind="process_error",
            error="Candidate evaluation subprocess produced no result payload.",
        )
    if payload.get("status") != "ok":
        return _CandidateEvaluationResult(
            success=False,
            failure_kind=cast(str, payload.get("failure_kind", "exception")),
            error=cast(str, payload.get("error", "Candidate evaluation failed.")),
        )
    metrics = cast(dict[str, float], payload.get("metrics"))
    return _CandidateEvaluationResult(success=True, metrics=metrics)


def _evaluate_candidate_for_recovery_child(
    candidate: PipelineCandidate,
    search_inputs: list[str],
    search_targets: list[str],
    official_test_inputs: list[str],
    official_test_targets: list[str] | list[tuple[str, ...]],
    task_kind: str | None,
    metric_names: tuple[str, ...],
    result_queue: multiprocessing.queues.Queue[dict[str, object]],
) -> None:
    _configure_recovery_child_environment()
    try:
        if task_kind is None:
            metrics = candidate.evaluate(
                X_train=search_inputs,
                y_train=search_targets,
                X_test=official_test_inputs,
                y_test=official_test_targets,
                metrics=metric_names,
            )
        else:
            metrics = score_generation_candidate_on_official_test(
                candidate=candidate,
                search_prompts=search_inputs,
                search_targets=search_targets,
                official_test_prompts=official_test_inputs,
                official_test_reference_sets=cast(
                    list[tuple[str, ...]],
                    official_test_targets,
                ),
                metric_names=metric_names,
            )
    except Exception as exc:
        result_queue.put(
            {
                "status": "error",
                "failure_kind": "exception",
                "error": f"{exc}\n{traceback.format_exc()}",
            }
        )
        return
    result_queue.put(
        {
            "status": "ok",
            "metrics": {name: float(score) for name, score in metrics.items()},
        }
    )


def _configure_recovery_child_environment() -> None:
    for env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_name] = "1"


def _read_candidate_result_queue(
    result_queue: multiprocessing.queues.Queue[dict[str, object]],
) -> dict[str, object] | None:
    try:
        return cast(dict[str, object], result_queue.get(timeout=1.0))
    except queue.Empty:
        return None


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one persisted recovery manifest."""

    parser = argparse.ArgumentParser(
        description="Execute one official-test recovery manifest."
    )
    parser.add_argument(
        "manifest_path", help="Path to official_test_recovery_manifest.json"
    )
    args = parser.parse_args(argv)

    summary = execute_recovery_manifest(Path(args.manifest_path).expanduser())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def load_existing_text_search_run(run_root: Path) -> SearchRun:
    """Reconstruct a manifest-backed text-classification SearchRun from a run root."""

    return _load_existing_search_run_with_types(
        run_root=run_root,
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
    )


def load_existing_text_generation_search_run(run_root: Path) -> SearchRun:
    """Reconstruct a manifest-backed text-generation SearchRun from a run root."""

    return _load_existing_search_run_with_types(
        run_root=run_root,
        input_types=(Seq[Prompt],),
        output_type=Seq[GeneratedText],
    )


def load_existing_search_run(*, run_root: Path, suite: str) -> SearchRun:
    """Reconstruct a manifest-backed SearchRun with suite-specific semantic types."""

    if _is_text_generation_recovery_suite(suite):
        return load_existing_text_generation_search_run(run_root)
    return load_existing_text_search_run(run_root)


def _load_existing_search_run_with_types(
    *,
    run_root: Path,
    input_types: tuple[type, ...],
    output_type: type,
) -> SearchRun:
    """Reconstruct a manifest-backed SearchRun with explicit runtime types."""

    summary_path = run_root / "meta" / "search_summary.json"
    run_config_path = run_root / "meta" / "run_config.json"
    search_space_path = run_root / "meta" / "search_space.json"

    summary = runtime_search_summary.load_search_summary(summary_path)
    run_config_metadata = _read_json_object(
        run_config_path, context="run config metadata"
    )
    search_space_metadata = _read_json_object(
        search_space_path, context="search space metadata"
    )

    return SearchRun(
        run_id=summary.run_id,
        run_root=run_root,
        evidence_root=Path(summary.artifacts.evidence_root),
        artifacts_root=run_root / "artifacts",
        results=[],
        search_space_metadata=search_space_metadata,
        search_space_metadata_path=search_space_path,
        run_config_metadata=run_config_metadata,
        run_config_metadata_path=run_config_path,
        success=bool(summary.success),
        termination_reason=summary.termination_reason,
        error_message=summary.error_message,
        search_summary_path=summary_path,
        input_types=input_types,
        output_type=output_type,
    )


def load_benchmark_dataset_for_suite(
    *,
    suite: str,
    dataset_protocol: dict[str, object],
) -> RecoveryBenchmarkDataset:
    """Load the benchmark dataset described by the persisted dataset protocol."""

    dataset_suite = _resolve_dataset_suite_name(suite)
    if _is_text_generation_recovery_suite(suite):
        dataset = _load_generation_recovery_dataset(dataset_suite)
    else:
        dataset = _load_classification_recovery_dataset(
            dataset_suite=dataset_suite,
            include_eval_in_train=bool(
                dataset_protocol.get("train_includes_eval_split", False)
            ),
        )

    _validate_dataset_protocol(
        dataset=dataset, dataset_protocol=dataset_protocol, suite=suite
    )
    return dataset


def _load_classification_recovery_dataset(
    *,
    dataset_suite: str,
    include_eval_in_train: bool,
) -> RecoveryBenchmarkDataset:
    if dataset_suite == "imdb":
        dataset = load_imdb_full(include_eval_in_train=include_eval_in_train)
    elif dataset_suite == "liar":
        dataset = load_liar_benchmark()
    elif dataset_suite == "sst2":
        dataset = load_sst2_benchmark()
    elif dataset_suite == "ag-news":
        dataset = load_ag_news_benchmark()
    elif dataset_suite == "trec-6":
        dataset = load_trec6_benchmark()
    elif dataset_suite == "olid":
        dataset = load_olid_benchmark()
    elif dataset_suite == "twenty-newsgroups":
        dataset = load_twenty_newsgroups_benchmark()
    else:
        raise OfficialTestRecoveryValidationError(
            f"Unsupported text-classification benchmark suite {dataset_suite!r}."
        )

    # The official-test refit uses the same rows as search: train + validation.
    partition = resolve_search_partition(dataset)
    return RecoveryBenchmarkDataset(
        search_inputs=partition.texts,
        search_targets=partition.labels,
        official_test_inputs=dataset.official_test_texts,
        official_test_targets=dataset.official_test_labels,
        train_split_names=dataset.train_split_names,
        test_split_name=dataset.test_split_name,
        train_includes_eval_split=dataset.train_includes_eval_split,
        validation_protocol=validation_partition_protocol(dataset),
    )


def _load_generation_recovery_dataset(dataset_suite: str) -> RecoveryBenchmarkDataset:
    resolve_text_generation_protocol(dataset_suite)
    if dataset_suite == "xsum":
        dataset = load_xsum_benchmark()
    elif dataset_suite == "squad-v2":
        dataset = load_squad_v2_benchmark()
    else:
        raise OfficialTestRecoveryValidationError(
            f"Unsupported text-generation benchmark suite {dataset_suite!r}."
        )

    return RecoveryBenchmarkDataset(
        search_inputs=dataset.search_prompts,
        search_targets=dataset.search_targets,
        official_test_inputs=dataset.official_test_prompts,
        official_test_targets=dataset.official_test_reference_sets,
        train_split_names=dataset.train_split_names,
        test_split_name=dataset.test_split_name,
        train_includes_eval_split=None,
        task_kind=dataset.task_kind,
    )


def _resolve_dataset_suite_name(suite: str) -> str:
    if suite in _ENCODER_FINETUNE_SUITES:
        return suite.removesuffix("-encoder-finetune")
    if suite in _COMBINED_RECOVERY_SUITES:
        return suite.removesuffix("-combined")
    return suite


def _validate_dataset_protocol(
    *,
    dataset: RecoveryBenchmarkDataset,
    dataset_protocol: dict[str, object],
    suite: str,
) -> None:
    # Checked first: a run from a superseded data protocol also mismatches on
    # sizes, but this names the actual cause.
    for key in _VALIDATION_PROTOCOL_KEYS:
        persisted = dataset_protocol.get(key)
        current = dataset.validation_protocol.get(key)
        if persisted != current:
            raise ValueError(
                f"{suite} {key} does not match the persisted dataset protocol "
                f"(persisted {persisted!r}, current dataset {current!r}); runs "
                "from a superseded data protocol cannot be recovered."
            )
    expected_search_samples = dataset_protocol.get("search_samples")
    if expected_search_samples is not None and len(
        dataset.search_inputs
    ) != _require_non_negative_int(
        expected_search_samples,
        field=f"{suite}.dataset_protocol.search_samples",
    ):
        raise ValueError(
            f"{suite} search split size does not match the persisted dataset protocol."
        )
    expected_test_samples = dataset_protocol.get("official_test_samples")
    if expected_test_samples is not None and len(
        dataset.official_test_inputs
    ) != _require_non_negative_int(
        expected_test_samples,
        field=f"{suite}.dataset_protocol.official_test_samples",
    ):
        raise ValueError(
            f"{suite} official-test split size does not match the persisted dataset protocol."
        )
    if (
        tuple(dataset_protocol.get("train_split_names", ()))
        != dataset.train_split_names
    ):
        raise ValueError(
            f"{suite} train_split_names do not match the persisted dataset protocol."
        )
    if dataset_protocol.get("test_split_name") != dataset.test_split_name:
        raise ValueError(
            f"{suite} test_split_name does not match the persisted dataset protocol."
        )
    if (
        "train_includes_eval_split" in dataset_protocol
        and dataset.train_includes_eval_split is not None
        and bool(dataset_protocol.get("train_includes_eval_split"))
        != bool(dataset.train_includes_eval_split)
    ):
        raise ValueError(
            f"{suite} train_includes_eval_split does not match the persisted dataset protocol."
        )
    if (
        dataset_protocol.get("task_kind") is not None
        and dataset_protocol.get("task_kind") != dataset.task_kind
    ):
        raise ValueError(
            f"{suite} task_kind does not match the persisted dataset protocol."
        )


def _staged_benchmark_artifact_paths(run_root: Path) -> BenchmarkArtifactPaths:
    staging_root = run_root / _STAGING_DIRNAME
    return BenchmarkArtifactPaths(
        results_path=staging_root / "official_test_results.json",
        status_path=staging_root / "official_test_status.json",
        leaderboard_path=staging_root / "official_test_leaderboard.csv",
        summary_path=staging_root / "summary.json",
    )


def _load_original_official_test_results_for_recovery(
    *,
    results_path: Path,
    manifest: dict[str, object],
    requested_top_k: int,
    metric_names: list[str],
    dataset_protocol: dict[str, object],
) -> dict[str, object]:
    if results_path.exists():
        return _read_json_object(
            results_path, context="failed official_test_results.json"
        )
    if not _manifest_allows_missing_official_test_results(manifest):
        raise FileNotFoundError(
            f"Missing failed official-test results file: {results_path}"
        )
    return {
        "status": _MISSING_OFFICIAL_TEST_STATUS,
        "requested_top_k": requested_top_k,
        "completed_count": 0,
        "dataset_protocol": dataset_protocol,
        "metric_names": metric_names,
        "leaderboard": [],
    }


def _manifest_allows_missing_official_test_results(
    manifest: dict[str, object],
) -> bool:
    return (
        manifest.get("official_test_request_source")
        == _OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED
        and manifest.get("recovery_reason")
        == _RECOVERY_REASON_MISSING_OFFICIAL_TEST_ARTIFACTS
    )


def _load_official_test_request_for_recovery(
    *,
    run_root: Path,
    suite: str,
    logical_run_id: str,
    allow_missing_official_test_results: bool,
) -> _OfficialTestRequest:
    results_path = run_root / "official_test_results.json"
    if results_path.exists():
        return _load_existing_official_test_request(results_path)
    if not allow_missing_official_test_results:
        raise FileNotFoundError(
            f"Missing existing official-test results: {results_path}"
        )
    if suite not in _ENCODER_FINETUNE_SUITES:
        raise OfficialTestRecoveryValidationError(
            f"Run {logical_run_id} is missing official_test_results.json, and "
            "missing-artifact recovery is limited to encoder-finetune exact runs."
        )
    dataset_suite = _resolve_dataset_suite_name(suite)
    dataset = _load_classification_recovery_dataset(
        dataset_suite=dataset_suite,
        include_eval_in_train=False,
    )
    return _OfficialTestRequest(
        requested_top_k=_ENCODER_FINETUNE_OFFICIAL_TEST_TOP_K,
        metric_names=list(_ENCODER_FINETUNE_OFFICIAL_TEST_METRICS),
        dataset_protocol=_build_classification_dataset_protocol(
            dataset_suite=dataset_suite,
            dataset=dataset,
        ),
        status=_MISSING_OFFICIAL_TEST_STATUS,
        source=_OFFICIAL_TEST_REQUEST_SOURCE_RECONSTRUCTED,
        recovery_reason=_RECOVERY_REASON_MISSING_OFFICIAL_TEST_ARTIFACTS,
    )


def _load_existing_official_test_request(results_path: Path) -> _OfficialTestRequest:
    payload = _read_json_object(results_path, context="existing official-test results")
    return _OfficialTestRequest(
        requested_top_k=_require_positive_int(
            payload.get("requested_top_k"),
            field="official_test_results.requested_top_k",
        ),
        metric_names=_require_non_empty_str_list(
            payload.get("metric_names"),
            field="official_test_results.metric_names",
        ),
        dataset_protocol=_require_json_object(
            payload.get("dataset_protocol"),
            field="official_test_results.dataset_protocol",
        ),
        status=_require_str(
            payload.get("status"), field="official_test_results.status"
        ),
        source=_OFFICIAL_TEST_REQUEST_SOURCE_RESULTS_JSON,
    )


def _build_classification_dataset_protocol(
    *,
    dataset_suite: str,
    dataset: RecoveryBenchmarkDataset,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "benchmark_mode": "official_test_withheld",
        "dataset_name": dataset_suite,
        "train_split_names": list(dataset.train_split_names),
        "test_split_name": dataset.test_split_name,
        "train_includes_eval_split": bool(dataset.train_includes_eval_split),
        "search_samples": len(dataset.search_inputs),
        "official_test_samples": len(dataset.official_test_inputs),
        **dataset.validation_protocol,
    }
    dataset_description = _CLASSIFICATION_DATASET_DESCRIPTIONS.get(dataset_suite)
    if dataset_description is not None:
        payload["dataset_description"] = dataset_description
    return payload


def _parse_recovery_selector(selector: str) -> tuple[str, str]:
    parts = selector.strip().strip("/").split("/")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise OfficialTestRecoveryValidationError(
            f"Unknown recovery selector {selector!r}. Select exactly <suite>/<approach>."
        )
    suite, approach = parts[0], parts[1]
    if suite not in _SELECTOR_RECOVERY_SUITES:
        known = ", ".join(sorted(_SELECTOR_RECOVERY_SUITES))
        raise OfficialTestRecoveryValidationError(
            f"Unknown recovery suite {suite!r}. Known suites: {known}."
        )
    if approach == "llm":
        raise OfficialTestRecoveryValidationError(
            f"Selector {suite}/llm is out of scope for official-test recovery because search failed."
        )
    if approach not in _SELECTOR_NON_LLM_APPROACHES:
        known = ", ".join(sorted((*_SELECTOR_NON_LLM_APPROACHES, "llm")))
        raise OfficialTestRecoveryValidationError(
            f"Unknown recovery approach {approach!r}. Known approaches: {known}."
        )
    return suite, approach


def _extract_seed_from_logical_run_root(
    run_root: Path,
    *,
    suite: str,
    approach: str,
) -> int:
    prefix = f"{suite}-{approach}-seed-"
    if not run_root.name.startswith(prefix):
        raise OfficialTestRecoveryValidationError(
            f"Run root name {run_root.name!r} does not match expected logical run id "
            f"layout for {suite}/{approach}."
        )
    seed_suffix = run_root.name[len(prefix) :]
    if not seed_suffix.isdigit():
        raise OfficialTestRecoveryValidationError(
            f"Run root name {run_root.name!r} does not end with an integer seed."
        )
    return int(seed_suffix)


def _discover_selector_run_roots(
    *,
    project_root: Path,
    suite: str,
    approach: str,
) -> list[Path]:
    runs_root = project_root / ".hypergoal" / "runs"
    run_roots = [
        path for path in runs_root.glob(f"{suite}-{approach}-seed-*") if path.is_dir()
    ]
    return sorted(
        run_roots,
        key=lambda path: _extract_seed_from_logical_run_root(
            path,
            suite=suite,
            approach=approach,
        ),
    )


def _normalize_run_ids(run_ids: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_run_id in run_ids:
        candidate = raw_run_id.strip()
        if not candidate:
            raise OfficialTestRecoveryValidationError(
                "Recover-official-test received an empty `--run-id` value."
            )
        if candidate in seen:
            raise OfficialTestRecoveryValidationError(
                f"Duplicate `--run-id` value {candidate!r}."
            )
        seen.add(candidate)
        normalized.append(candidate)
    return tuple(normalized)


def _resolve_recovery_profile_name(experiment_task: ExperimentSuiteTask) -> str:
    if experiment_task.suite in _CLASSICAL_RECOVERY_PROFILE_BY_SUITE:
        return _CLASSICAL_RECOVERY_PROFILE_BY_SUITE[experiment_task.suite]
    return experiment_task.profile_name


def _validate_exact_run_support(experiment_task: ExperimentSuiteTask) -> None:
    if experiment_task.approach == "llm":
        raise OfficialTestRecoveryValidationError(
            f"Exact-run recovery does not support {experiment_task.logical_run_id!r} "
            "because the `llm` approach is out of scope."
        )
    if (
        experiment_task.suite in _CLASSICAL_RECOVERY_PROFILE_BY_SUITE
        or experiment_task.suite in _SUPPLEMENTAL_CLASSICAL_RECOVERY_SUITES
    ):
        if experiment_task.approach not in _SELECTOR_NON_LLM_APPROACHES:
            raise OfficialTestRecoveryValidationError(
                f"Exact-run recovery does not support approach "
                f"{experiment_task.approach!r} for {experiment_task.logical_run_id!r}."
            )
        return
    if experiment_task.suite in _ENCODER_FINETUNE_SUITES:
        if experiment_task.approach not in _ENCODER_FINETUNE_RECOVERY_APPROACHES:
            raise OfficialTestRecoveryValidationError(
                f"Exact-run recovery does not support {experiment_task.logical_run_id!r} "
                "because encoder-finetune recovery is limited to "
                "`no-hyperpriors`, `heuristic`, and `hierarchical` runs."
            )
        return
    if experiment_task.suite in _COMBINED_RECOVERY_SUITES:
        if experiment_task.approach not in _ENCODER_FINETUNE_RECOVERY_APPROACHES:
            raise OfficialTestRecoveryValidationError(
                f"Exact-run recovery does not support {experiment_task.logical_run_id!r} "
                "because combined recovery is limited to `no-hyperpriors`, "
                "`heuristic`, and `hierarchical` runs."
            )
        return
    if experiment_task.suite in _TEXT_GENERATION_RECOVERY_SUITES:
        if experiment_task.approach not in _TEXT_GENERATION_RECOVERY_APPROACHES:
            raise OfficialTestRecoveryValidationError(
                f"Exact-run recovery does not support {experiment_task.logical_run_id!r} "
                "because text-generation recovery is limited to `no-hyperpriors`, "
                "`heuristic`, and `hierarchical` runs."
            )
        return
    raise OfficialTestRecoveryValidationError(
        f"Exact-run recovery does not support suite {experiment_task.suite!r} for "
        f"{experiment_task.logical_run_id!r}."
    )


def _is_text_generation_recovery_suite(suite: str) -> bool:
    return suite in _TEXT_GENERATION_RECOVERY_SUITES


def _load_successful_evidence_by_evaluation_id(
    *, evidence_root: Path
) -> dict[str, object]:
    store = EvidenceStore(evidence_root)
    payload: dict[str, object] = {}
    for generation in store.load_all():
        for evidence in generation.successful:
            payload[evidence.evaluation_id] = evidence
    return payload


def _collect_pipeline_json_normalization_actions(
    pipeline_json: PipelineJson,
) -> list[dict[str, object]]:
    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, list):
        raise ValueError("pipeline_json.algorithms must be a list.")

    actions: list[dict[str, object]] = []
    for index, item in enumerate(algorithms):
        if not isinstance(item, dict):
            raise ValueError(f"pipeline_json.algorithms[{index}] must be an object.")
        module_name = _require_str(
            item.get("module"),
            field=f"pipeline_json.algorithms[{index}].module",
        )
        step_name = _require_str(
            item.get("name"),
            field=f"pipeline_json.algorithms[{index}].name",
        )
        params = _require_json_object(
            item.get("params"),
            field=f"pipeline_json.algorithms[{index}].params",
        )
        _normalized_params, step_actions = normalize_pipeline_step_params_for_replay(
            module_name=module_name,
            step_name=step_name,
            params=cast(dict[str, object], params),
            field=f"pipeline_json.algorithms[{index}].params",
        )
        for action in step_actions:
            actions.append(
                {
                    **action,
                    "step_index": int(index),
                    "module": module_name,
                    "name": step_name,
                }
            )
        actions.extend(
            _collect_nested_descriptor_normalization_actions(
                value=params,
                field=f"pipeline_json.algorithms[{index}].params",
                context={
                    "step_index": int(index),
                    "module": module_name,
                    "name": step_name,
                },
            )
        )
    return actions


def _collect_nested_descriptor_normalization_actions(
    *,
    value: object,
    field: str,
    context: dict[str, object],
) -> list[dict[str, object]]:
    if isinstance(value, list):
        actions: list[dict[str, object]] = []
        for index, item in enumerate(value):
            actions.extend(
                _collect_nested_descriptor_normalization_actions(
                    value=item,
                    field=f"{field}[{index}]",
                    context=context,
                )
            )
        return actions

    if not isinstance(value, dict):
        return []

    descriptor_algorithm = value.get("algorithm")
    descriptor_params = value.get("params")
    if isinstance(descriptor_algorithm, str) and isinstance(descriptor_params, dict):
        module_name, step_name = descriptor_algorithm.rsplit(".", maxsplit=1)
        _normalized_params, step_actions = normalize_pipeline_step_params_for_replay(
            module_name=module_name,
            step_name=step_name,
            params=cast(dict[str, object], descriptor_params),
            field=f"{field}.params",
        )
        actions = [
            {
                **action,
                **context,
                "nested_algorithm": descriptor_algorithm,
            }
            for action in step_actions
        ]
        for key, item in descriptor_params.items():
            actions.extend(
                _collect_nested_descriptor_normalization_actions(
                    value=item,
                    field=f"{field}.params[{key!r}]",
                    context=context,
                )
            )
        return actions

    actions = []
    for key, item in value.items():
        actions.extend(
            _collect_nested_descriptor_normalization_actions(
                value=item,
                field=f"{field}[{key!r}]",
                context=context,
            )
        )
    return actions


def _validate_manifest_matches_ranked_candidates(
    *,
    raw_manifest_candidates: list[object],
    runtime_candidates: Sequence[PipelineCandidate],
) -> list[dict[str, object]]:
    validated: list[dict[str, object]] = []
    for index, (raw_manifest_candidate, runtime_candidate) in enumerate(
        zip(raw_manifest_candidates, runtime_candidates, strict=True)
    ):
        if not isinstance(raw_manifest_candidate, dict):
            raise ValueError(f"manifest.candidates[{index}] must be an object.")
        requested_rank = _require_positive_int(
            raw_manifest_candidate.get("requested_rank"),
            field=f"manifest.candidates[{index}].requested_rank",
        )
        pipeline_hash = _require_str(
            raw_manifest_candidate.get("pipeline_hash"),
            field=f"manifest.candidates[{index}].pipeline_hash",
        )
        evaluation_id = _require_str(
            raw_manifest_candidate.get("evaluation_id"),
            field=f"manifest.candidates[{index}].evaluation_id",
        )
        raw_pipeline_spec = raw_manifest_candidate.get("pipeline_spec")
        if not isinstance(raw_pipeline_spec, dict):
            raise ValueError(
                f"manifest.candidates[{index}].pipeline_spec must be an object."
            )
        manifest_spec = PipelineCodec.spec_from_dict(raw_pipeline_spec)
        runtime_spec = runtime_candidate.spec

        if requested_rank != index + 1:
            raise ValueError(
                f"manifest.candidates[{index}] has requested_rank={requested_rank}, expected {index + 1}."
            )
        if runtime_candidate.pipeline_hash != pipeline_hash:
            raise ValueError(
                f"Manifest candidate mismatch at rank {requested_rank}: expected pipeline_hash "
                f"{pipeline_hash!r}, got {runtime_candidate.pipeline_hash!r}."
            )
        if runtime_candidate.evaluation_id != evaluation_id:
            raise ValueError(
                f"Manifest candidate mismatch at rank {requested_rank}: expected evaluation_id "
                f"{evaluation_id!r}, got {runtime_candidate.evaluation_id!r}."
            )
        if PipelineCodec.spec_to_dict(manifest_spec) != PipelineCodec.spec_to_dict(
            runtime_spec
        ):
            raise ValueError(
                f"Manifest candidate mismatch at rank {requested_rank}: persisted pipeline_spec "
                "does not match the current top-k candidate spec."
            )
        validated.append(raw_manifest_candidate)
    return validated


def _load_objective_names(run_config_metadata_path: Path) -> list[str]:
    payload = _read_json_object(
        run_config_metadata_path,
        context="run config metadata",
    )
    return _require_non_empty_str_list(
        payload.get("objective_names"),
        field="run_config.objective_names",
    )


def _read_json_object(path: Path, *, context: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing {context} file: {path}") from None
    if not isinstance(payload, dict):
        raise ValueError(f"{context} payload must be a JSON object.")
    return payload


def _require_json_object(value: object, *, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object.")
    return dict(value)


def _require_positive_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be an integer >= 1.")
    return int(value)


def _require_non_negative_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be an integer >= 0.")
    return int(value)


def _require_optional_int(value: object, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer or null.")
    return int(value)


def _require_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number.")
    return float(value)


def _require_optional_float(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number or null.")
    return float(value)


def _require_non_empty_str_list(value: object, *, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list of strings.")
    out: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(f"{field}[{index}] must be a non-empty string.")
        out.append(item)
    return out


def _require_str(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _optional_str(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string or null.")
    return value


__all__ = [
    "FAILED_RESULTS_BACKUP_FILENAME",
    "RECOVERY_AUDIT_FILENAME",
    "RECOVERY_MANIFEST_FILENAME",
    "OfficialTestRecoveryValidationError",
    "RecoveryBenchmarkDataset",
    "RecoveryPlan",
    "RecoveryTask",
    "build_recovery_manifest",
    "execute_recovery_manifest",
    "load_benchmark_dataset_for_suite",
    "load_existing_search_run",
    "load_existing_text_generation_search_run",
    "load_existing_text_search_run",
    "main",
    "plan_official_test_recovery",
]


if __name__ == "__main__":
    raise SystemExit(main())
