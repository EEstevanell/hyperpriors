from __future__ import annotations

import json
import queue
import signal
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from hypergoal.api.pipeline_codec import PipelineCodec
from hypergoal.examples.official_test_recovery import (
    FAILED_RESULTS_BACKUP_FILENAME,
    OfficialTestRecoveryValidationError,
    RECOVERY_AUDIT_FILENAME,
    _CandidateEvaluationResult,
    _SELECTOR_NON_LLM_APPROACHES,
    _build_classification_dataset_protocol,
    _evaluate_candidate_for_recovery,
    _evaluate_candidate_for_recovery_child,
    _parse_recovery_selector,
    _validate_manifest_matches_ranked_candidates,
    build_recovery_manifest,
    execute_recovery_manifest,
    load_benchmark_dataset_for_suite,
    plan_official_test_recovery,
)
from hypergoal.examples.text_classification_data import (
    TextClassificationBenchmarkDataset,
)
from hypergoal.examples.text_generation_data import TextGenerationBenchmarkDataset


@dataclass(frozen=True, slots=True)
class FakeRuntimeCandidate:
    evaluation_id: str
    generation: int
    fitness: tuple[float, ...]
    pipeline_hash: str
    pipeline_repr: str
    spec: object
    source: str
    official_metrics: dict[str, float] | None = None
    error: str | None = None

    def evaluate(
        self,
        X_train: object | tuple[object, ...],
        y_train: object | None,
        X_test: object | tuple[object, ...],
        y_test: object | None,
        metrics: tuple[str, ...] | list[str] = (),
    ) -> dict[str, float]:
        _ = X_train, y_train, X_test, y_test, metrics
        if self.error is not None:
            raise RuntimeError(self.error)
        assert self.official_metrics is not None
        return dict(self.official_metrics)


class FakeRun:
    def __init__(
        self, run_root: Path, candidates: tuple[FakeRuntimeCandidate, ...]
    ) -> None:
        self.run_root = run_root
        self.artifacts_root = run_root / "artifacts"
        self.evidence_root = run_root / "evidence"
        self.success = True
        self.termination_reason = "max_generations_reached"
        self.error_message = None
        self.search_summary_path = run_root / "meta" / "search_summary.json"
        self.run_config_metadata_path = run_root / "meta" / "run_config.json"
        self._candidates = candidates
        self._run_config_metadata = {
            "run_id": run_root.name,
            "random_state": 42,
            "max_generations": 10,
            "search_timeout_s": 21_600.0,
            "search": {"population_size": 20},
            "evaluation": {
                "mode": "holdout",
                "timeout_s": 900.0,
                "memory_limit_bytes": 1024,
                "n_folds": None,
                "test_size": 0.2,
                "stratify": True,
            },
            "logging": {
                "console_log_level": "INFO",
                "search_log_mode": "interactive",
            },
            "observability": {"telemetry": {"mode": "full"}},
        }

    def top_k(self, k: int) -> list[FakeRuntimeCandidate]:
        return list(self._candidates[:k])

    def load_run_config_metadata(self) -> dict[str, object]:
        return dict(self._run_config_metadata)

    def load_search_summary(self) -> dict[str, object]:
        return {
            "schema_version": "hypergoal.search_summary.v1",
            "total_evaluated": 10,
            "success_count": 10,
            "error_count": 0,
            "pareto_size": 2,
        }


@dataclass(frozen=True, slots=True)
class FakeDataset:
    search_texts: list[str]
    search_labels: list[str]
    official_test_texts: list[str]
    official_test_labels: list[str]
    train_split_names: tuple[str, ...]
    test_split_name: str
    train_includes_eval_split: bool
    task_kind: str | None = None
    validation_texts: list[str] | None = None
    validation_labels: list[str] | None = None
    validation_split_name: str | None = None
    protocol_id: str | None = None
    validation_protocol: dict[str, object] = field(default_factory=dict)

    @property
    def search_inputs(self) -> list[str]:
        return self.search_texts

    @property
    def search_targets(self) -> list[str]:
        return self.search_labels

    @property
    def official_test_inputs(self) -> list[str]:
        return self.official_test_texts

    @property
    def official_test_targets(self) -> list[str]:
        return self.official_test_labels


def _pipeline_spec() -> object:
    return PipelineCodec.spec_from_dict(
        {
            "schema_version": "hypergoal.pipeline_spec.v1",
            "steps": [
                {
                    "module": "test.module",
                    "name": "StepOne",
                    "params": {},
                }
            ],
        }
    )


def _write_failed_results(
    run_root: Path, *, requested_top_k: int = 2, status: str = "failed"
) -> None:
    payload = {
        "status": status,
        "requested_top_k": requested_top_k,
        "completed_count": 0,
        "dataset_protocol": {
            "benchmark_mode": "official_test_withheld",
            "train_split_names": ["train"],
            "test_split_name": "test",
            "train_includes_eval_split": False,
            "search_samples": 2,
            "official_test_samples": 2,
        },
        "metric_names": ["f1_macro", "accuracy"],
        "leaderboard": [],
    }
    (run_root / "official_test_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_manifest(
    run_root: Path,
    *,
    suite: str = "imdb",
    approach: str = "heuristic",
    requested_top_k: int = 2,
    example_name: str = "imdb_experiment_hyperpriors_heuristic",
    official_test_request_source: str | None = None,
    recovery_reason: str | None = None,
) -> Path:
    manifest = {
        "logical_run_id": run_root.name,
        "run_root": str(run_root),
        "suite": suite,
        "approach": approach,
        "profile_name": "recovery-60m",
        "seed": 42,
        "example_name": example_name,
        "requested_top_k": requested_top_k,
        "metric_names": ["f1_macro", "accuracy"],
        "objective_names": ["f1_macro"],
        "dataset_protocol": {
            "benchmark_mode": "official_test_withheld",
            "train_split_names": ["train"],
            "test_split_name": "test",
            "train_includes_eval_split": False,
            "search_samples": 2,
            "official_test_samples": 2,
        },
        "legacy_normalization_actions": [
            {
                "kind": "legacy_vectorizer_ngram_range_list",
                "parameter": "ngram_range",
                "original": [1, 2],
                "normalized": "bigram",
            }
        ],
        "candidates": [
            {
                "requested_rank": index,
                "pipeline_hash": f"hash-{index}",
                "evaluation_id": f"eval-{index}",
                "pipeline_spec": {
                    "schema_version": "hypergoal.pipeline_spec.v1",
                    "steps": [
                        {
                            "module": "test.module",
                            "name": "StepOne",
                            "params": {},
                        }
                    ],
                },
            }
            for index in range(1, requested_top_k + 1)
        ],
    }
    if official_test_request_source is not None:
        manifest["official_test_request_source"] = official_test_request_source
    if recovery_reason is not None:
        manifest["recovery_reason"] = recovery_reason
    manifest_path = run_root / "official_test_recovery_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest_path


def _dataset() -> FakeDataset:
    return FakeDataset(
        search_texts=["good movie", "bad movie"],
        search_labels=["pos", "neg"],
        official_test_texts=["great film", "awful film"],
        official_test_labels=["pos", "neg"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )


def test_load_benchmark_dataset_for_suite_maps_encoder_suite_to_base_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_load_imdb_full(*, include_eval_in_train: bool) -> FakeDataset:
        captured["include_eval_in_train"] = include_eval_in_train
        return _dataset()

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_imdb_full",
        _fake_load_imdb_full,
    )

    dataset = load_benchmark_dataset_for_suite(
        suite="imdb-encoder-finetune",
        dataset_protocol={
            "benchmark_mode": "official_test_withheld",
            "train_split_names": ["train"],
            "test_split_name": "test",
            "train_includes_eval_split": False,
            "search_samples": 2,
            "official_test_samples": 2,
        },
    )

    assert dataset.test_split_name == "test"
    assert captured["include_eval_in_train"] is False


def test_load_benchmark_dataset_for_suite_maps_combined_suite_to_base_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_load_ag_news_benchmark() -> FakeDataset:
        captured["loaded"] = "ag-news"
        return _dataset()

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_ag_news_benchmark",
        _fake_load_ag_news_benchmark,
    )

    dataset = load_benchmark_dataset_for_suite(
        suite="ag-news-combined",
        dataset_protocol={
            "benchmark_mode": "official_test_withheld",
            "train_split_names": ["train"],
            "test_split_name": "test",
            "train_includes_eval_split": False,
            "search_samples": 2,
            "official_test_samples": 2,
        },
    )

    assert dataset.search_inputs == ["good movie", "bad movie"]
    assert dataset.official_test_targets == ["pos", "neg"]
    assert captured["loaded"] == "ag-news"


def test_load_benchmark_dataset_for_suite_accepts_supplemental_classical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_olid_benchmark",
        _dataset,
    )

    dataset = load_benchmark_dataset_for_suite(
        suite="olid",
        dataset_protocol={
            "benchmark_mode": "official_test_withheld",
            "train_split_names": ["train"],
            "test_split_name": "test",
            "train_includes_eval_split": False,
            "search_samples": 2,
            "official_test_samples": 2,
        },
    )

    assert dataset.search_inputs == ["good movie", "bad movie"]
    assert dataset.official_test_targets == ["pos", "neg"]


def test_load_benchmark_dataset_for_suite_accepts_text_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_xsum_benchmark",
        lambda: TextGenerationBenchmarkDataset(
            search_prompts=["prompt-a", "prompt-b"],
            search_targets=["target-a", "target-b"],
            search_reference_sets=[("target-a",), ("target-b",)],
            official_test_prompts=["prompt-c", "prompt-d"],
            official_test_targets=["target-c", "target-d"],
            official_test_reference_sets=[("target-c",), ("target-d",)],
            train_split_names=("train", "validation"),
            test_split_name="test",
            task_kind="summarization",
        ),
    )

    dataset = load_benchmark_dataset_for_suite(
        suite="xsum",
        dataset_protocol={
            "benchmark_mode": "official_test_withheld",
            "dataset_name": "xsum",
            "task_kind": "summarization",
            "train_split_names": ["train", "validation"],
            "test_split_name": "test",
            "search_pool_cap": 1024,
            "official_test_cap": 256,
            "search_samples": 2,
            "official_test_samples": 2,
        },
    )

    assert dataset.search_inputs == ["prompt-a", "prompt-b"]
    assert dataset.official_test_targets == [("target-c",), ("target-d",)]


def test_load_benchmark_dataset_for_suite_uses_full_text_generation_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_squad_v2_benchmark",
        lambda: TextGenerationBenchmarkDataset(
            search_prompts=[f"prompt-{index}" for index in range(2_100)],
            search_targets=[f"target-{index}" for index in range(2_100)],
            search_reference_sets=[
                (f"target-{index}", f"alt-{index}") for index in range(2_100)
            ],
            official_test_prompts=[f"official-prompt-{index}" for index in range(600)],
            official_test_targets=[f"official-target-{index}" for index in range(600)],
            official_test_reference_sets=[
                (f"official-target-{index}", f"official-alt-{index}")
                for index in range(600)
            ],
            train_split_names=("train",),
            test_split_name="validation",
            task_kind="question_answering",
        ),
    )

    dataset = load_benchmark_dataset_for_suite(
        suite="squad-v2",
        dataset_protocol={
            "benchmark_mode": "official_test_withheld",
            "dataset_name": "squad-v2",
            "task_kind": "question_answering",
            "train_split_names": ["train"],
            "test_split_name": "validation",
            "search_pool_cap": None,
            "official_test_cap": None,
            "search_samples": 2_100,
            "official_test_samples": 600,
        },
    )

    assert len(dataset.search_inputs) == 2_100
    assert len(dataset.official_test_inputs) == 600
    assert dataset.official_test_targets[0] == (
        "official-target-0",
        "official-alt-0",
    )


def _patch_candidate_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_evaluate_candidate_for_recovery(
        **kwargs: object,
    ) -> _CandidateEvaluationResult:
        candidate = cast(FakeRuntimeCandidate, kwargs["candidate"])
        if candidate.error is not None:
            return _CandidateEvaluationResult(
                success=False,
                failure_kind="exception",
                error=candidate.error,
            )
        assert candidate.official_metrics is not None
        return _CandidateEvaluationResult(
            success=True,
            metrics=dict(candidate.official_metrics),
        )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._evaluate_candidate_for_recovery",
        _fake_evaluate_candidate_for_recovery,
    )


@dataclass
class _FakeQueue:
    payloads: list[dict[str, object]]

    def get(self, timeout: float) -> dict[str, object]:
        _ = timeout
        if not self.payloads:
            raise queue.Empty
        return self.payloads.pop(0)

    def put(self, payload: dict[str, object]) -> None:
        self.payloads.append(payload)


@dataclass
class _FakeProcess:
    exitcode: int | None
    alive: bool = False

    def start(self) -> None:
        return None

    def join(self, timeout: float | None = None) -> None:
        _ = timeout
        return None

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False


@dataclass
class _FakeContext:
    process: _FakeProcess
    result_queue: _FakeQueue

    def Queue(self) -> _FakeQueue:
        return self.result_queue

    def Process(self, **kwargs: object) -> _FakeProcess:
        _ = kwargs
        return self.process


def test_execute_recovery_manifest_replaces_canonical_artifacts_on_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-heuristic-seed-42"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root)
    manifest_path = _write_manifest(run_root)

    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-2",
                generation=4,
                fitness=(0.9,),
                pipeline_hash="hash-2",
                pipeline_repr="Pipeline(2)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.82, "accuracy": 0.81},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object(), object()],
    )
    _patch_candidate_evaluator(monkeypatch)

    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "completed"
    assert (run_root / FAILED_RESULTS_BACKUP_FILENAME).exists()
    assert (run_root / "summary.json").exists()
    results_payload = json.loads(
        (run_root / "official_test_results.json").read_text(encoding="utf-8")
    )
    assert results_payload["status"] == "completed"
    assert results_payload["completed_count"] == 2
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert audit_payload["status"] == "completed"
    assert audit_payload["profile_name"] == "recovery-60m"
    assert audit_payload["legacy_normalization_actions"][0]["normalized"] == "bigram"
    assert [
        item["pipeline_hash"] for item in audit_payload["recovered_candidates"]
    ] == [
        "hash-1",
        "hash-2",
    ]
    assert audit_payload["invalid_candidates"] == []
    assert audit_payload["selected_ranks"] == [1, 2]


def test_execute_recovery_manifest_allows_reconstructed_missing_results_backup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "sst2-encoder-finetune-hierarchical-seed-42"
    run_root.mkdir(parents=True)
    manifest_path = _write_manifest(
        run_root,
        suite="sst2-encoder-finetune",
        approach="hierarchical",
        requested_top_k=1,
        example_name="sst2_encoder_finetune_experiment_hyperpriors_hierarchical",
        official_test_request_source="reconstructed_from_search_run",
        recovery_reason="missing_official_test_artifacts",
    )
    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object()],
    )
    _patch_candidate_evaluator(monkeypatch)

    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "completed"
    backup_payload = json.loads(
        (run_root / FAILED_RESULTS_BACKUP_FILENAME).read_text(encoding="utf-8")
    )
    assert backup_payload["status"] == "missing"
    assert backup_payload["requested_top_k"] == 1
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert audit_payload["original_failed_status"]["status"] == "missing"
    assert (
        audit_payload["official_test_request_source"] == "reconstructed_from_search_run"
    )
    assert audit_payload["recovery_reason"] == "missing_official_test_artifacts"


def test_evaluate_candidate_for_recovery_returns_metrics_from_child_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_context = _FakeContext(
        process=_FakeProcess(exitcode=0),
        result_queue=_FakeQueue(
            payloads=[{"status": "ok", "metrics": {"accuracy": 0.75}}]
        ),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.multiprocessing.get_context",
        lambda method: fake_context,
    )

    result = _evaluate_candidate_for_recovery(
        candidate=cast(object, object()),
        benchmark_data=_dataset(),
        metric_names=("accuracy",),
        timeout_s=10.0,
    )

    assert result.success is True
    assert result.metrics == {"accuracy": 0.75}


def test_recovery_child_scores_generation_references_with_predict() -> None:
    class _Trained:
        def __init__(self) -> None:
            self.predict_inputs: list[str] = []

        def predict(self, *, X: object) -> list[str]:
            self.predict_inputs = list(cast(list[str], X))
            return ["answer alias", "no answer"]

    class _Candidate:
        def __init__(self) -> None:
            self.refit_payload: tuple[list[str], list[str]] | None = None
            self.trained = _Trained()

        def refit(self, *, X: object, y: object) -> _Trained:
            self.refit_payload = (list(cast(list[str], X)), list(cast(list[str], y)))
            return self.trained

        def evaluate(self, **_kwargs: object) -> dict[str, float]:
            raise AssertionError("generation recovery must not call evaluate()")

    candidate = _Candidate()
    result_queue = _FakeQueue(payloads=[])

    _evaluate_candidate_for_recovery_child(
        candidate=cast(object, candidate),
        search_inputs=["question a", "question b"],
        search_targets=["answer a", ""],
        official_test_inputs=["test a", "test b"],
        official_test_targets=[("wrong", "answer alias"), ("no answer",)],
        task_kind="question_answering",
        metric_names=("squad_token_f1", "squad_exact_match"),
        result_queue=result_queue,
    )

    payload = result_queue.get(timeout=1.0)
    assert payload["status"] == "ok"
    assert payload["metrics"] == {
        "squad_token_f1": 1.0,
        "squad_exact_match": 1.0,
    }
    assert candidate.refit_payload == (
        ["question a", "question b"],
        ["answer a", ""],
    )
    assert candidate.trained.predict_inputs == ["test a", "test b"]


def test_evaluate_candidate_for_recovery_reports_signal_exit_from_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_context = _FakeContext(
        process=_FakeProcess(exitcode=-signal.SIGSEGV),
        result_queue=_FakeQueue(payloads=[]),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.multiprocessing.get_context",
        lambda method: fake_context,
    )

    result = _evaluate_candidate_for_recovery(
        candidate=cast(object, object()),
        benchmark_data=_dataset(),
        metric_names=("accuracy",),
        timeout_s=10.0,
    )

    assert result.success is False
    assert result.failure_kind == "signal"
    assert "SIGSEGV" in cast(str, result.error)


def test_execute_recovery_manifest_keeps_failed_canonical_artifacts_when_candidate_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-heuristic-seed-42"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root)
    manifest_path = _write_manifest(run_root)

    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-2",
                generation=4,
                fitness=(0.9,),
                pipeline_hash="hash-2",
                pipeline_repr="Pipeline(2)",
                spec=_pipeline_spec(),
                source="base",
                error="tfidf replay failed",
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object(), object()],
    )
    _patch_candidate_evaluator(monkeypatch)
    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "failed"
    assert not (run_root / FAILED_RESULTS_BACKUP_FILENAME).exists()
    assert not (run_root / "summary.json").exists()
    results_payload = json.loads(
        (run_root / "official_test_results.json").read_text(encoding="utf-8")
    )
    assert results_payload["status"] == "failed"
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert audit_payload["status"] == "failed"
    assert audit_payload["profile_name"] == "recovery-60m"
    assert audit_payload["invalid_candidates"][0]["evaluation_id"] == "eval-2"
    assert audit_payload["candidate_failures"][0]["evaluation_id"] == "eval-2"


def test_execute_recovery_manifest_skips_invalid_rank_and_takes_next_successful_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-heuristic-seed-42"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root)
    manifest_path = _write_manifest(run_root)

    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.92,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                error="rank-1 invalid",
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-2",
                generation=4,
                fitness=(0.91,),
                pipeline_hash="hash-2",
                pipeline_repr="Pipeline(2)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-3",
                generation=4,
                fitness=(0.90,),
                pipeline_hash="hash-3",
                pipeline_repr="Pipeline(3)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.82, "accuracy": 0.81},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object(), object(), object()],
    )
    _patch_candidate_evaluator(monkeypatch)

    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "completed"
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert [
        item["requested_rank"] for item in audit_payload["recovered_candidates"]
    ] == [
        2,
        3,
    ]
    assert audit_payload["selected_ranks"] == [2, 3]
    assert audit_payload["invalid_candidates"][0]["requested_rank"] == 1
    assert audit_payload["invalid_candidates"][0]["failure_kind"] == "exception"


def test_execute_recovery_manifest_dedupes_pipelines_and_ranks_leaderboard_by_test_score(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "liar-no-hyperpriors-seed-51"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root)
    manifest_path = _write_manifest(run_root)
    # The pinned rank-2 candidate is a second evaluation of the rank-1 pipeline, the
    # shape the recovery must collapse into one leaderboard entry.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["candidates"][1]["pipeline_hash"] = "hash-1"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.92,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.80, "accuracy": 0.81},
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-2",
                generation=5,
                fitness=(0.92,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.80, "accuracy": 0.81},
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-3",
                generation=4,
                fitness=(0.90,),
                pipeline_hash="hash-3",
                pipeline_repr="Pipeline(3)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object(), object(), object()],
    )
    _patch_candidate_evaluator(monkeypatch)

    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "completed"
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert audit_payload["selected_ranks"] == [1, 3]
    assert [
        item["requested_rank"] for item in audit_payload["duplicate_candidates"]
    ] == [2]
    assert audit_payload["duplicate_candidates"][0]["pipeline_hash"] == "hash-1"

    # The recovered leaderboard follows the benchmark ranking (official-test score
    # first), so the validation-best candidate is not automatically rank 1.
    results_payload = json.loads(
        (run_root / "official_test_results.json").read_text(encoding="utf-8")
    )
    leaderboard = results_payload["leaderboard"]
    assert [row["pipeline_hash"] for row in leaderboard] == ["hash-3", "hash-1"]
    assert [row["rank"] for row in leaderboard] == [1, 2]
    summary_payload = json.loads(
        (run_root / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_payload["official_test"]["best_metrics"]["f1_macro"] == 0.83
    assert summary_payload["official_test"]["best_pipeline_hash"] == "hash-3"


def test_validate_manifest_matches_ranked_candidates_compares_candidate_specs() -> None:
    raw_manifest_candidates = [
        {
            "requested_rank": 1,
            "pipeline_hash": "hash-1",
            "evaluation_id": "eval-1",
            "pipeline_spec": {
                "schema_version": "hypergoal.pipeline_spec.v1",
                "steps": [
                    {
                        "module": "test.module",
                        "name": "StepOne",
                        "params": {},
                    }
                ],
            },
        }
    ]
    runtime_candidates = [
        FakeRuntimeCandidate(
            evaluation_id="eval-1",
            generation=4,
            fitness=(0.91,),
            pipeline_hash="hash-1",
            pipeline_repr="Pipeline(1)",
            spec=_pipeline_spec(),
            source="base",
            official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
        )
    ]

    validated = _validate_manifest_matches_ranked_candidates(
        raw_manifest_candidates=raw_manifest_candidates,
        runtime_candidates=cast(list[object], runtime_candidates),
    )

    assert validated == raw_manifest_candidates


def test_execute_recovery_manifest_writes_audit_when_validation_fails_early(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-heuristic-seed-42"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root)
    manifest_path = _write_manifest(run_root)

    mismatched_spec = PipelineCodec.spec_from_dict(
        {
            "schema_version": "hypergoal.pipeline_spec.v1",
            "steps": [
                {
                    "module": "test.module",
                    "name": "DifferentStep",
                    "params": {},
                }
            ],
        }
    )
    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=mismatched_spec,
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-2",
                generation=4,
                fitness=(0.9,),
                pipeline_hash="hash-2",
                pipeline_repr="Pipeline(2)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.82, "accuracy": 0.81},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object(), object()],
    )

    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "failed"
    assert "pipeline_spec" in cast(str, summary["error"])
    assert not (run_root / FAILED_RESULTS_BACKUP_FILENAME).exists()
    assert not (run_root / "summary.json").exists()
    results_payload = json.loads(
        (run_root / "official_test_results.json").read_text(encoding="utf-8")
    )
    assert results_payload["status"] == "failed"
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert audit_payload["status"] == "failed"
    assert audit_payload["candidate_failures"] == []


@pytest.mark.parametrize(
    ("selector", "expected_profile"),
    [
        ("imdb/heuristic", "recovery-60m"),
        ("imdb/no-hyperpriors", "recovery-60m"),
        ("liar/heuristic", "recovery-60m"),
        ("sst2/heuristic", "recovery-90m"),
        ("ag-news/heuristic", "recovery-128g"),
    ],
)
def test_plan_official_test_recovery_assigns_expected_profile_by_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
    expected_profile: str,
) -> None:
    suite, approach = selector.split("/", maxsplit=1)
    project_root = tmp_path
    run_root = project_root / ".hypergoal" / "runs" / f"{suite}-{approach}-seed-42"
    run_root.mkdir(parents=True)
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        lambda **kwargs: {
            "logical_run_id": kwargs["logical_run_id"],
            "run_root": str(run_root),
            "suite": kwargs["suite"],
            "approach": kwargs["approach"],
            "profile_name": expected_profile,
            "seed": 42,
            "example_name": "imdb_experiment_hyperpriors_heuristic",
            "requested_top_k": 2,
            "metric_names": ["f1_macro", "accuracy"],
            "objective_names": ["f1_macro"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "test",
                "train_includes_eval_split": False,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        },
    )

    plan = plan_official_test_recovery(
        selector=selector,
        run_ids=tuple(),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].profile_name == expected_profile
    assert plan.tasks[0].seed == 42
    assert plan.tasks[0].logical_run_id == f"{suite}-{approach}-seed-42"
    assert plan.tasks[0].run_root == run_root


def test_plan_official_test_recovery_keeps_no_hyperpriors_selector_and_seed_in_exclusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    run_root = project_root / ".hypergoal" / "runs" / "imdb-no-hyperpriors-seed-42"
    run_root.mkdir(parents=True)
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        lambda **kwargs: (_ for _ in ()).throw(
            RuntimeError("synthetic manifest failure")
        ),
    )

    plan = plan_official_test_recovery(
        selector="imdb/no-hyperpriors",
        run_ids=tuple(),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 0
    assert len(plan.excluded) == 1
    assert plan.excluded[0]["suite"] == "imdb"
    assert plan.excluded[0]["approach"] == "no-hyperpriors"
    assert plan.excluded[0]["seed"] == 42
    assert plan.excluded[0]["logical_run_id"] == "imdb-no-hyperpriors-seed-42"
    assert plan.excluded[0]["run_root"] == str(run_root)


def test_plan_official_test_recovery_selector_excludes_in_progress_results(
    tmp_path: Path,
) -> None:
    project_root = tmp_path
    run_root = project_root / ".hypergoal" / "runs" / "imdb-heuristic-seed-42"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root, status="in_progress")

    plan = plan_official_test_recovery(
        selector="imdb/heuristic",
        run_ids=tuple(),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 0
    assert len(plan.excluded) == 1
    assert plan.excluded[0]["logical_run_id"] == "imdb-heuristic-seed-42"
    assert "status 'in_progress'" in cast(str, plan.excluded[0]["reason"])
    assert "accepted statuses are 'failed'" in cast(str, plan.excluded[0]["reason"])


def test_plan_official_test_recovery_exact_run_accepts_encoder_requested_top_k_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    run_root = (
        project_root / ".hypergoal" / "runs" / "imdb-encoder-finetune-heuristic-seed-50"
    )
    run_root.mkdir(parents=True)
    captured: dict[str, object] = {}

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 1,
            "metric_names": ["f1_macro", "accuracy"],
            "objective_names": ["f1_macro"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "test",
                "train_includes_eval_split": False,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=("imdb-encoder-finetune-heuristic-seed-50",),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].profile_name == "text-classification-encoder-finetune"
    assert (
        plan.tasks[0].example_name
        == "imdb_encoder_finetune_experiment_hyperpriors_heuristic"
    )
    assert plan.tasks[0].run_root == run_root
    assert captured["enforce_canonical_top_k"] is False
    assert captured["accepted_statuses"] == ("failed", "in_progress")
    assert (
        captured["example_name"]
        == "imdb_encoder_finetune_experiment_hyperpriors_heuristic"
    )


def test_plan_official_test_recovery_exact_run_validation_is_atomic_for_manifest_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "imdb-encoder-finetune-heuristic-seed-50"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    manifest_path = run_root / "official_test_recovery_manifest.json"
    captured_logical_run_ids: list[str] = []

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured_logical_run_ids.append(cast(str, kwargs["logical_run_id"]))
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 1,
            "metric_names": ["f1_macro", "accuracy"],
            "objective_names": ["f1_macro"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "test",
                "train_includes_eval_split": False,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    with pytest.raises(OfficialTestRecoveryValidationError, match="missing-run-id"):
        plan_official_test_recovery(
            selector=None,
            run_ids=(logical_run_id, "missing-run-id"),
            project_root=project_root,
            write_manifests=True,
        )

    assert captured_logical_run_ids == [logical_run_id]
    assert not manifest_path.exists()


def test_plan_official_test_recovery_exact_run_accepts_encoder_hierarchical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    run_root = (
        project_root
        / ".hypergoal"
        / "runs"
        / "imdb-encoder-finetune-hierarchical-seed-42"
    )
    run_root.mkdir(parents=True)
    captured: dict[str, object] = {}

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 1,
            "metric_names": ["f1_macro", "accuracy"],
            "objective_names": ["f1_macro"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "test",
                "train_includes_eval_split": False,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=("imdb-encoder-finetune-hierarchical-seed-42",),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].profile_name == "text-classification-encoder-finetune-llm"
    assert (
        plan.tasks[0].example_name
        == "imdb_encoder_finetune_experiment_hyperpriors_hierarchical"
    )
    assert plan.tasks[0].run_root == run_root
    assert captured["enforce_canonical_top_k"] is False
    assert captured["accepted_statuses"] == ("failed", "in_progress")
    assert captured["profile_name"] == "text-classification-encoder-finetune-llm"
    assert (
        captured["example_name"]
        == "imdb_encoder_finetune_experiment_hyperpriors_hierarchical"
    )


def test_plan_official_test_recovery_exact_run_accepts_combined_hierarchical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "ag-news-combined-hierarchical-seed-43"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    captured: dict[str, object] = {}

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 1,
            "metric_names": ["f1_macro", "accuracy"],
            "objective_names": ["f1_macro"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "test",
                "train_includes_eval_split": False,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=(logical_run_id,),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].profile_name == "text-classification-combined-ag-news-llm"
    assert (
        plan.tasks[0].example_name
        == "ag_news_combined_experiment_hyperpriors_hierarchical"
    )
    assert plan.tasks[0].run_root == run_root
    assert captured["suite"] == "ag-news-combined"
    assert captured["enforce_canonical_top_k"] is False
    assert captured["accepted_statuses"] == ("failed", "in_progress")


def test_plan_official_test_recovery_exact_run_accepts_in_progress_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "ag-news-encoder-finetune-no-hyperpriors-seed-46"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    _write_failed_results(run_root, requested_top_k=1, status="in_progress")
    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=1,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_objective_names",
        lambda path: ["f1_macro"],
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_successful_evidence_by_evaluation_id",
        lambda **kwargs: {
            "eval-1": SimpleNamespace(
                pipeline_json={
                    "algorithms": [
                        {
                            "module": "test.module",
                            "name": "StepOne",
                            "params": {},
                        }
                    ]
                }
            )
        },
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=(logical_run_id,),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].logical_run_id == logical_run_id
    assert plan.tasks[0].profile_name == "text-classification-encoder-finetune-ag-news"


def test_plan_official_test_recovery_exact_run_reconstructs_missing_encoder_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "sst2-encoder-finetune-hierarchical-seed-42"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=1,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_objective_names",
        lambda path: ["f1_macro"],
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_classification_recovery_dataset",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_successful_evidence_by_evaluation_id",
        lambda **kwargs: {
            "eval-1": SimpleNamespace(
                pipeline_json={
                    "algorithms": [
                        {
                            "module": "test.module",
                            "name": "StepOne",
                            "params": {},
                        }
                    ]
                }
            )
        },
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=(logical_run_id,),
        project_root=project_root,
        write_manifests=True,
    )

    manifest_path = run_root / "official_test_recovery_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(plan.tasks) == 1
    assert manifest["requested_top_k"] == 1
    assert manifest["metric_names"] == ["f1_macro", "accuracy"]
    assert manifest["official_test_request_source"] == "reconstructed_from_search_run"
    assert manifest["recovery_reason"] == "missing_official_test_artifacts"
    assert manifest["dataset_protocol"]["dataset_name"] == "sst2"
    assert manifest["candidates"][0]["evaluation_id"] == "eval-1"


def test_plan_official_test_recovery_exact_run_missing_request_rejects_empty_top_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "ag-news-encoder-finetune-hierarchical-seed-42"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    fake_run = FakeRun(run_root, candidates=tuple())

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_objective_names",
        lambda path: ["f1_macro"],
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_classification_recovery_dataset",
        lambda **kwargs: _dataset(),
    )

    with pytest.raises(
        OfficialTestRecoveryValidationError,
        match="manifest-backed top-1 candidate; resubmit search instead",
    ):
        plan_official_test_recovery(
            selector=None,
            run_ids=(logical_run_id,),
            project_root=project_root,
            write_manifests=True,
        )

    assert not (run_root / "official_test_recovery_manifest.json").exists()


def test_plan_official_test_recovery_exact_run_missing_request_rejects_unloadable_top_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "ag-news-encoder-finetune-hierarchical-seed-43"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)

    class _FakeRunWithMissingBestCandidates(FakeRun):
        def top_k(self, k: int) -> list[FakeRuntimeCandidate]:
            _ = k
            raise FileNotFoundError("missing best_candidates.json")

    fake_run = _FakeRunWithMissingBestCandidates(run_root, candidates=tuple())

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_objective_names",
        lambda path: ["f1_macro"],
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_classification_recovery_dataset",
        lambda **kwargs: _dataset(),
    )

    with pytest.raises(
        OfficialTestRecoveryValidationError,
        match="manifest-backed top-1 candidate could not be loaded; resubmit search instead",
    ):
        plan_official_test_recovery(
            selector=None,
            run_ids=(logical_run_id,),
            project_root=project_root,
            write_manifests=True,
        )

    assert not (run_root / "official_test_recovery_manifest.json").exists()


def test_plan_official_test_recovery_exact_run_missing_request_rejects_missing_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "liar-encoder-finetune-hierarchical-seed-42"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=1,
                fitness=(0.91,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_objective_names",
        lambda path: ["f1_macro"],
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_classification_recovery_dataset",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery._load_successful_evidence_by_evaluation_id",
        lambda **kwargs: {},
    )

    with pytest.raises(
        OfficialTestRecoveryValidationError,
        match="missing successful evidence; resubmit search instead",
    ):
        plan_official_test_recovery(
            selector=None,
            run_ids=(logical_run_id,),
            project_root=project_root,
            write_manifests=True,
        )

    assert not (run_root / "official_test_recovery_manifest.json").exists()


def test_build_recovery_manifest_selector_path_still_requires_results_json(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-heuristic-seed-42"
    run_root.mkdir(parents=True)

    with pytest.raises(
        FileNotFoundError, match="Missing existing official-test results"
    ):
        build_recovery_manifest(
            run_root=run_root,
            logical_run_id=run_root.name,
            suite="imdb",
            approach="heuristic",
            seed=42,
            profile_name="recovery-60m",
            example_name="imdb_experiment_hyperpriors_heuristic",
            enforce_canonical_top_k=True,
            accepted_statuses=("failed",),
            allow_missing_official_test_results=False,
        )


def test_plan_official_test_recovery_exact_run_accepts_supplemental_classical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "olid-heuristic-seed-43"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    captured: dict[str, object] = {}

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 2,
            "metric_names": ["f1_macro", "accuracy"],
            "objective_names": ["f1_macro"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "test",
                "train_includes_eval_split": False,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=(logical_run_id,),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].profile_name == "benchmark-15m"
    assert plan.tasks[0].example_name == "olid_experiment_hyperpriors_heuristic"
    assert captured["enforce_canonical_top_k"] is False
    assert captured["accepted_statuses"] == ("failed", "in_progress")


def test_plan_official_test_recovery_exact_run_accepts_text_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    logical_run_id = "xsum-no-hyperpriors-seed-44"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    captured: dict[str, object] = {}

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 1,
            "metric_names": ["rouge_lsum_f1", "rouge1_f1"],
            "objective_names": ["rouge_lsum_f1"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "dataset_name": "xsum",
                "task_kind": "summarization",
                "train_split_names": ["train", "validation"],
                "test_split_name": "test",
                "search_pool_cap": 1024,
                "official_test_cap": 256,
                "search_samples": 1024,
                "official_test_samples": 256,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    plan = plan_official_test_recovery(
        selector=None,
        run_ids=(logical_run_id,),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].profile_name == "text-generation-finetune"
    assert plan.tasks[0].example_name == "xsum_experiment_no_hyperpriors"
    assert captured["enforce_canonical_top_k"] is False
    assert captured["accepted_statuses"] == ("failed", "in_progress")


def test_plan_official_test_recovery_selector_accepts_text_generation_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path
    run_root = project_root / ".hypergoal" / "runs" / "xsum-no-hyperpriors-seed-42"
    run_root.mkdir(parents=True)

    captured: dict[str, object] = {}

    def _fake_build_recovery_manifest(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "logical_run_id": cast(str, kwargs["logical_run_id"]),
            "run_root": str(run_root),
            "suite": cast(str, kwargs["suite"]),
            "approach": cast(str, kwargs["approach"]),
            "profile_name": cast(str, kwargs["profile_name"]),
            "seed": cast(int, kwargs["seed"]),
            "example_name": cast(str, kwargs["example_name"]),
            "requested_top_k": 1,
            "metric_names": ["rouge_lsum_f1", "rouge1_f1"],
            "objective_names": ["rouge_lsum_f1"],
            "dataset_protocol": {
                "benchmark_mode": "official_test_withheld",
                "dataset_name": "xsum",
                "task_kind": "summarization",
                "train_split_names": ["train", "validation"],
                "test_split_name": "test",
                "search_pool_cap": None,
                "official_test_cap": None,
                "search_samples": 2,
                "official_test_samples": 2,
            },
            "candidates": [],
            "legacy_normalization_actions": [],
        }

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.build_recovery_manifest",
        _fake_build_recovery_manifest,
    )

    plan = plan_official_test_recovery(
        selector="xsum/no-hyperpriors",
        run_ids=tuple(),
        project_root=project_root,
        write_manifests=False,
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].logical_run_id == "xsum-no-hyperpriors-seed-42"
    assert plan.tasks[0].profile_name == "text-generation-finetune"
    assert plan.tasks[0].example_name == "xsum_experiment_no_hyperpriors"
    assert captured["enforce_canonical_top_k"] is False


def test_plan_official_test_recovery_exact_run_rejects_completed_results(
    tmp_path: Path,
) -> None:
    project_root = tmp_path
    logical_run_id = "ag-news-encoder-finetune-no-hyperpriors-seed-46"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    run_root.mkdir(parents=True)
    _write_failed_results(run_root, requested_top_k=1, status="completed")

    with pytest.raises(
        OfficialTestRecoveryValidationError,
        match="accepted statuses are 'failed', 'in_progress'",
    ):
        plan_official_test_recovery(
            selector=None,
            run_ids=(logical_run_id,),
            project_root=project_root,
            write_manifests=False,
        )


def test_execute_recovery_manifest_uses_manifest_example_name_for_top_one_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-encoder-finetune-heuristic-seed-50"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root, requested_top_k=1)
    manifest_path = _write_manifest(
        run_root,
        suite="imdb-encoder-finetune",
        approach="heuristic",
        requested_top_k=1,
        example_name="imdb_encoder_finetune_experiment_hyperpriors_heuristic",
    )

    fake_run = FakeRun(
        run_root,
        candidates=(
            FakeRuntimeCandidate(
                evaluation_id="eval-1",
                generation=4,
                fitness=(0.92,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                spec=_pipeline_spec(),
                source="base",
                error="rank-1 invalid",
            ),
            FakeRuntimeCandidate(
                evaluation_id="eval-2",
                generation=4,
                fitness=(0.91,),
                pipeline_hash="hash-2",
                pipeline_repr="Pipeline(2)",
                spec=_pipeline_spec(),
                source="base",
                official_metrics={"f1_macro": 0.83, "accuracy": 0.84},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_text_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_benchmark_dataset_for_suite",
        lambda **kwargs: _dataset(),
    )
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_manifest_candidates",
        lambda **kwargs: [object(), object()],
    )
    _patch_candidate_evaluator(monkeypatch)

    summary = execute_recovery_manifest(manifest_path)

    assert summary["status"] == "completed"
    results_payload = json.loads(
        (run_root / "official_test_results.json").read_text(encoding="utf-8")
    )
    assert results_payload["requested_top_k"] == 1
    assert results_payload["completed_count"] == 1
    summary_payload = json.loads(
        (run_root / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_payload["example"] == (
        "imdb_encoder_finetune_experiment_hyperpriors_heuristic"
    )
    audit_payload = json.loads(
        (run_root / RECOVERY_AUDIT_FILENAME).read_text(encoding="utf-8")
    )
    assert audit_payload["selected_ranks"] == [2]


def test_parse_recovery_selector_accepts_hierarchical_redacted_and_rejects_llm() -> (
    None
):
    assert "hierarchical-redacted" in _SELECTOR_NON_LLM_APPROACHES
    assert _parse_recovery_selector("imdb/hierarchical-redacted") == (
        "imdb",
        "hierarchical-redacted",
    )

    with pytest.raises(
        OfficialTestRecoveryValidationError,
        match="out of scope for official-test recovery",
    ):
        _parse_recovery_selector("imdb/llm")


def _sst2_partitioned_dataset() -> TextClassificationBenchmarkDataset:
    return TextClassificationBenchmarkDataset(
        search_texts=["good movie", "bad movie", "fine film"],
        search_labels=["pos", "neg", "pos"],
        official_test_texts=["great film", "awful film"],
        official_test_labels=["pos", "neg"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=True,
        validation_texts=["nice movie", "dull movie"],
        validation_labels=["pos", "neg"],
        validation_split_name="validation",
        protocol_id="sst2-official-partitions-v1",
    )


def _sst2_partitioned_protocol(**overrides: object) -> dict[str, object]:
    protocol: dict[str, object] = {
        "benchmark_mode": "official_test_withheld",
        "train_split_names": ["train"],
        "test_split_name": "test",
        "train_includes_eval_split": True,
        "search_samples": 5,
        "official_test_samples": 2,
        "protocol_id": "sst2-official-partitions-v1",
        "validation_split_name": "validation",
        "validation_samples": 2,
    }
    protocol.update(overrides)
    return protocol


def test_load_benchmark_dataset_for_suite_refits_sst2_on_train_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_sst2_benchmark",
        _sst2_partitioned_dataset,
    )

    dataset = load_benchmark_dataset_for_suite(
        suite="sst2-combined", dataset_protocol=_sst2_partitioned_protocol()
    )

    assert dataset.search_inputs == [
        "good movie",
        "bad movie",
        "fine film",
        "nice movie",
        "dull movie",
    ]
    assert dataset.search_targets == ["pos", "neg", "pos", "pos", "neg"]
    assert dataset.official_test_inputs == ["great film", "awful film"]
    protocol = _build_classification_dataset_protocol(
        dataset_suite="sst2", dataset=dataset
    )
    assert protocol["search_samples"] == 5
    assert protocol["protocol_id"] == "sst2-official-partitions-v1"
    assert protocol["validation_split_name"] == "validation"
    assert protocol["validation_samples"] == 2


@pytest.mark.parametrize(
    ("persisted_protocol", "mismatched_key"),
    [
        (
            # Superseded train-holdout run: no validation keys were persisted.
            {
                "benchmark_mode": "official_test_withheld",
                "train_split_names": ["train"],
                "test_split_name": "train-holdout",
                "train_includes_eval_split": False,
                "search_samples": 3,
                "official_test_samples": 2,
            },
            "protocol_id",
        ),
        (_sst2_partitioned_protocol(protocol_id="other-protocol"), "protocol_id"),
        (
            _sst2_partitioned_protocol(validation_split_name="dev"),
            "validation_split_name",
        ),
        (_sst2_partitioned_protocol(validation_samples=3), "validation_samples"),
    ],
)
def test_load_benchmark_dataset_for_suite_rejects_mismatched_validation_protocol(
    monkeypatch: pytest.MonkeyPatch,
    persisted_protocol: dict[str, object],
    mismatched_key: str,
) -> None:
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_sst2_benchmark",
        _sst2_partitioned_dataset,
    )

    with pytest.raises(ValueError, match=f"sst2 {mismatched_key} does not match"):
        load_benchmark_dataset_for_suite(
            suite="sst2", dataset_protocol=persisted_protocol
        )


def test_load_benchmark_dataset_for_suite_rejects_validation_keys_without_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_liar_benchmark", _dataset
    )

    with pytest.raises(ValueError, match="liar protocol_id does not match"):
        load_benchmark_dataset_for_suite(
            suite="liar",
            dataset_protocol=_sst2_partitioned_protocol(search_samples=2),
        )


@pytest.mark.parametrize(
    ("suite", "requested_top_k", "accepted"),
    [("sst2", 1, True), ("sst2", 2, False), ("liar", 2, True), ("liar", 1, False)],
)
def test_build_recovery_manifest_selector_enforces_suite_canonical_top_k(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suite: str,
    requested_top_k: int,
    accepted: bool,
) -> None:
    run_root = tmp_path / f"{suite}-heuristic-seed-42"
    run_root.mkdir(parents=True)
    _write_failed_results(run_root, requested_top_k=requested_top_k)

    def _search_run_reached(**_kwargs: object) -> object:
        raise LookupError("top-k guard passed")

    monkeypatch.setattr(
        "hypergoal.examples.official_test_recovery.load_existing_search_run",
        _search_run_reached,
    )

    expected_error: type[Exception] = (
        LookupError if accepted else OfficialTestRecoveryValidationError
    )
    with pytest.raises(expected_error):
        build_recovery_manifest(
            run_root=run_root,
            logical_run_id=run_root.name,
            suite=suite,
            approach="heuristic",
            seed=42,
            profile_name="recovery-90m",
            example_name=f"{suite}_experiment_hyperpriors_heuristic",
            enforce_canonical_top_k=True,
            accepted_statuses=("failed",),
            allow_missing_official_test_results=False,
        )


def test_selector_recovery_accepts_hierarchical_glm() -> None:
    assert "hierarchical-glm" in _SELECTOR_NON_LLM_APPROACHES
    assert _parse_recovery_selector("liar/hierarchical-glm") == (
        "liar",
        "hierarchical-glm",
    )


def test_selector_recovery_accepts_sst2_hierarchical_20b() -> None:
    assert "hierarchical-20b" in _SELECTOR_NON_LLM_APPROACHES
    assert _parse_recovery_selector("sst2/hierarchical-20b") == (
        "sst2",
        "hierarchical-20b",
    )
