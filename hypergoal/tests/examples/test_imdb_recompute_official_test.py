from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hypergoal.examples.imdb_data import IMDbBenchmarkDataset
from hypergoal.examples.imdb_recompute_official_test import (
    RECOMPUTED_LEADERBOARD_FILENAME,
    RECOMPUTED_RESULTS_FILENAME,
    main,
    resolve_run_root,
)


@dataclass(frozen=True, slots=True)
class FakeCandidate:
    evaluation_id: str
    generation: int
    fitness: tuple[float, ...]
    pipeline_hash: str
    pipeline_repr: str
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


@dataclass(frozen=True, slots=True)
class FakeRun:
    run_root: Path
    run_config_metadata_path: Path
    candidates: tuple[FakeCandidate, ...]

    def top_k(self, k: int) -> list[FakeCandidate]:
        return list(self.candidates[:k])


def _write_existing_failed_results(run_root: Path) -> None:
    payload = {
        "status": "failed",
        "requested_top_k": 3,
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


def _benchmark_data() -> IMDbBenchmarkDataset:
    return IMDbBenchmarkDataset(
        search_texts=["good movie", "bad movie"],
        search_labels=["pos", "neg"],
        official_test_texts=["great film", "awful film"],
        official_test_labels=["pos", "neg"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )


def test_resolve_run_root_accepts_results_artifact_path(tmp_path: Path) -> None:
    run_root = tmp_path / "imdb-hierarchical-seed-45"
    run_root.mkdir()
    results_path = run_root / "official_test_results.json"
    results_path.write_text("{}", encoding="utf-8")

    assert resolve_run_root(results_path) == run_root


def test_main_writes_recomputed_artifacts_for_mixed_candidate_outcomes(
    monkeypatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "imdb-hierarchical-seed-45"
    meta_root = run_root / "meta"
    meta_root.mkdir(parents=True)
    _write_existing_failed_results(run_root)
    run_config_path = meta_root / "run_config.json"
    run_config_path.write_text(
        json.dumps({"objective_names": ["f1_macro"]}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    fake_run = FakeRun(
        run_root=run_root,
        run_config_metadata_path=run_config_path,
        candidates=(
            FakeCandidate(
                evaluation_id="eval-1",
                generation=8,
                fitness=(0.8870,),
                pipeline_hash="hash-1",
                pipeline_repr="Pipeline(1)",
                source="base",
                official_metrics={"f1_macro": 0.81, "accuracy": 0.82},
            ),
            FakeCandidate(
                evaluation_id="eval-2",
                generation=6,
                fitness=(0.8869,),
                pipeline_hash="hash-2",
                pipeline_repr="Pipeline(2)",
                source="base",
                error="lapack overflow",
            ),
            FakeCandidate(
                evaluation_id="eval-3",
                generation=8,
                fitness=(0.8868,),
                pipeline_hash="hash-3",
                pipeline_repr="Pipeline(3)",
                source="base",
                official_metrics={"f1_macro": 0.79, "accuracy": 0.8},
            ),
        ),
    )

    monkeypatch.setattr(
        "hypergoal.examples.imdb_recompute_official_test.configure_example_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        "hypergoal.examples.imdb_recompute_official_test.load_existing_imdb_search_run",
        lambda path: fake_run,
    )
    monkeypatch.setattr(
        "hypergoal.examples.imdb_recompute_official_test.load_benchmark_dataset_for_protocol",
        lambda dataset_protocol: _benchmark_data(),
    )

    exit_code = main([str(run_root / "official_test_results.json")])

    assert exit_code == 0

    recomputed_results_path = run_root / RECOMPUTED_RESULTS_FILENAME
    recomputed_payload = json.loads(
        recomputed_results_path.read_text(encoding="utf-8")
    )
    assert recomputed_payload["status"] == "failed"
    assert recomputed_payload["completed_count"] == 2
    assert recomputed_payload["attempted_count"] == 3
    assert recomputed_payload["source_run_root"] == str(run_root)
    assert len(recomputed_payload["candidate_failures"]) == 1
    failure = recomputed_payload["candidate_failures"][0]
    assert failure["pipeline_hash"] == "hash-2"
    assert failure["error"] == "lapack overflow"

    leaderboard = recomputed_payload["leaderboard"]
    assert [row["pipeline_hash"] for row in leaderboard] == ["hash-1", "hash-3"]
    assert (run_root / RECOMPUTED_LEADERBOARD_FILENAME).exists()
