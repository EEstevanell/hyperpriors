from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from random import Random
from typing import cast

import pytest

from hypergoal.examples import imdb_search_sklearn_nltk as imdb_example
from hypergoal.examples import imdb_search_sklearn_nltk_common as imdb_common
from hypergoal.examples import (
    imdb_search_sklearn_nltk_single_chunk as imdb_single_chunk,
)
from hypergoal.examples import (
    imdb_search_sklearn_nltk_single_chunk_llm as imdb_single_chunk_llm,
)
from hypergoal.examples.imdb_benchmark import OfficialTestEvaluation
from hypergoal.examples.imdb_data import IMDbBenchmarkDataset
from hypergoal.observability import ModelProbabilitiesArtifactObserver
from hypergoal.config.paths import resolve_hypergoal_home
from hypergoal.api.runtime.run_paths import prepare_run_root
from hypergoal.optimization.search.model_probabilities_artifact import (
    MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE,
    load_model_probabilities_raw_payload,
)
from hypergoal.api import SearchSpace


def test_imdb_wrappers_expose_official_test_top_k_parameter() -> None:
    assert (
        "official_test_top_k" in inspect.signature(imdb_example.run_example).parameters
    )
    assert (
        "official_test_top_k"
        in inspect.signature(imdb_single_chunk.run_example).parameters
    )
    assert (
        "official_test_top_k"
        in inspect.signature(imdb_single_chunk_llm.run_example).parameters
    )
    assert imdb_common.DEFAULT_OFFICIAL_TEST_TOP_K == 2


def _synthetic_imdb_dataset() -> IMDbBenchmarkDataset:
    positives = [
        f"A brilliant and uplifting movie with strong acting number {index}."
        for index in range(80)
    ]
    negatives = [
        f"A dull and disappointing movie with weak pacing number {index}."
        for index in range(80)
    ]
    texts = positives + negatives
    labels = (["pos"] * len(positives)) + (["neg"] * len(negatives))

    order = list(range(len(texts)))
    Random(7).shuffle(order)
    shuffled_texts = [texts[index] for index in order]
    shuffled_labels = [labels[index] for index in order]
    return IMDbBenchmarkDataset(
        search_texts=shuffled_texts[:120],
        search_labels=shuffled_labels[:120],
        official_test_texts=shuffled_texts[120:],
        official_test_labels=shuffled_labels[120:],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )


def _collect_raw_artifacts(artifacts_dir: Path) -> list[Path]:
    return sorted(artifacts_dir.glob("model_probabilities.raw.g*.json"))


def _artifact_generations(paths: list[Path]) -> set[int]:
    return {
        int(path.name.removesuffix(".json").split(".g", maxsplit=1)[1])
        for path in paths
    }


def _read_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _official_row(
    *,
    pipeline_hash: str,
    evaluation_id: str,
    official_test_metrics: dict[str, float],
    search_validation_fitness: tuple[float, ...] = (0.75,),
) -> OfficialTestEvaluation:
    return OfficialTestEvaluation(
        pipeline_hash=pipeline_hash,
        pipeline_repr=f"Pipeline<{pipeline_hash}>()",
        generation=0,
        source="base",
        evaluation_id=evaluation_id,
        search_validation_fitness=search_validation_fitness,
        official_test_metrics=official_test_metrics,
    )


def _install_fake_imdb_run(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    evaluate_top_k_impl: Callable[..., list[OfficialTestEvaluation]],
) -> Path:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    monkeypatch.setattr(imdb_example, "load_imdb_full", _synthetic_imdb_dataset)
    monkeypatch.setattr(imdb_common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(imdb_common, "SearchSpace", lambda **_kwargs: object())
    monkeypatch.setattr(
        imdb_common,
        "select_best_result",
        lambda _results, *, run_root: type(
            "_Best",
            (),
            {
                "fitness": (0.75,),
                "pipeline_hash": "fake-best-pipeline",
            },
        )(),
    )
    monkeypatch.setattr(
        imdb_common,
        "extract_search_status",
        lambda _run: {"success": True, "termination_reason": "max_generations_reached"},
    )
    monkeypatch.setattr(
        imdb_common,
        "evaluate_top_k_on_official_test",
        evaluate_top_k_impl,
    )

    class _FakeRun:
        def __init__(self, run_root: Path) -> None:
            self.results = [object()]
            self.run_root = run_root
            self.artifacts_root = run_root / "artifacts"
            self.run_config_metadata = {"logging": {"search_log_mode": "interactive"}}

    class _FakeAutoML:
        def __init__(self, input_types: object, output_type: object) -> None:
            _ = input_types, output_type

        def fit(self, *args: object, **kwargs: object) -> _FakeRun:
            _ = args
            run_config = kwargs["run"]
            run_root = prepare_run_root(
                run_root=resolve_hypergoal_home() / "runs" / str(run_config.io.run_id),
                delete_existing=bool(run_config.io.delete_existing),
            )
            return _FakeRun(run_root)

    monkeypatch.setattr(imdb_common, "AutoML", _FakeAutoML)
    return tmp_path / ".hypergoal" / "runs"


def test_imdb_example_emits_raw_probability_artifacts_for_two_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("nltk")

    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    monkeypatch.setattr(imdb_example, "load_imdb_full", _synthetic_imdb_dataset)
    monkeypatch.setenv("HYPERGOAL_SEARCH_LOG_MODE", "jsonl")
    monkeypatch.setattr(imdb_example, "SEARCH_TIMEOUT_S", 120.0)
    monkeypatch.setattr(imdb_example, "EVALUATION_TIMEOUT_S", 20.0)

    def _search_space_without_nltk(**kwargs: object) -> SearchSpace:
        _ = kwargs
        from hypergoal_sklearn._generated import LogisticRegression, TfidfVectorizer

        return SearchSpace(algorithms=[TfidfVectorizer, LogisticRegression])

    monkeypatch.setattr(imdb_common, "SearchSpace", _search_space_without_nltk)

    run_id = "imdb-model-artifacts"
    first_summary = imdb_example.run_example(
        run_id=run_id,
        max_generations=2,
        population_size=4,
        epsilon_greed=0.0,
    )
    artifacts_dir = Path(str(first_summary["model_probabilities_artifacts_dir"]))
    first_artifacts = _collect_raw_artifacts(artifacts_dir)
    assert _artifact_generations(first_artifacts) == {0, 1}

    stale_file = artifacts_dir / "stale.txt"
    stale_file.write_text("stale", encoding="utf-8")

    second_summary = imdb_example.run_example(
        run_id=run_id,
        max_generations=2,
        population_size=4,
        epsilon_greed=0.0,
    )
    second_artifacts_dir = Path(
        str(second_summary["model_probabilities_artifacts_dir"])
    )
    assert second_artifacts_dir == artifacts_dir
    assert stale_file.exists() is False

    second_artifacts = _collect_raw_artifacts(second_artifacts_dir)
    assert _artifact_generations(second_artifacts) == {0, 1}
    run_root = Path(str(second_summary["run_root"]))
    official_results_path = run_root / "official_test_results.json"
    official_leaderboard_csv_path = run_root / "official_test_leaderboard.csv"
    assert official_results_path.exists()
    assert official_leaderboard_csv_path.exists()
    dataset_protocol = second_summary["dataset_protocol"]
    assert dataset_protocol["benchmark_mode"] == "official_test_withheld"
    assert dataset_protocol["test_split_name"] == "test"
    assert dataset_protocol["search_samples"] == 120
    assert dataset_protocol["official_test_samples"] == 40
    official_test_summary = second_summary["official_test"]
    assert official_test_summary["top_k"] == 3
    assert 1 <= official_test_summary["leaderboard_size"] <= 3
    assert official_test_summary["best_metrics"]["f1_macro"] >= 0.0

    for artifact_path in second_artifacts:
        payload = load_model_probabilities_raw_payload(artifact_path)
        assert payload["artifact_type"] == MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE
        assert payload["run_id"] == run_id

        for key in (
            "pipe_node_weight",
            "pipe_transition_delta",
            "categorical",
            "boolean",
            "numeric",
            "numeric_clamp",
        ):
            assert isinstance(payload[key], dict)

        deltas = payload["deltas"]
        assert isinstance(deltas, dict)
        assert isinstance(deltas["updates"], list)
        assert deltas["updates"]
        assert isinstance(deltas["totals_by_target"], list)
        assert isinstance(deltas["totals_by_method"], dict)


def test_imdb_example_prepares_run_root_with_replace_and_preserves_slurm_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    monkeypatch.setattr(imdb_example, "load_imdb_full", _synthetic_imdb_dataset)
    monkeypatch.setattr(imdb_common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(imdb_common, "SearchSpace", lambda **_kwargs: object())
    monkeypatch.setattr(
        imdb_common,
        "select_best_result",
        lambda _results, *, run_root: type(
            "_Best",
            (),
            {
                "fitness": (0.75,),
                "pipeline_hash": "fake-best-pipeline",
            },
        )(),
    )
    monkeypatch.setattr(
        imdb_common,
        "extract_search_status",
        lambda _run: {"success": True, "termination_reason": "max_generations_reached"},
    )
    monkeypatch.setattr(
        imdb_common,
        "evaluate_top_k_on_official_test",
        lambda **_kwargs: [
            OfficialTestEvaluation(
                pipeline_hash="fake-best-pipeline",
                pipeline_repr="FakePipeline()",
                generation=0,
                source="base",
                evaluation_id="eval-001",
                search_validation_fitness=(0.75,),
                official_test_metrics={"f1_macro": 0.8, "accuracy": 0.8},
            )
        ],
    )

    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, input_types, output_type) -> None:  # noqa: ANN001
            _ = input_types, output_type

        def fit(self, *args, **kwargs):  # noqa: ANN002, ANN003
            _ = args
            run_config = kwargs["run"]
            captured["run_config"] = run_config
            assert run_config.io.run_root is None
            run_root = prepare_run_root(
                run_root=resolve_hypergoal_home() / "runs" / str(run_config.io.run_id),
                delete_existing=bool(run_config.io.delete_existing),
            )
            return type(
                "_Run",
                (),
                {
                    "results": [object()],
                    "run_root": run_root,
                    "artifacts_root": run_root / "artifacts",
                    "run_config_metadata": {
                        "logging": {"search_log_mode": "interactive"}
                    },
                },
            )()

    monkeypatch.setattr(imdb_common, "AutoML", _FakeAutoML)

    run_root = tmp_path / ".hypergoal" / "runs" / "imdb-replace-default"
    (run_root / "meta").mkdir(parents=True)
    stale_file = run_root / "meta" / "stale.txt"
    stale_file.write_text("stale run artifact", encoding="utf-8")

    slurm_log = (
        tmp_path
        / ".hypergoal"
        / "runs"
        / "slurm"
        / "imdb-replace-default"
        / "logs"
        / "11111.out"
    )
    slurm_log.parent.mkdir(parents=True, exist_ok=True)
    slurm_log.write_text("historic slurm log", encoding="utf-8")

    summary = imdb_example.run_example(
        run_id="imdb-replace-default",
        max_generations=1,
        population_size=2,
        epsilon_greed=0.0,
    )

    run_config = captured["run_config"]
    assert run_config.io.run_id == "imdb-replace-default"
    assert run_config.io.run_root is None
    assert run_config.io.delete_existing is True
    observers = run_config.observers
    assert isinstance(observers, list)
    assert len(observers) == 1
    observer = observers[0]
    assert isinstance(observer, ModelProbabilitiesArtifactObserver)
    assert observer.output_dir is None
    assert observer.dir_name == "model_probabilities_raw"
    assert Path(str(summary["run_root"])) == run_root.resolve(strict=False)
    assert stale_file.exists() is False
    assert slurm_log.exists()
    assert slurm_log.read_text(encoding="utf-8") == "historic slurm log"


def test_imdb_example_persists_official_test_progress_and_completion_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "imdb-official-progress"
    run_roots_dir = _install_fake_imdb_run(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        evaluate_top_k_impl=lambda **kwargs: [],
    )
    run_root = run_roots_dir / run_id
    callback_snapshots: list[dict[str, object]] = []
    final_rows = [
        _official_row(
            pipeline_hash="pipeline-1",
            evaluation_id="eval-001",
            official_test_metrics={"f1_macro": 0.81, "accuracy": 0.8},
        ),
        _official_row(
            pipeline_hash="pipeline-2",
            evaluation_id="eval-002",
            official_test_metrics={"f1_macro": 0.78, "accuracy": 0.79},
            search_validation_fitness=(0.74,),
        ),
    ]

    def _evaluate_top_k_on_official_test(
        **kwargs: object,
    ) -> list[OfficialTestEvaluation]:
        on_row_evaluated = kwargs.get("on_row_evaluated")
        if callable(on_row_evaluated):
            on_row_evaluated(final_rows[0], [final_rows[0]])
            callback_snapshots.append(
                {
                    "status": _read_json(run_root / "official_test_status.json"),
                    "results": _read_json(run_root / "official_test_results.json"),
                    "leaderboard_exists": (
                        run_root / "official_test_leaderboard.csv"
                    ).exists(),
                }
            )
        return final_rows

    monkeypatch.setattr(
        imdb_common,
        "evaluate_top_k_on_official_test",
        _evaluate_top_k_on_official_test,
    )

    summary = imdb_example.run_example(
        run_id=run_id,
        max_generations=1,
        population_size=2,
        epsilon_greed=0.0,
    )

    assert len(callback_snapshots) == 1
    progress_status = cast(dict[str, object], callback_snapshots[0]["status"])
    progress_results = cast(dict[str, object], callback_snapshots[0]["results"])
    assert progress_status["status"] == "in_progress"
    assert progress_status["completed_count"] == 1
    assert isinstance(progress_status["updated_at"], str)
    assert str(progress_status["updated_at"]).endswith("Z")
    assert progress_results["status"] == "in_progress"
    assert progress_results["requested_top_k"] == 3
    assert progress_results["completed_count"] == 1
    assert len(cast(list[object], progress_results["leaderboard"])) == 1
    assert callback_snapshots[0]["leaderboard_exists"] is False

    final_status = _read_json(run_root / "official_test_status.json")
    final_results = _read_json(run_root / "official_test_results.json")
    assert final_status["status"] == "completed"
    assert final_status["completed_count"] == 2
    assert final_results["status"] == "completed"
    assert final_results["completed_count"] == 2
    assert len(cast(list[object], final_results["leaderboard"])) == 2
    assert (run_root / "official_test_leaderboard.csv").exists()
    assert (run_root / "summary.json").exists()
    assert summary["official_test"]["leaderboard_size"] == 2


def test_imdb_example_marks_official_test_status_failed_when_post_training_crashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "imdb-official-failure"
    run_roots_dir = _install_fake_imdb_run(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        evaluate_top_k_impl=lambda **kwargs: [],
    )
    run_root = run_roots_dir / run_id
    partial_row = _official_row(
        pipeline_hash="pipeline-1",
        evaluation_id="eval-001",
        official_test_metrics={"f1_macro": 0.81, "accuracy": 0.8},
    )

    def _evaluate_top_k_on_official_test(
        **kwargs: object,
    ) -> list[OfficialTestEvaluation]:
        on_row_evaluated = kwargs.get("on_row_evaluated")
        if callable(on_row_evaluated):
            on_row_evaluated(partial_row, [partial_row])
        raise RuntimeError("simulated official-test crash")

    monkeypatch.setattr(
        imdb_common,
        "evaluate_top_k_on_official_test",
        _evaluate_top_k_on_official_test,
    )

    with pytest.raises(RuntimeError, match="simulated official-test crash"):
        imdb_example.run_example(
            run_id=run_id,
            max_generations=1,
            population_size=2,
            epsilon_greed=0.0,
        )

    status_payload = _read_json(run_root / "official_test_status.json")
    results_payload = _read_json(run_root / "official_test_results.json")
    assert status_payload["status"] == "failed"
    assert status_payload["completed_count"] == 1
    assert status_payload["error"] == "simulated official-test crash"
    assert results_payload["status"] == "failed"
    assert results_payload["completed_count"] == 1
    assert len(cast(list[object], results_payload["leaderboard"])) == 1
    assert (run_root / "official_test_leaderboard.csv").exists() is False
    assert (run_root / "summary.json").exists() is False


def test_imdb_example_rejects_empty_official_test_rows_explicitly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_imdb_run(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        evaluate_top_k_impl=lambda **_kwargs: [],
    )

    with pytest.raises(
        ValueError, match="Official-test evaluation produced zero ranked rows."
    ):
        imdb_example.run_example(
            run_id="imdb-official-empty",
            max_generations=1,
            population_size=2,
            epsilon_greed=0.0,
        )
