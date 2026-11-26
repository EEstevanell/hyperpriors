"""Shared canonical artifact writers for benchmark official-test workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .imdb_benchmark import (
    OfficialTestEvaluation,
    build_official_test_results_payload,
    build_official_test_status_payload,
    validate_official_test_rows,
    write_official_test_leaderboard_csv,
)
from .movie_reviews_data import write_json


@dataclass(frozen=True, slots=True)
class BenchmarkArtifactPaths:
    """Canonical file locations for one benchmark run's official-test outputs."""

    results_path: Path
    status_path: Path
    leaderboard_path: Path
    summary_path: Path


def canonical_benchmark_artifact_paths(run_root: Path) -> BenchmarkArtifactPaths:
    """Return the canonical official-test artifact paths for one run root."""

    return BenchmarkArtifactPaths(
        results_path=run_root / "official_test_results.json",
        status_path=run_root / "official_test_status.json",
        leaderboard_path=run_root / "official_test_leaderboard.csv",
        summary_path=run_root / "summary.json",
    )


def write_official_test_progress(
    *,
    paths: BenchmarkArtifactPaths,
    dataset_protocol: dict[str, object],
    metric_names: list[str],
    requested_top_k: int,
    status: str,
    rows: list[OfficialTestEvaluation],
    error: str | None = None,
) -> None:
    """Write in-progress or failed official-test artifacts using canonical payloads."""

    updated_at = _utc_timestamp()
    write_json(
        paths.status_path,
        build_official_test_status_payload(
            status=status,
            requested_top_k=requested_top_k,
            completed_count=len(rows),
            metric_names=metric_names,
            updated_at=updated_at,
            error=error,
        ),
    )
    write_json(
        paths.results_path,
        build_official_test_results_payload(
            status=status,
            requested_top_k=requested_top_k,
            completed_count=len(rows),
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            rows=rows,
        ),
    )


def build_benchmark_summary_payload(
    *,
    example_name: str,
    run_id: str,
    seed: int,
    run_root: Path,
    artifacts_root: Path,
    results_count: int,
    best_search_validation_fitness: Sequence[float],
    best_search_pipeline_hash: str,
    max_generations: int | None,
    population_size: int,
    search_timeout_s: float,
    evaluation_timeout_s: float,
    evaluation_memory_limit_bytes: int | None,
    console_log_level: str | int,
    search_log_mode: str,
    observability: Mapping[str, object],
    model_probabilities_artifacts_dir: Path,
    objectives: list[str],
    observables: list[str],
    evaluation_mode: str,
    n_folds: int | None,
    test_size: float | None,
    stratify: object,
    dataset_protocol: dict[str, object],
    official_test_rows: list[OfficialTestEvaluation],
    metric_names: list[str],
    official_test_top_k: int,
    search_status: Mapping[str, object],
    official_results_path: Path,
    official_leaderboard_csv_path: Path,
) -> dict[str, object]:
    """Build the canonical benchmark summary payload."""

    validated_rows = validate_official_test_rows(list(official_test_rows))
    best_official = validated_rows[0]
    return {
        "example": example_name,
        "run_id": run_id,
        "seed": int(seed),
        "run_root": str(run_root),
        "artifacts_root": str(artifacts_root),
        "results_count": int(results_count),
        "best_fitness": [float(value) for value in best_search_validation_fitness],
        "best_pipeline_hash": best_search_pipeline_hash,
        "max_generations": None if max_generations is None else int(max_generations),
        "population_size": int(population_size),
        "search_timeout_s": float(search_timeout_s),
        "evaluation_timeout_s": float(evaluation_timeout_s),
        "evaluation_memory_limit_bytes": (
            None
            if evaluation_memory_limit_bytes is None
            else int(evaluation_memory_limit_bytes)
        ),
        "console_log_level": console_log_level,
        "search_log_mode": search_log_mode,
        "observability": dict(observability),
        "model_probabilities_artifacts_dir": str(model_probabilities_artifacts_dir),
        "objectives": list(objectives),
        "observables": list(observables),
        "evaluation_mode": evaluation_mode,
        "n_folds": None if n_folds is None else int(n_folds),
        "test_size": None if test_size is None else float(test_size),
        "stratify": stratify,
        "dataset_protocol": dataset_protocol,
        "search_validation": {
            "evaluation_mode": evaluation_mode,
            "n_folds": None if n_folds is None else int(n_folds),
            "test_size": None if test_size is None else float(test_size),
            "stratify": stratify,
            "results_count": int(results_count),
            "best_fitness": [float(value) for value in best_search_validation_fitness],
            "best_pipeline_hash": best_search_pipeline_hash,
        },
        "official_test": {
            "metric_names": list(metric_names),
            "top_k": int(official_test_top_k),
            "best_pipeline_hash": best_official.pipeline_hash,
            "best_metrics": {
                metric_name: float(score)
                for metric_name, score in best_official.official_test_metrics.items()
            },
            "leaderboard_size": len(validated_rows),
            "results_path": str(official_results_path),
            "leaderboard_csv_path": str(official_leaderboard_csv_path),
        },
        "search_status": dict(search_status),
    }


def write_completed_benchmark_artifacts(
    *,
    paths: BenchmarkArtifactPaths,
    dataset_protocol: dict[str, object],
    metric_names: list[str],
    requested_top_k: int,
    rows: list[OfficialTestEvaluation],
    summary_payload: dict[str, object],
) -> None:
    """Write the canonical completed benchmark artifact set."""

    validated_rows = validate_official_test_rows(list(rows))
    write_json(
        paths.results_path,
        build_official_test_results_payload(
            status="completed",
            requested_top_k=requested_top_k,
            completed_count=len(validated_rows),
            dataset_protocol=dataset_protocol,
            metric_names=metric_names,
            rows=validated_rows,
        ),
    )
    write_official_test_leaderboard_csv(
        path=paths.leaderboard_path,
        rows=validated_rows,
        metric_names=metric_names,
    )
    write_json(paths.summary_path, summary_payload)
    write_json(
        paths.status_path,
        build_official_test_status_payload(
            status="completed",
            requested_top_k=requested_top_k,
            completed_count=len(validated_rows),
            metric_names=metric_names,
            updated_at=_utc_timestamp(),
        ),
    )


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


__all__ = [
    "BenchmarkArtifactPaths",
    "build_benchmark_summary_payload",
    "canonical_benchmark_artifact_paths",
    "write_completed_benchmark_artifacts",
    "write_official_test_progress",
]
