"""Recompute IMDb official-test artifacts for an existing run root.

Run:
  `python -m hypergoal.examples.imdb_recompute_official_test <run-root-or-results-json>`

This utility is intentionally recovery-focused. It reads the benchmark protocol from the existing
`official_test_results.json`, reconstructs the persisted search run from disk, reevaluates the
requested top-k candidates one by one on the official IMDb test split, and writes non-destructive
comparison artifacts under the same run root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Protocol, Sequence

from hypergoal.api import SearchRun
import hypergoal.api.runtime.search_summary as runtime_search_summary
from hypergoal.types import Document, Seq, VectorCategorical

from .imdb_benchmark import (
    OfficialTestEvaluation,
    build_official_test_results_payload,
    rank_official_test_rows,
    write_official_test_leaderboard_csv,
)
from .imdb_data import IMDbBenchmarkDataset, load_imdb_full
from .movie_reviews_data import configure_example_runtime, write_json

RECOMPUTED_RESULTS_FILENAME = "recomputed_official_test_results.json"
RECOMPUTED_LEADERBOARD_FILENAME = "recomputed_official_test_leaderboard.csv"


class PipelineCandidateLike(Protocol):
    """Candidate surface needed by this recovery utility."""

    evaluation_id: str
    generation: int
    fitness: tuple[float, ...]
    pipeline_hash: str
    pipeline_repr: str
    source: str

    def evaluate(
        self,
        X_train: object | tuple[object, ...],
        y_train: object | None,
        X_test: object | tuple[object, ...],
        y_test: object | None,
        metrics: Sequence[str] = (),
    ) -> dict[str, float]: ...


class SearchRunLike(Protocol):
    """SearchRun surface needed by this recovery utility."""

    run_root: Path

    def top_k(self, k: int) -> list[PipelineCandidateLike]: ...


def resolve_run_root(path: Path) -> Path:
    """Resolve a run root from either a run directory or official-test artifact path."""

    if path.is_dir():
        return path
    if not path.is_file():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if path.name != "official_test_results.json":
        raise ValueError(
            "Expected a run root directory or an `official_test_results.json` path "
            f"(got {path})."
        )
    return path.parent


def load_existing_official_test_request(
    run_root: Path,
) -> tuple[int, list[str], dict[str, object]]:
    """Load top-k, metric names, and dataset protocol from the existing artifact."""

    payload = _read_json_object(
        run_root / "official_test_results.json",
        context="existing official-test results",
    )
    requested_top_k = _require_positive_int(
        payload.get("requested_top_k"),
        field="official_test_results.requested_top_k",
    )
    metric_names = _require_non_empty_str_list(
        payload.get("metric_names"),
        field="official_test_results.metric_names",
    )
    dataset_protocol = _require_json_object(
        payload.get("dataset_protocol"),
        field="official_test_results.dataset_protocol",
    )
    return requested_top_k, metric_names, dataset_protocol


def load_existing_imdb_search_run(run_root: Path) -> SearchRun:
    """Reconstruct a manifest-backed IMDb SearchRun from a persisted run root."""

    summary_path = run_root / "meta" / "search_summary.json"
    run_config_path = run_root / "meta" / "run_config.json"
    search_space_path = run_root / "meta" / "search_space.json"

    summary = runtime_search_summary.load_search_summary(summary_path)
    run_config_metadata = _read_json_object(
        run_config_path,
        context="run config metadata",
    )
    search_space_metadata = _read_json_object(
        search_space_path,
        context="search space metadata",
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
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
    )


def load_benchmark_dataset_for_protocol(
    dataset_protocol: dict[str, object],
) -> IMDbBenchmarkDataset:
    """Load IMDb with the same split policy used by the original benchmark attempt."""

    include_eval_in_train = bool(dataset_protocol.get("train_includes_eval_split"))
    benchmark_data = load_imdb_full(include_eval_in_train=include_eval_in_train)

    expected_search_samples = dataset_protocol.get("search_samples")
    if expected_search_samples is not None:
        search_samples = _require_non_negative_int(
            expected_search_samples,
            field="official_test_results.dataset_protocol.search_samples",
        )
        if len(benchmark_data.search_texts) != search_samples:
            raise ValueError(
                "IMDb search split size does not match the persisted dataset protocol: "
                f"expected {search_samples}, got {len(benchmark_data.search_texts)}."
            )

    expected_test_samples = dataset_protocol.get("official_test_samples")
    if expected_test_samples is not None:
        test_samples = _require_non_negative_int(
            expected_test_samples,
            field="official_test_results.dataset_protocol.official_test_samples",
        )
        if len(benchmark_data.official_test_texts) != test_samples:
            raise ValueError(
                "IMDb official-test split size does not match the persisted dataset protocol: "
                f"expected {test_samples}, got {len(benchmark_data.official_test_texts)}."
            )

    return benchmark_data


def recompute_official_test_for_run(
    *,
    run: SearchRunLike,
    benchmark_data: IMDbBenchmarkDataset,
    objective_names: list[str],
    metric_names: list[str],
    requested_top_k: int,
    dataset_protocol: dict[str, object],
    results_path: Path,
    leaderboard_path: Path,
) -> dict[str, object]:
    """Evaluate top-k candidates independently and persist recomputed artifacts."""

    successful_rows: list[OfficialTestEvaluation] = []
    candidate_failures: list[dict[str, object]] = []
    candidates = run.top_k(requested_top_k)

    for requested_rank, candidate in enumerate(candidates, start=1):
        try:
            official_metrics = candidate.evaluate(
                X_train=benchmark_data.search_texts,
                y_train=benchmark_data.search_labels,
                X_test=benchmark_data.official_test_texts,
                y_test=benchmark_data.official_test_labels,
                metrics=metric_names,
            )
        except Exception as exc:
            candidate_failures.append(
                {
                    "requested_rank": int(requested_rank),
                    "pipeline_hash": candidate.pipeline_hash,
                    "evaluation_id": candidate.evaluation_id,
                    "generation": int(candidate.generation),
                    "source": str(candidate.source),
                    "pipeline_repr": candidate.pipeline_repr,
                    "error": str(exc),
                }
            )
            continue

        successful_rows.append(
            OfficialTestEvaluation(
                pipeline_hash=candidate.pipeline_hash,
                pipeline_repr=candidate.pipeline_repr,
                generation=int(candidate.generation),
                source=str(candidate.source),
                evaluation_id=candidate.evaluation_id,
                search_validation_fitness=tuple(
                    float(value) for value in candidate.fitness
                ),
                official_test_metrics={
                    metric_name: float(score)
                    for metric_name, score in official_metrics.items()
                },
            )
        )

    ranked_rows = (
        rank_official_test_rows(rows=successful_rows, objective_names=objective_names)
        if successful_rows
        else []
    )
    status = "failed" if candidate_failures else "completed"
    payload = build_official_test_results_payload(
        status=status,
        requested_top_k=requested_top_k,
        completed_count=len(ranked_rows),
        dataset_protocol=dataset_protocol,
        metric_names=metric_names,
        rows=ranked_rows,
    )
    payload["attempted_count"] = len(candidates)
    payload["candidate_failures"] = candidate_failures
    payload["source_run_root"] = str(run.run_root)

    write_json(results_path, payload)
    if ranked_rows:
        write_official_test_leaderboard_csv(
            path=leaderboard_path,
            rows=ranked_rows,
            metric_names=metric_names,
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Run the recovery utility and emit a short machine-readable summary."""

    parser = argparse.ArgumentParser(
        description=(
            "Recompute IMDb official-test artifacts from an existing run root or "
            "official_test_results.json."
        )
    )
    parser.add_argument(
        "path",
        help="Run root directory or its official_test_results.json path.",
    )
    args = parser.parse_args(argv)

    configure_example_runtime()

    run_root = resolve_run_root(Path(args.path).expanduser())
    requested_top_k, metric_names, dataset_protocol = load_existing_official_test_request(
        run_root
    )
    run = load_existing_imdb_search_run(run_root)
    benchmark_data = load_benchmark_dataset_for_protocol(dataset_protocol)
    objective_names = _load_objective_names(run.run_config_metadata_path)

    results_path = run_root / RECOMPUTED_RESULTS_FILENAME
    leaderboard_path = run_root / RECOMPUTED_LEADERBOARD_FILENAME
    payload = recompute_official_test_for_run(
        run=run,
        benchmark_data=benchmark_data,
        objective_names=objective_names,
        metric_names=metric_names,
        requested_top_k=requested_top_k,
        dataset_protocol=dataset_protocol,
        results_path=results_path,
        leaderboard_path=leaderboard_path,
    )

    summary = {
        "status": payload["status"],
        "requested_top_k": requested_top_k,
        "attempted_count": payload["attempted_count"],
        "completed_count": payload["completed_count"],
        "failure_count": len(payload["candidate_failures"]),
        "results_path": str(results_path),
        "leaderboard_path": (
            str(leaderboard_path)
            if leaderboard_path.exists()
            else None
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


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


def _require_non_empty_str_list(value: object, *, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list of strings.")
    out: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(f"{field}[{index}] must be a non-empty string.")
        out.append(item)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
