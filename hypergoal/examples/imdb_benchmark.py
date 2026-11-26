"""Shared benchmark helpers for IMDb official-test evaluation."""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from hypergoal.api.automl import SearchRun
from hypergoal.metrics import MetricResolver

from .movie_reviews_data import write_text_atomic

OFFICIAL_TEST_EMPTY_ROWS_ERROR = "Official-test evaluation produced zero ranked rows."


@dataclass(frozen=True, slots=True)
class OfficialTestEvaluation:
    """Official benchmark evaluation for one searched candidate."""

    pipeline_hash: str
    pipeline_repr: str
    generation: int
    source: str
    evaluation_id: str
    search_validation_fitness: tuple[float, ...]
    official_test_metrics: dict[str, float]


def evaluate_top_k_on_official_test(
    *,
    run: SearchRun,
    X_train: object | tuple[object, ...],
    y_train: object | None,
    X_test: object | tuple[object, ...],
    y_test: object | None,
    objective_names: list[str],
    metric_names: list[str],
    top_k: int = 3,
    on_row_evaluated: Callable[
        [OfficialTestEvaluation, list[OfficialTestEvaluation]], None
    ]
    | None = None,
) -> list[OfficialTestEvaluation]:
    """Refit top-k searched candidates and score them on official test split."""

    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1 (got {top_k}).")
    if not metric_names:
        raise ValueError(
            "At least one metric name is required for official-test scoring."
        )
    if not objective_names:
        raise ValueError(
            "At least one objective metric is required for official-test ranking."
        )

    rows: list[OfficialTestEvaluation] = []
    ranking_key = _build_official_test_ranking_key(objective_names=objective_names)
    for candidate in run.top_k(top_k):
        official_metrics = candidate.evaluate(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            metrics=metric_names,
        )
        rows.append(
            OfficialTestEvaluation(
                pipeline_hash=candidate.pipeline_hash,
                pipeline_repr=candidate.pipeline_repr,
                generation=int(candidate.generation),
                source=str(candidate.source),
                evaluation_id=candidate.evaluation_id,
                search_validation_fitness=tuple(float(v) for v in candidate.fitness),
                official_test_metrics={
                    metric_name: float(score)
                    for metric_name, score in official_metrics.items()
                },
            )
        )
        ranked_rows = sorted(rows, key=ranking_key, reverse=True)
        if on_row_evaluated is not None:
            on_row_evaluated(rows[-1], list(ranked_rows))

    return rank_official_test_rows(rows=rows, objective_names=objective_names)


def write_official_test_leaderboard_csv(
    *,
    path: Path,
    rows: list[OfficialTestEvaluation],
    metric_names: list[str],
) -> None:
    """Persist official-test leaderboard rows to deterministic CSV."""

    validated_rows = validate_official_test_rows(rows)
    fieldnames = [
        "rank",
        "pipeline_hash",
        "generation",
        "source",
        "evaluation_id",
        "pipeline_repr",
    ]
    max_search_objectives = max(
        len(row.search_validation_fitness) for row in validated_rows
    )
    for index in range(max_search_objectives):
        fieldnames.append(f"search_validation_fitness_{index}")
    for metric_name in metric_names:
        fieldnames.append(f"official_test_{metric_name}")

    handle = StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    for rank, row in enumerate(validated_rows, start=1):
        payload: dict[str, object] = {
            "rank": rank,
            "pipeline_hash": row.pipeline_hash,
            "generation": row.generation,
            "source": row.source,
            "evaluation_id": row.evaluation_id,
            "pipeline_repr": row.pipeline_repr,
        }
        for index, fitness in enumerate(row.search_validation_fitness):
            payload[f"search_validation_fitness_{index}"] = float(fitness)
        for metric_name in metric_names:
            payload[f"official_test_{metric_name}"] = float(
                row.official_test_metrics[metric_name]
            )
        writer.writerow(payload)
    write_text_atomic(path, handle.getvalue())


def serialize_official_row(
    *,
    rank: int,
    row: OfficialTestEvaluation,
) -> dict[str, object]:
    """Serialize one official-test leaderboard row to JSON-friendly payload."""

    return {
        "rank": int(rank),
        "pipeline_hash": row.pipeline_hash,
        "pipeline_repr": row.pipeline_repr,
        "generation": int(row.generation),
        "source": row.source,
        "evaluation_id": row.evaluation_id,
        "search_validation_fitness": [
            float(value) for value in row.search_validation_fitness
        ],
        "official_test_metrics": {
            metric_name: float(score)
            for metric_name, score in row.official_test_metrics.items()
        },
    }


def validate_official_test_rows(
    rows: list[OfficialTestEvaluation],
) -> list[OfficialTestEvaluation]:
    """Ensure official-test evaluation produced at least one ranked row."""

    if not rows:
        raise ValueError(OFFICIAL_TEST_EMPTY_ROWS_ERROR)
    return rows


def rank_official_test_rows(
    *,
    rows: list[OfficialTestEvaluation],
    objective_names: list[str],
) -> list[OfficialTestEvaluation]:
    """Return official-test rows sorted with the benchmark ranking semantics."""

    validated_rows = validate_official_test_rows(rows)
    ranking_key = _build_official_test_ranking_key(objective_names=objective_names)
    return sorted(validated_rows, key=ranking_key, reverse=True)


def build_official_test_status_payload(
    *,
    status: str,
    requested_top_k: int,
    completed_count: int,
    metric_names: list[str],
    updated_at: str,
    error: str | None = None,
) -> dict[str, object]:
    """Build the machine-readable status payload for post-training evaluation."""

    if status not in {"in_progress", "completed", "failed"}:
        raise ValueError(f"Unsupported official-test status {status!r}.")

    payload: dict[str, object] = {
        "status": status,
        "requested_top_k": int(requested_top_k),
        "completed_count": int(completed_count),
        "metric_names": list(metric_names),
        "updated_at": updated_at,
    }
    if error is not None:
        payload["error"] = error
    return payload


def build_official_test_results_payload(
    *,
    status: str,
    requested_top_k: int,
    completed_count: int,
    dataset_protocol: dict[str, object],
    metric_names: list[str],
    rows: list[OfficialTestEvaluation],
) -> dict[str, object]:
    """Build the machine-readable official-test results payload."""

    return {
        "status": status,
        "requested_top_k": int(requested_top_k),
        "completed_count": int(completed_count),
        "dataset_protocol": dataset_protocol,
        "metric_names": list(metric_names),
        "leaderboard": [
            serialize_official_row(rank=index, row=row)
            for index, row in enumerate(rows, start=1)
        ],
    }


def _build_official_test_ranking_key(
    *,
    objective_names: list[str],
) -> Callable[[OfficialTestEvaluation], tuple[float, float, str, str]]:
    resolver = MetricResolver()
    primary_objective = resolver.resolve(objective_names[0])
    primary_metric_name = primary_objective.name
    primary_maximize = bool(primary_objective.maximize)

    def _ranking_key(row: OfficialTestEvaluation) -> tuple[float, float, str, str]:
        primary_score = float(row.official_test_metrics[primary_metric_name])
        if not primary_maximize:
            primary_score = -primary_score
        validation_score = (
            float(row.search_validation_fitness[0])
            if row.search_validation_fitness
            else float("-inf")
        )
        if not primary_maximize:
            validation_score = -validation_score
        return (
            primary_score,
            validation_score,
            row.pipeline_hash,
            row.evaluation_id,
        )

    return _ranking_key
