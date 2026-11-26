"""Deterministic ranking/front helpers for manifest-backed SearchRun operations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from hypergoal.api.search_manifest import ManifestCandidateRecord
from hypergoal.optimization.search.selectors.nsga2 import (
    crowding_distance_for_front,
    non_dominated_sort,
)


@dataclass(frozen=True, slots=True)
class RankedManifestCandidateRecord:
    """Manifest candidate plus deterministic front/ranking metadata."""

    candidate: ManifestCandidateRecord
    front: int
    crowding_distance: float


def rank_manifest_candidates(
    *,
    records: Sequence[ManifestCandidateRecord],
    maximize: Sequence[bool],
) -> list[RankedManifestCandidateRecord]:
    """Rank manifest candidates deterministically with objective-aware ordering."""

    if not records:
        return []
    if not maximize:
        raise ValueError("maximize must contain at least one objective direction.")

    expected_objectives = len(maximize)
    for index, record in enumerate(records):
        if len(record.fitness) != expected_objectives:
            raise ValueError(
                "Manifest fitness dimensionality mismatch at index "
                f"{index}: expected {expected_objectives}, got {len(record.fitness)}."
            )

    if expected_objectives == 1:
        return _rank_single_objective(records=records, maximize=maximize[0])
    return _rank_multi_objective(records=records, maximize=tuple(maximize))


def validate_top_k(k: int) -> None:
    """Validate `top_k` request argument."""

    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("k must be an integer >= 1.")
    if k <= 0:
        raise ValueError(f"k must be >= 1 (got {k}).")


def validate_front(front: int) -> None:
    """Validate `pareto(front=...)` request argument."""

    if isinstance(front, bool) or not isinstance(front, int):
        raise ValueError("front must be an integer >= 1.")
    if front <= 0:
        raise ValueError(f"front must be >= 1 (got {front}).")


def _rank_single_objective(
    *, records: Sequence[ManifestCandidateRecord], maximize: bool
) -> list[RankedManifestCandidateRecord]:
    def _key(record: ManifestCandidateRecord) -> tuple[float, int, str, str]:
        objective = float(record.fitness[0])
        objective_key = -objective if maximize else objective
        return (
            objective_key,
            int(record.generation),
            record.pipeline_hash,
            record.evaluation_id,
        )

    ordered = sorted(records, key=_key)
    return [
        RankedManifestCandidateRecord(
            candidate=record,
            front=1,
            crowding_distance=math.inf,
        )
        for record in ordered
    ]


def _rank_multi_objective(
    *, records: Sequence[ManifestCandidateRecord], maximize: tuple[bool, ...]
) -> list[RankedManifestCandidateRecord]:
    fitness_matrix: tuple[tuple[float, ...], ...] = tuple(
        record.fitness for record in records
    )
    fronts = non_dominated_sort(fitness_matrix, maximize)

    ranked: list[RankedManifestCandidateRecord] = []
    for front_number, front_indices in enumerate(fronts, start=1):
        distances = crowding_distance_for_front(
            fitness=fitness_matrix,
            front=front_indices,
            maximize=maximize,
        )
        ordered_indices = sorted(
            front_indices,
            key=lambda idx: _front_sort_key(
                distance=float(distances.get(idx, 0.0)),
                generation=int(records[idx].generation),
                pipeline_hash=records[idx].pipeline_hash,
                evaluation_id=records[idx].evaluation_id,
            ),
        )
        for idx in ordered_indices:
            ranked.append(
                RankedManifestCandidateRecord(
                    candidate=records[idx],
                    front=front_number,
                    crowding_distance=float(distances.get(idx, 0.0)),
                )
            )
    return ranked


def _front_sort_key(
    *,
    distance: float,
    generation: int,
    pipeline_hash: str,
    evaluation_id: str,
) -> tuple[int, float, int, str, str]:
    if math.isinf(distance):
        distance_rank = (0, 0.0)
    else:
        distance_rank = (1, -distance)
    return (
        distance_rank[0],
        distance_rank[1],
        generation,
        pipeline_hash,
        evaluation_id,
    )
