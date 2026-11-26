"""NSGA-II selection utilities.

This module implements:
- Pareto dominance (`dominates`)
- Non-dominated sorting (`non_dominated_sort`)
- Crowding distance (`crowding_distance_for_front`)
- NSGA-II selection strategy (`NSGAIISelector`)

The implementation is stdlib-only and deterministic for deterministic inputs.
"""

from __future__ import annotations

import math

from hypergoal.optimization.search.selectors.base import (
    ObjectiveDirections,
    ObjectiveValues,
    PopulationFitness,
)


def dominates(
    a: ObjectiveValues, b: ObjectiveValues, maximize: ObjectiveDirections
) -> bool:
    """Return True iff ``a`` Pareto-dominates ``b`` under maximize flags."""

    if len(a) != len(b) or len(a) != len(maximize):
        raise ValueError("Dominance check requires equal-length objective vectors.")

    not_worse = True
    strictly_better = False
    for av, bv, mx in zip(a, b, maximize, strict=True):
        if mx:
            if av < bv:
                not_worse = False
                break
            if av > bv:
                strictly_better = True
        else:
            if av > bv:
                not_worse = False
                break
            if av < bv:
                strictly_better = True

    return not_worse and strictly_better


def non_dominated_sort(
    fitness: PopulationFitness, maximize: ObjectiveDirections
) -> list[list[int]]:
    """Partition a population into Pareto fronts (indices), best front first."""

    if not fitness:
        return []
    m = len(fitness[0])
    if m != len(maximize):
        raise ValueError("maximize length must match number of objectives.")
    for row in fitness:
        if len(row) != m:
            raise ValueError(
                "All fitness rows must have the same number of objectives."
            )

    n = len(fitness)
    dominated_by_count = [0] * n
    dominates_list: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(fitness[i], fitness[j], maximize):
                dominates_list[i].append(j)
            elif dominates(fitness[j], fitness[i], maximize):
                dominated_by_count[i] += 1
        if dominated_by_count[i] == 0:
            fronts[0].append(i)

    current = 0
    while fronts[current]:
        next_front: list[int] = []
        for i in fronts[current]:
            for j in dominates_list[i]:
                dominated_by_count[j] -= 1
                if dominated_by_count[j] == 0:
                    next_front.append(j)
        current += 1
        fronts.append(next_front)

    return fronts[:-1]


def _as_maximization_value(value: float, *, maximize: bool) -> float:
    return value if maximize else -value


def crowding_distance_for_front(
    fitness: PopulationFitness, front: list[int], maximize: ObjectiveDirections
) -> dict[int, float]:
    """Compute crowding distances for indices in ``front``.

    Returns:
        Mapping ``index -> distance`` for indices in the provided ``front``.
    """

    if not front:
        return {}
    m = len(maximize)
    if any(len(fitness[i]) != m for i in front):
        raise ValueError("Front indices must refer to fitness rows with correct shape.")

    # Initialize distances for the front only (others are irrelevant).
    distances: dict[int, float] = {i: 0.0 for i in front}

    if len(front) == 1:
        distances[front[0]] = math.inf
        return distances
    if len(front) == 2:
        distances[front[0]] = math.inf
        distances[front[1]] = math.inf
        return distances

    for obj_idx in range(m):
        # Work in a transformed space where "bigger is better" to keep logic uniform.
        values = {
            i: _as_maximization_value(fitness[i][obj_idx], maximize=maximize[obj_idx])
            for i in front
        }
        ordered = sorted(front, key=lambda i: values[i])

        lo = values[ordered[0]]
        hi = values[ordered[-1]]
        scale = hi - lo
        if scale == 0.0:
            scale = 1.0

        # Boundary points always kept for diversity.
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf

        for pos in range(1, len(ordered) - 1):
            idx = ordered[pos]
            if distances[idx] == math.inf:
                continue
            prev_v = values[ordered[pos - 1]]
            next_v = values[ordered[pos + 1]]
            distances[idx] += (next_v - prev_v) / scale

    return distances


def _top_k_indices(values: list[float], *, k: int, maximize: bool) -> list[int]:
    if k <= 0:
        return []
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=maximize)
    return order[: min(k, len(order))]


class NSGAIISelector:
    """NSGA-II selection (default selector).

    For single-objective fitness, this degenerates to top-k on that objective.
    """

    def select(
        self, fitness: PopulationFitness, k: int, maximize: ObjectiveDirections
    ) -> list[int]:
        if k <= 0:
            return []
        if not fitness:
            return []
        m = len(fitness[0])
        if m != len(maximize):
            raise ValueError("maximize length must match number of objectives.")

        k_eff = min(k, len(fitness))

        # Single-objective special-case: match legacy top-k behavior.
        if m == 1:
            values = [row[0] for row in fitness]
            return _top_k_indices(values, k=k_eff, maximize=maximize[0])

        fronts = non_dominated_sort(fitness, maximize)
        selected: list[int] = []

        for front in fronts:
            if len(selected) + len(front) <= k_eff:
                selected.extend(front)
                continue

            remaining = k_eff - len(selected)
            distances = crowding_distance_for_front(fitness, front, maximize)
            ranked = sorted(
                front,
                key=lambda i: (distances[i], -i),  # deterministic tie-break
                reverse=True,
            )
            selected.extend(ranked[:remaining])
            break

        # Uniqueness guard.
        return list(dict.fromkeys(selected))
