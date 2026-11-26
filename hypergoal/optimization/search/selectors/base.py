"""Selector protocol and fitness type aliases.

Selectors are *strategies* injected into search algorithms. They operate purely on
fitness values (no pipeline objects), which makes them easy to test in isolation.
"""

from __future__ import annotations

from typing import Protocol, TypeAlias, runtime_checkable

ObjectiveDirections: TypeAlias = tuple[bool, ...]
"""Per-objective optimization direction (True=maximize, False=minimize)."""

ObjectiveValues: TypeAlias = tuple[float, ...]
"""Fitness values for one individual: (obj1, obj2, ...)."""

PopulationFitness: TypeAlias = tuple[ObjectiveValues, ...]
"""Fitness matrix: (population_size × num_objectives)."""


@runtime_checkable
class Selector(Protocol):
    """Strategy for selecting indices of the fittest individuals."""

    def select(
        self,
        fitness: PopulationFitness,
        k: int,
        maximize: ObjectiveDirections,
    ) -> list[int]: ...
