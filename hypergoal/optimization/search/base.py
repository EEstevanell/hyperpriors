"""SearchAlgorithm protocol."""

from __future__ import annotations

from typing import Protocol

from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.search.result import SearchResult
from hypergoal.optimization.search.state import SearchState
from hypergoal.runtime.evaluation.evaluator import Evaluator


class SearchAlgorithm(Protocol):
    """Protocol for search algorithms."""

    def run(
        self,
        initial_state: SearchState,
        evaluator: Evaluator,
        *,
        max_generations: int,
        max_evaluations: int | None = None,
        search_timeout_s: float | None = None,
        persistence: EvidenceStore | None = None,
    ) -> list[SearchResult]: ...
