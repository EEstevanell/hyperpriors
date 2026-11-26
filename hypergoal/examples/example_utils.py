"""Small shared helpers for runnable examples.

This module is intentionally tiny to keep examples readable while avoiding drift in repeated
boilerplate (for example: selecting the best `SearchResult` and reporting helpful errors).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hypergoal.api import SearchRun
from hypergoal.optimization.search import SearchResult


def select_best_result(
    results: Sequence[SearchResult], *, run_root: Path | None = None
) -> SearchResult:
    """Return the best search result by the first objective (fitness[0]).

    Raises:
        RuntimeError: When `results` is empty.
    """

    if not results:
        suffix = f" Inspect run files under {run_root}." if run_root is not None else ""
        raise RuntimeError("Search produced zero results." + suffix)
    return max(results, key=lambda result: float(result.fitness[0]))


def extract_search_status(run: SearchRun) -> dict[str, object]:
    """Return canonical terminal status fields for example summaries."""

    payload = run.load_search_summary()
    return {
        "success": bool(run.success),
        "termination_reason": run.termination_reason,
        "error_message": run.error_message,
        "search_summary_path": str(run.search_summary_path),
        "search_summary_schema_version": payload["schema_version"],
        "total_evaluated": int(payload["total_evaluated"]),
        "success_count": int(payload["success_count"]),
        "error_count": int(payload["error_count"]),
        "pareto_size": int(payload["pareto_size"]),
    }
