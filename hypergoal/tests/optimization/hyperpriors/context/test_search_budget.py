"""Unit tests for the hyperpriors search-budget renderer."""

from __future__ import annotations

import pytest

from hypergoal.optimization.hyperpriors.context.search_budget import (
    SearchBudgetSnapshot,
    render_search_budget_text,
)


@pytest.mark.parametrize(
    ("search_timeout_s", "elapsed_s", "expected"),
    [
        (
            None,
            None,
            "- Generations: 0 of 100 completed\n- Wall-clock: 0.0 min elapsed",
        ),
        (
            None,
            600.0,
            "- Generations: 0 of 100 completed\n- Wall-clock: 10.0 min elapsed",
        ),
        (
            1800.0,
            None,
            "- Generations: 0 of 100 completed\n"
            "- Wall-clock: 0.0 min elapsed (of 30.0 min budget)",
        ),
        (
            1800.0,
            600.0,
            "- Generations: 0 of 100 completed\n"
            "- Wall-clock: 10.0 min elapsed (of 30.0 min budget)",
        ),
    ],
    ids=[
        "timeout_none_elapsed_none",
        "timeout_none_elapsed_set",
        "timeout_set_elapsed_none",
        "timeout_set_elapsed_set",
    ],
)
def test_render_timeout_elapsed_matrix(
    search_timeout_s: float | None,
    elapsed_s: float | None,
    expected: str,
) -> None:
    snapshot = SearchBudgetSnapshot(
        max_generations=100,
        completed_generations=0,
        search_timeout_s=search_timeout_s,
        elapsed_s=elapsed_s,
    )
    assert render_search_budget_text(snapshot) == expected


def test_render_max_generations_none_renders_unbounded() -> None:
    """Fixtures may supply max_generations=None; render as 'unbounded'."""
    snapshot = SearchBudgetSnapshot(
        max_generations=None,
        completed_generations=4,
        search_timeout_s=None,
        elapsed_s=None,
    )
    assert render_search_budget_text(snapshot) == (
        "- Generations: 4 of unbounded completed\n- Wall-clock: 0.0 min elapsed"
    )


def test_render_with_nonzero_generations_and_full_budget() -> None:
    """Generations and timeout budgets, both partly consumed mid-run."""
    snapshot = SearchBudgetSnapshot(
        max_generations=100,
        completed_generations=3,
        search_timeout_s=3600.0,
        elapsed_s=750.0,
    )
    assert render_search_budget_text(snapshot) == (
        "- Generations: 3 of 100 completed\n"
        "- Wall-clock: 12.5 min elapsed (of 60.0 min budget)"
    )
