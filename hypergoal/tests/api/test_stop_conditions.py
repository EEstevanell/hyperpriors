from __future__ import annotations

import pytest

from hypergoal.api.runtime.stop_conditions import (
    resolve_max_evaluations,
    resolve_search_timeout_s,
    resolve_termination_reason,
)


def test_resolve_run_stop_knobs_validation() -> None:
    assert resolve_max_evaluations(None) is None
    assert resolve_max_evaluations(3) == 3
    assert resolve_search_timeout_s(None) is None
    assert resolve_search_timeout_s(2.5) == 2.5

    with pytest.raises(ValueError, match="max_evaluations must be >= 1"):
        resolve_max_evaluations(0)

    with pytest.raises(ValueError, match="search_timeout_s must be > 0"):
        resolve_search_timeout_s(0.0)


def test_resolve_termination_reason_uses_eval_timeout_generation_precedence() -> None:
    reason = resolve_termination_reason(
        explicit_reason=None,
        stop_requested=False,
        max_generations=5,
        current_generation=4,
        total_evaluated=10,
        max_evaluations=10,
        elapsed_s=20.0,
        search_timeout_s=5.0,
    )
    assert reason == "max_evaluations_reached"


def test_resolve_termination_reason_prefers_stop_when_requested() -> None:
    reason = resolve_termination_reason(
        explicit_reason=None,
        stop_requested=True,
        max_generations=5,
        current_generation=4,
        total_evaluated=10,
        max_evaluations=10,
        elapsed_s=20.0,
        search_timeout_s=5.0,
    )
    assert reason == "stopped"
