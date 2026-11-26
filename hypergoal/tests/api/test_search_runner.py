from __future__ import annotations

from dataclasses import dataclass

from hypergoal.api.runtime.search_runner import (
    read_search_termination_reason,
    run_search_algorithm,
)


@dataclass(slots=True)
class _DummySearchState:
    run_id: str = "run"


@dataclass(slots=True)
class _DummyEvaluator:
    pass


@dataclass(slots=True)
class _DummyStore:
    pass


def test_run_search_algorithm_passes_new_stop_kwargs_when_supported() -> None:
    captured: dict[str, object] = {}

    class _Search:
        def run(
            self,
            initial_state,  # noqa: ANN001
            evaluator,  # noqa: ANN001
            *,
            max_generations: int,
            max_evaluations: int | None = None,
            search_timeout_s: float | None = None,
            persistence=None,  # noqa: ANN001
        ) -> list[object]:
            _ = initial_state, evaluator
            captured["max_generations"] = max_generations
            captured["max_evaluations"] = max_evaluations
            captured["search_timeout_s"] = search_timeout_s
            captured["persistence"] = persistence
            return []

    search = _Search()
    _ = run_search_algorithm(
        search_algorithm=search,
        state=_DummySearchState(),
        evaluator=_DummyEvaluator(),
        max_generations=4,
        max_evaluations=9,
        search_timeout_s=2.5,
        persistence=_DummyStore(),
    )

    assert captured["max_generations"] == 4
    assert captured["max_evaluations"] == 9
    assert captured["search_timeout_s"] == 2.5
    assert captured["persistence"] is not None


def test_run_search_algorithm_omits_unknown_stop_kwargs_for_legacy_custom_search() -> (
    None
):
    captured: dict[str, object] = {}

    class _LegacySearch:
        def run(
            self,
            initial_state,  # noqa: ANN001
            evaluator,  # noqa: ANN001
            *,
            max_generations: int,
        ) -> list[object]:
            _ = initial_state, evaluator
            captured["max_generations"] = max_generations
            return []

    _ = run_search_algorithm(
        search_algorithm=_LegacySearch(),
        state=_DummySearchState(),
        evaluator=_DummyEvaluator(),
        max_generations=3,
        max_evaluations=7,
        search_timeout_s=5.0,
        persistence=_DummyStore(),
    )

    assert captured["max_generations"] == 3


def test_read_search_termination_reason_prefers_canonical_values() -> None:
    class _SearchWithReason:
        last_termination_reason = "max_evaluations_reached"

    class _SearchWithInvalidReason:
        termination_reason = "completed"

    assert (
        read_search_termination_reason(_SearchWithReason()) == "max_evaluations_reached"
    )
    assert read_search_termination_reason(_SearchWithInvalidReason()) is None
