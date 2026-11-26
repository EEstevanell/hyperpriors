from __future__ import annotations

from hypergoal.optimization.search.selectors import NSGAIISelector


def test_nsga2_non_dominated_front_and_crowding_selects_boundaries() -> None:
    selector = NSGAIISelector()

    # Three points on the first front and one dominated point.
    # maximize = (True, True)
    fitness = (
        (1.0, 1.0),  # A
        (0.0, 2.0),  # B (boundary on obj2)
        (2.0, 0.0),  # C (boundary on obj1)
        (0.0, 0.0),  # D (dominated)
    )
    maximize = (True, True)

    selected = selector.select(fitness, k=2, maximize=maximize)
    # Crowding distance should prefer the two boundary points (B and C).
    assert set(selected) == {1, 2}


def test_nsga2_single_objective_degenerates_to_top_k() -> None:
    selector = NSGAIISelector()
    fitness = ((0.2,), (0.5,), (0.1,))
    selected = selector.select(fitness, k=2, maximize=(True,))
    assert selected == [1, 0]
