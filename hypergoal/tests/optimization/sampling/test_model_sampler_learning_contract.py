from __future__ import annotations

from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.model import ProbabilityModel


def test_model_sampler_with_ancestor_shares_decision_sink() -> None:
    model = ProbabilityModel()
    sampler = ModelSampler(model, random_state=0)
    child = sampler.with_ancestor("A")
    _ = child.boolean(handle="H")

    # Decisions must be visible from the parent sampler.
    assert len(sampler.decisions) == 1
    assert sampler.decisions[0].method == "boolean"
    assert sampler.decisions[0].target == "H"


def test_model_sampler_records_n_options_for_categorical_decisions() -> None:
    model = ProbabilityModel()
    sampler = ModelSampler(model, random_state=1)
    idx = sampler._categorical_index(3, handle="X")  # noqa: SLF001
    assert 0 <= idx < 3
    assert len(sampler.decisions) == 1
    assert sampler.decisions[0].n_options == 3
    assert sampler.decisions[0].target == "X"
