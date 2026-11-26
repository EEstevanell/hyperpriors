from __future__ import annotations

from hypergoal.optimization.sampling import ModelSampler, ProbabilityModel


def test_probability_model_clone_is_deep() -> None:
    model = ProbabilityModel(eps=1e-9)
    model.ensure_categorical("H", n_options=2)
    clone = model.clone()

    clone.set_categorical("H", weights=(0.2, 0.8))
    original = model.get_categorical("H", n_options=2)
    changed = clone.get_categorical("H", n_options=2)
    assert original != changed


def test_model_sampler_without_handle_is_uniform_like_base_sampler() -> None:
    model = ProbabilityModel()
    s1 = ModelSampler(model, random_state=123)
    s2 = ModelSampler(model, random_state=123)
    assert s1.categorical(["A", "B", "C"]) == s2.categorical(["A", "B", "C"])


def test_model_sampler_uses_weights_when_handle_is_provided() -> None:
    model = ProbabilityModel()
    model.set_categorical("H", weights=(1e-9, 1e6))
    sampler = ModelSampler(model, random_state=0)

    assert sampler.categorical(["A", "B"], handle="H") == "B"
    assert sampler.categorical(["A", "B"], handle="H") == "B"
    assert sampler.categorical(["A", "B"], handle="H") == "B"
