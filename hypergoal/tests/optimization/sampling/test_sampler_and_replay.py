from __future__ import annotations

import json

import pytest

from hypergoal.optimization.sampling import (
    ModelSampler,
    ProbabilityModel,
    ReplaySampler,
    Sampler,
)


def test_sampler_is_deterministic_given_seed() -> None:
    s1 = Sampler(random_state=123)
    s2 = Sampler(random_state=123)

    out1 = [
        s1.discrete(0, 10),
        s1.continuous(0.0, 10.0),
        s1.boolean(),
        s1.choice(["A", "B", "C"]),
    ]
    out2 = [
        s2.discrete(0, 10),
        s2.continuous(0.0, 10.0),
        s2.boolean(),
        s2.choice(["A", "B", "C"]),
    ]
    assert out1 == out2


def test_replay_sampler_replays_strictly_and_exports_json_trace() -> None:
    base = Sampler(random_state=0)
    sampler = ReplaySampler(base)

    a = sampler.discrete(0, 10, handle="D")
    b = sampler.boolean(handle="B")
    c = sampler.categorical(["X", "Y", "Z"], handle="C")

    trace = sampler.to_trace()
    json.dumps(trace)  # must be JSON-serializable
    assert trace["0000.method"] == "discrete"
    assert trace["0000.handle"] == "D"
    assert trace["0001.method"] == "boolean"
    assert trace["0001.handle"] == "B"
    assert trace["0002.method"] == "categorical"
    assert trace["0002.handle"] == "C"

    sampler.replay()
    assert sampler.discrete(0, 10, handle="D") == a
    assert sampler.boolean(handle="B") == b
    assert sampler.categorical(["X", "Y", "Z"], handle="C") == c


def test_replay_sampler_rejects_mismatched_args() -> None:
    sampler = ReplaySampler(Sampler(random_state=0))
    _ = sampler.discrete(0, 10, handle="D")

    sampler.replay()
    with pytest.raises(TypeError, match="replay history says args"):
        sampler.discrete(0, 5, handle="D")


def test_replay_sampler_rejects_mismatched_method() -> None:
    sampler = ReplaySampler(Sampler(random_state=0))
    _ = sampler.discrete(0, 10, handle="D")

    sampler.replay()
    with pytest.raises(TypeError, match="comes next"):
        sampler.boolean(handle="D")


def test_replay_sampler_supports_with_ancestor_and_replays_across_children() -> None:
    model = ProbabilityModel()
    model.set_categorical("H", weights=(1e-9, 1e6))
    replay = ReplaySampler(ModelSampler(model, random_state=0))

    child = replay.with_ancestor("P")
    out1 = child.categorical(["A", "B"], handle="H")
    trace1 = replay.to_trace()

    replay.replay()
    child2 = replay.with_ancestor("P")
    out2 = child2.categorical(["A", "B"], handle="H")
    trace2 = replay.to_trace()

    assert out1 == out2
    assert trace1 == trace2


def test_replay_sampler_rejects_mismatched_with_ancestor() -> None:
    model = ProbabilityModel()
    model.set_categorical("H", weights=(1e-9, 1e6))
    replay = ReplaySampler(ModelSampler(model, random_state=0))
    _ = replay.with_ancestor("P").categorical(["A", "B"], handle="H")

    replay.replay()
    with pytest.raises(TypeError, match="replay history says args"):
        _ = replay.with_ancestor("Q")


def test_replay_sampler_supports_weighted_choice() -> None:
    sampler = ReplaySampler(Sampler(random_state=0))
    out1 = sampler.weighted_choice(["A", "B", "C"], weights=[0.0, 0.0, 1.0], handle="W")
    trace1 = sampler.to_trace()
    assert out1 == "C"
    assert trace1["0000.method"] == "weighted_choice"
    assert trace1["0000.handle"] == "W"
    assert trace1["0000.value"] == 2

    sampler.replay()
    out2 = sampler.weighted_choice(["A", "B", "C"], weights=[0.0, 0.0, 1.0], handle="W")
    trace2 = sampler.to_trace()
    assert out2 == out1
    assert trace2 == trace1
