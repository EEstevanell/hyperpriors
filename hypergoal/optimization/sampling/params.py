"""Parameter containers for probability models.

These are intentionally small, typed containers. They own no learning rule: the
generation-level update lives in ``hypergoal.optimization.search.learning``.
"""

from __future__ import annotations

from dataclasses import dataclass

DISCRETE_DEV_FLOOR = 0.5
"""Minimum spread of a discrete (integer) domain with more than one value: below one
integer step, rounding turns Gaussian sampling into a point mass."""


def default_numeric_dev(min_v: float, max_v: float, *, discrete: bool = False) -> float:
    """Default Gaussian spread for a numeric domain: one sixth of its span.

    Shared by the sampler prior, the Base-model initialization used by learning and
    the Hyperpriors overlay fallback. A zero (or negative) span yields ``1e-6`` so the
    spread stays strictly positive; sampling such a domain is a point mass anyway.
    Discrete domains with more than one value start at ``>= DISCRETE_DEV_FLOOR`` so the
    prior already satisfies the floor that learning maintains.

    AutoGOAL uses ``dev = max - min``, which with a centered mean sends ~62% of the
    initial draws outside the bounds (they are clamped onto them); ``span / 6`` keeps
    ~99.7% of the mass inside.
    """

    span = float(max_v) - float(min_v)
    if discrete and span > 0.0:
        return max(DISCRETE_DEV_FLOOR, span / 6.0)
    return max(1e-6, span / 6.0)


@dataclass(frozen=True, slots=True)
class CategoricalParam:
    """Weights for a categorical distribution.

    Weights created by the probability model and by learning are normalized (sum to 1);
    sampling and Hyperpriors overlays only depend on their ratios.
    """

    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.weights) == 0:
            raise ValueError("CategoricalParam.weights must be non-empty.")
        if any(w < 0 for w in self.weights):
            raise ValueError("CategoricalParam.weights must be non-negative.")


@dataclass(frozen=True, slots=True)
class BooleanParam:
    """Bernoulli parameter."""

    p_true: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.p_true <= 1.0):
            raise ValueError("BooleanParam.p_true must be in [0, 1].")


@dataclass(frozen=True, slots=True)
class NumericParam:
    """A simple Gaussian-like numeric parameterization.

    This is used for both discrete and continuous sampling.
    """

    mean: float
    dev: float

    def __post_init__(self) -> None:
        if self.dev < 0:
            raise ValueError("NumericParam.dev must be >= 0.")
