"""Model-backed sampler (handle-only for probability keys).

This sampler:
- preserves the base `Sampler` API,
- consults a `ProbabilityModel` when a handle is provided,
- carries an ancestor stack *only* for RNG scoping and trace readability,
- records sampling decisions so Search can apply reward-weighted learning.

Important:
    The probability model keys are handle-only. Ancestors are not used to build
    probability identities (no hierarchical `context_key` semantics).
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass
import math
from typing import TypeVar

from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.params import default_numeric_dev
from hypergoal.optimization.sampling.sampler import Sampler

T = TypeVar("T")


def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


_NUMERIC_METHODS = frozenset({"discrete", "continuous"})


@dataclass(frozen=True, slots=True)
class SamplerDecision:
    """A single sampling decision, recorded for learning.

    Numeric decisions carry the *declared* domain bounds (``low``/``high``, the
    arguments of ``discrete``/``continuous`` before any Hyperpriors clamp or uniform
    interval is intersected), so decisions sampled from the Effective model, the Base
    model and the epsilon-greedy blank model always agree on a handle's domain.
    """

    method: str
    target: str
    value: int | float | bool
    n_options: int | None = None
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if self.method in _NUMERIC_METHODS:
            if self.low is None or self.high is None:
                raise ValueError(
                    f"Numeric decision for {self.target!r} must record its declared "
                    "bounds (low/high)."
                )
            if float(self.low) > float(self.high):
                raise ValueError(
                    f"Numeric decision for {self.target!r} has low > high "
                    f"({self.low!r} > {self.high!r})."
                )
        elif self.low is not None or self.high is not None:
            raise ValueError(
                f"Only numeric decisions carry bounds (method={self.method!r})."
            )


@dataclass(slots=True)
class _DecisionSink:
    decisions: list[SamplerDecision]


class ModelSampler(Sampler):
    """Sampler that consults a `ProbabilityModel` when handles are provided."""

    def __init__(
        self,
        model: ProbabilityModel,
        *,
        ancestors: list[str] | None = None,
        random_state: int | None = None,
        _sink: _DecisionSink | None = None,
    ) -> None:
        super().__init__(random_state=random_state)
        self._model = model
        self._ancestors = list(ancestors or [])
        self._sink = _DecisionSink(decisions=[]) if _sink is None else _sink

    @property
    def model(self) -> ProbabilityModel:
        return self._model

    @property
    def ancestors(self) -> tuple[str, ...]:
        return tuple(self._ancestors)

    @property
    def decisions(self) -> tuple[SamplerDecision, ...]:
        """Recorded decisions (what was chosen), in order."""

        return tuple(self._sink.decisions)

    def with_ancestor(self, symbol: str) -> "ModelSampler":
        """Return a child sampler with appended ancestor context.

        Uses a derived RNG seed to keep behavior deterministic while preventing
        child samplers from sharing the same RNG stream.

        Important:
            The returned sampler shares a single decision sink with its parent so Search can
            apply learning updates from the full derivation (even when grammars create many
            derived samplers).
        """

        if not symbol:
            raise ValueError("symbol must not be empty.")
        child_seed = self._rng.getrandbits(32)
        return ModelSampler(
            model=self._model,
            ancestors=[*self._ancestors, symbol],
            random_state=child_seed,
            _sink=self._sink,
        )

    def boolean(self, handle: str | None = None) -> bool:
        if handle is None:
            return super().boolean(handle=handle)
        p_true = self._model.ensure_boolean(handle)
        p = _clamp(float(p_true), 0.0, 1.0)
        value = self._rng.random() < p
        self._sink.decisions.append(
            SamplerDecision(method="boolean", target=handle, value=bool(value))
        )
        return bool(value)

    def discrete(self, min: int = 0, max: int = 10, handle: str | None = None) -> int:
        if handle is None:
            return super().discrete(min=min, max=max, handle=handle)

        if int(min) > int(max):
            raise ValueError("min must be <= max.")
        min_eff, max_eff = self._intersect_numeric_clamp_int(
            handle, min_v=int(min), max_v=int(max)
        )
        if min_eff > max_eff:
            raise ValueError("min must be <= max.")

        uniform = self._intersect_numeric_uniform_int(
            handle, min_v=int(min_eff), max_v=int(max_eff)
        )
        if uniform is not None:
            value = self._rng.randint(int(uniform[0]), int(uniform[1]))
            self._record_numeric("discrete", handle, int(value), min, max)
            return int(value)

        params = self._model.get_numeric(handle)
        if params is None:
            mean0 = (float(min_eff) + float(max_eff)) / 2.0
            dev0 = default_numeric_dev(float(min_eff), float(max_eff), discrete=True)
            self._model.ensure_numeric(handle, mean=mean0, dev=dev0)
            params = self._model.get_numeric(handle)
            if params is None:  # pragma: no cover - defensive
                raise ValueError("ensure_numeric failed to initialize numeric params.")

        # Round (not truncate): ``int()`` biases draws towards zero by ~0.5.
        value = round(
            self._rng.gauss(float(params.mean), float(params.dev))
            if float(params.dev) > 0.0
            else float(params.mean)
        )
        value = builtins.min(builtins.max(value, int(min_eff)), int(max_eff))
        self._record_numeric("discrete", handle, int(value), min, max)
        return int(value)

    def continuous(
        self, min: float = 0.0, max: float = 1.0, handle: str | None = None
    ) -> float:
        if handle is None:
            return super().continuous(min=min, max=max, handle=handle)

        if float(min) > float(max):
            raise ValueError("min must be <= max.")
        min_eff, max_eff = self._intersect_numeric_clamp_float(
            handle, min_v=float(min), max_v=float(max)
        )
        if min_eff > max_eff:
            raise ValueError("min must be <= max.")

        uniform = self._intersect_numeric_uniform_float(
            handle, min_v=float(min_eff), max_v=float(max_eff)
        )
        if uniform is not None:
            value = self._rng.uniform(float(uniform[0]), float(uniform[1]))
            self._record_numeric("continuous", handle, float(value), min, max)
            return float(value)

        params = self._model.get_numeric(handle)
        if params is None:
            mean0 = (float(min_eff) + float(max_eff)) / 2.0
            dev0 = default_numeric_dev(float(min_eff), float(max_eff))
            self._model.ensure_numeric(handle, mean=mean0, dev=dev0)
            params = self._model.get_numeric(handle)
            if params is None:  # pragma: no cover - defensive
                raise ValueError("ensure_numeric failed to initialize numeric params.")

        value = (
            float(self._rng.gauss(float(params.mean), float(params.dev)))
            if float(params.dev) > 0.0
            else float(params.mean)
        )
        value = builtins.min(builtins.max(float(value), float(min_eff)), float(max_eff))
        self._record_numeric("continuous", handle, float(value), min, max)
        return float(value)

    def _record_numeric(
        self,
        method: str,
        handle: str,
        value: int | float,
        declared_min: float,
        declared_max: float,
    ) -> None:
        self._sink.decisions.append(
            SamplerDecision(
                method=method,
                target=handle,
                value=value,
                low=float(declared_min),
                high=float(declared_max),
            )
        )

    def _categorical_index(self, n_options: int, *, handle: str | None) -> int:
        if handle is None:
            return super()._categorical_index(n_options, handle=handle)

        if n_options <= 0:
            raise ValueError("options must be non-empty.")
        if n_options == 1:
            self._sink.decisions.append(
                SamplerDecision(
                    method="categorical",
                    target=handle,
                    value=0,
                    n_options=1,
                )
            )
            return 0

        weights = self._model.ensure_categorical(handle, n_options=int(n_options))
        total = float(sum(weights))
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(
                "Degenerate categorical distribution for handle="
                f"{handle!r}: sum(weights)={total!r}."
            )
        idx = int(self._rng.choices(range(int(n_options)), weights=weights, k=1)[0])
        self._sink.decisions.append(
            SamplerDecision(
                method="categorical",
                target=handle,
                value=int(idx),
                n_options=int(n_options),
            )
        )
        return int(idx)

    def _intersect_numeric_clamp_float(
        self, handle: str, *, min_v: float, max_v: float
    ) -> tuple[float, float]:
        if min_v > max_v:
            raise ValueError("min must be <= max.")
        clamp = self._model.get_numeric_clamp(handle)
        if clamp is None:
            return float(min_v), float(max_v)
        clamp_min, clamp_max = float(clamp[0]), float(clamp[1])
        min_eff = max(float(min_v), clamp_min)
        max_eff = min(float(max_v), clamp_max)
        if min_eff > max_eff:
            raise ValueError("Numeric clamp does not intersect the provided bounds.")
        return float(min_eff), float(max_eff)

    def _intersect_numeric_clamp_int(
        self, handle: str, *, min_v: int, max_v: int
    ) -> tuple[int, int]:
        if min_v > max_v:
            raise ValueError("min must be <= max.")
        clamp = self._model.get_numeric_clamp(handle)
        if clamp is None:
            return int(min_v), int(max_v)
        clamp_min, clamp_max = float(clamp[0]), float(clamp[1])
        min_eff = max(int(min_v), int(math.ceil(clamp_min)))
        max_eff = min(int(max_v), int(math.floor(clamp_max)))
        if min_eff > max_eff:
            raise ValueError("Numeric clamp does not intersect the provided bounds.")
        return int(min_eff), int(max_eff)

    def _intersect_numeric_uniform_float(
        self, handle: str, *, min_v: float, max_v: float
    ) -> tuple[float, float] | None:
        interval = self._model.get_numeric_uniform(handle)
        if interval is None:
            return None
        min_eff = max(float(min_v), float(interval[0]))
        max_eff = min(float(max_v), float(interval[1]))
        if min_eff > max_eff:
            raise ValueError(
                "Numeric uniform interval does not intersect the provided bounds."
            )
        return float(min_eff), float(max_eff)

    def _intersect_numeric_uniform_int(
        self, handle: str, *, min_v: int, max_v: int
    ) -> tuple[int, int] | None:
        interval = self._model.get_numeric_uniform(handle)
        if interval is None:
            return None
        min_eff = max(int(min_v), int(math.ceil(float(interval[0]))))
        max_eff = min(int(max_v), int(math.floor(float(interval[1]))))
        if min_eff > max_eff:
            raise ValueError(
                "Numeric uniform interval does not intersect the provided bounds."
            )
        return int(min_eff), int(max_eff)
