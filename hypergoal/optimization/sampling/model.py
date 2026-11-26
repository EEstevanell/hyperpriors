"""Probability model for sampling + learning.

This model is intentionally simple and debuggable:

- Pipeline structure learning is represented explicitly as:
  - global node weights: ``W(AlgName)``
  - first-order transition deltas: ``Δ(PrevAlgName, NextAlgName)``
    where ``PrevAlgName`` / ``NextAlgName`` may include the reserved sentinels
    ``"__START__"`` and ``"__END__"``.

- Hyperparameter/parameter learning is handle-only:
  distributions are keyed by a stable handle string like ``"Algorithm_param"``.

There is no hierarchical context key and no fallback-by-depth.

The model is a get/ensure/set container: it owns no learning rule. The generation-level
(AutoGOAL ``PESearch``) update lives in ``hypergoal.optimization.search.learning``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from hypergoal.core.registry import PIPE_SENTINEL_END, PIPE_SENTINEL_START
from hypergoal.optimization.sampling.params import (
    BooleanParam,
    CategoricalParam,
    NumericParam,
)


@dataclass(slots=True)
class ProbabilityModel:
    """Probability model for sampling + learning.

    Notes:
        - This model owns no learning rule or rate; Search pools the selected elites of a
          generation and writes the result through the ``update_pipe_*`` / ``set_*``
          methods (see ``hypergoal.optimization.search.learning``).
        - Strict positivity invariants are enforced for structure weights/deltas.
        - Categorical weights created here are normalized (``1/n`` each).
    """

    eps: float = 1e-9

    _pipe_node_weight: dict[str, float] = field(default_factory=dict)
    _pipe_transition_delta: dict[tuple[str, str], float] = field(default_factory=dict)

    _categorical: dict[str, CategoricalParam] = field(default_factory=dict)
    _boolean: dict[str, BooleanParam] = field(default_factory=dict)
    _numeric: dict[str, NumericParam] = field(default_factory=dict)
    _numeric_clamp: dict[str, tuple[float, float]] = field(default_factory=dict)
    _numeric_uniform: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.eps > 0.0):
            raise ValueError("eps must be > 0.")

    def clone(self) -> "ProbabilityModel":
        """Deep copy for Base->Effective overlays."""

        return ProbabilityModel(
            eps=float(self.eps),
            _pipe_node_weight=dict(self._pipe_node_weight),
            _pipe_transition_delta=dict(self._pipe_transition_delta),
            _categorical=dict(self._categorical),
            _boolean=dict(self._boolean),
            _numeric=dict(self._numeric),
            _numeric_clamp=dict(self._numeric_clamp),
            _numeric_uniform=dict(self._numeric_uniform),
        )

    def distribution_counts(self) -> dict[str, int]:
        """Return current distribution-key counts by family."""

        return {
            "pipe_node": len(self._pipe_node_weight),
            "pipe_transition": len(self._pipe_transition_delta),
            "categorical": len(self._categorical),
            "boolean": len(self._boolean),
            "numeric": len(self._numeric),
            "numeric_clamp": len(self._numeric_clamp),
            "numeric_uniform": len(self._numeric_uniform),
        }

    # ---- Structure (pipeline nodes + transitions) ----

    def ensure_pipe_node_weight(self, alg_name: str) -> float:
        if not alg_name:
            raise ValueError("alg_name must not be empty.")
        w = self._pipe_node_weight.get(alg_name)
        if w is None:
            w = 1.0
            self._pipe_node_weight[alg_name] = w
        if not math.isfinite(float(w)) or float(w) <= 0.0:
            raise ValueError(
                "Invalid pipe node weight: expected a finite value > 0. "
                f"Got W({alg_name!r})={w!r}."
            )
        return float(w)

    def get_pipe_node_weight(self, alg_name: str) -> float | None:
        """Return current node weight without mutating model state."""

        if not alg_name:
            raise ValueError("alg_name must not be empty.")
        weight = self._pipe_node_weight.get(alg_name)
        if weight is None:
            return None
        value = float(weight)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                "Invalid pipe node weight: expected a finite value > 0. "
                f"Got W({alg_name!r})={weight!r}."
            )
        return value

    def ensure_pipe_transition_delta(self, prev: str, nxt: str) -> float:
        if not prev:
            raise ValueError("prev must not be empty.")
        if not nxt:
            raise ValueError("nxt must not be empty.")
        d = self._pipe_transition_delta.get((prev, nxt))
        if d is None:
            d = 1.0
            self._pipe_transition_delta[(prev, nxt)] = d
        if not math.isfinite(float(d)) or float(d) <= 0.0:
            raise ValueError(
                "Invalid pipe transition delta: expected a finite value > 0. "
                f"Got Δ({prev!r},{nxt!r})={d!r}."
            )
        return float(d)

    def get_pipe_transition_delta(self, prev: str, nxt: str) -> float | None:
        """Return current transition delta without mutating model state."""

        if not prev:
            raise ValueError("prev must not be empty.")
        if not nxt:
            raise ValueError("nxt must not be empty.")
        delta = self._pipe_transition_delta.get((prev, nxt))
        if delta is None:
            return None
        value = float(delta)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                "Invalid pipe transition delta: expected a finite value > 0. "
                f"Got Δ({prev!r},{nxt!r})={delta!r}."
            )
        return value

    def update_pipe_node_weight(self, alg_name: str, *, step: float) -> None:
        before = self.ensure_pipe_node_weight(alg_name)
        after = max(float(self.eps), before + float(step))
        if not math.isfinite(after):
            raise ValueError(
                f"Non-finite pipe node weight update for {alg_name!r}: "
                f"before={before!r}, step={step!r}."
            )
        self._pipe_node_weight[alg_name] = float(after)

    def update_pipe_transition_delta(self, prev: str, nxt: str, *, step: float) -> None:
        before = self.ensure_pipe_transition_delta(prev, nxt)
        after = max(float(self.eps), before + float(step))
        if not math.isfinite(after):
            raise ValueError(
                "Non-finite pipe transition delta update for "
                f"{prev!r}->{nxt!r}: before={before!r}, step={step!r}."
            )
        self._pipe_transition_delta[(prev, nxt)] = float(after)

    # ---- Parameters (handle-only) ----

    def get_categorical(
        self, handle: str, *, n_options: int
    ) -> tuple[float, ...] | None:
        if not handle:
            raise ValueError("handle must not be empty.")
        if n_options <= 0:
            raise ValueError("n_options must be >= 1.")
        params = self._categorical.get(handle)
        if params is None:
            return None
        if len(params.weights) != n_options:
            raise ValueError(
                "Categorical distribution option count mismatch for "
                f"handle={handle!r} (expected {n_options}, got {len(params.weights)})."
            )
        if any(
            (not math.isfinite(float(w))) or float(w) <= 0.0 for w in params.weights
        ):
            raise ValueError(
                "Categorical distribution contains non-positive or non-finite weights "
                f"for handle={handle!r}."
            )
        return params.weights

    def ensure_categorical(self, handle: str, *, n_options: int) -> tuple[float, ...]:
        existing = self.get_categorical(handle, n_options=n_options)
        if existing is not None:
            return existing
        n = int(n_options)
        weights = tuple(1.0 / n for _ in range(n))
        self._categorical[handle] = CategoricalParam(weights=weights)
        return weights

    def set_categorical(
        self, handle: str, *, weights: list[float] | tuple[float, ...]
    ) -> None:
        if not handle:
            raise ValueError("handle must not be empty.")
        if len(weights) <= 0:
            raise ValueError("weights must be non-empty.")
        out = tuple(max(float(self.eps), float(w)) for w in weights)
        if not all(math.isfinite(float(w)) for w in out):
            raise ValueError("weights must be finite.")
        self._categorical[handle] = CategoricalParam(weights=out)

    def get_boolean(self, handle: str) -> float | None:
        if not handle:
            raise ValueError("handle must not be empty.")
        params = self._boolean.get(handle)
        return None if params is None else float(params.p_true)

    def ensure_boolean(self, handle: str) -> float:
        existing = self.get_boolean(handle)
        if existing is not None:
            return existing
        self._boolean[handle] = BooleanParam(p_true=0.5)
        return 0.5

    def set_boolean(self, handle: str, *, p_true: float) -> None:
        if not handle:
            raise ValueError("handle must not be empty.")
        self._boolean[handle] = BooleanParam(p_true=float(p_true))

    def get_numeric(self, handle: str) -> NumericParam | None:
        if not handle:
            raise ValueError("handle must not be empty.")
        return self._numeric.get(handle)

    def ensure_numeric(
        self, handle: str, *, mean: float, dev: float
    ) -> tuple[float, float]:
        if not handle:
            raise ValueError("handle must not be empty.")
        existing = self._numeric.get(handle)
        if existing is not None:
            return float(existing.mean), float(existing.dev)
        mean_f = float(mean)
        dev_f = max(0.0, float(dev))
        if not math.isfinite(mean_f) or not math.isfinite(dev_f):
            raise ValueError("mean/dev must be finite.")
        self._numeric[handle] = NumericParam(mean=mean_f, dev=dev_f)
        return mean_f, dev_f

    def set_numeric(self, handle: str, *, mean: float, dev: float) -> None:
        if not handle:
            raise ValueError("handle must not be empty.")
        mean_f = float(mean)
        dev_f = max(0.0, float(dev))
        if not math.isfinite(mean_f) or not math.isfinite(dev_f):
            raise ValueError("mean/dev must be finite.")
        self._numeric[handle] = NumericParam(mean=mean_f, dev=dev_f)

    def get_numeric_clamp(self, handle: str) -> tuple[float, float] | None:
        if not handle:
            raise ValueError("handle must not be empty.")
        return self._numeric_clamp.get(handle)

    def set_numeric_clamp(self, handle: str, *, min: float, max: float) -> None:
        if not handle:
            raise ValueError("handle must not be empty.")
        if float(min) > float(max):
            raise ValueError("min must be <= max.")
        self._numeric_clamp[handle] = (float(min), float(max))

    def get_numeric_uniform(self, handle: str) -> tuple[float, float] | None:
        if not handle:
            raise ValueError("handle must not be empty.")
        interval = self._numeric_uniform.get(handle)
        if interval is None:
            return None
        return float(interval[0]), float(interval[1])

    def set_numeric_uniform(self, handle: str, *, min: float, max: float) -> None:
        if not handle:
            raise ValueError("handle must not be empty.")
        minimum = float(min)
        maximum = float(max)
        if not (math.isfinite(minimum) and math.isfinite(maximum)):
            raise ValueError("numeric uniform bounds must be finite.")
        if minimum > maximum:
            raise ValueError("min must be <= max.")
        self._numeric_uniform[handle] = (minimum, maximum)

    def clear_numeric_uniform(self, handle: str) -> None:
        if not handle:
            raise ValueError("handle must not be empty.")
        self._numeric_uniform.pop(handle, None)

    @staticmethod
    def pipe_sentinel_start() -> str:
        """Return the reserved sentinel used for first-step transitions."""

        return PIPE_SENTINEL_START

    @staticmethod
    def pipe_sentinel_end() -> str:
        """Return the reserved sentinel used for termination transitions."""

        return PIPE_SENTINEL_END
