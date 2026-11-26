"""Generation-level learning of the PGE probability model (AutoGOAL ``PESearch``).

Once per generation, the decisions of the selected elites are pooled per target
(AutoGOAL ``merge_updates``) and every touched target is updated exactly once with one
rate ``alpha`` (``PGESearch.learning_factor``; AutoGOAL ``update_model``). Targets no
elite touched are left unchanged. Because each target sees the whole pool at once, the
result does not depend on the order of the elites.

With ``n`` pooled observations of a target:

- categorical (AutoGOAL ``DistributionParam``)::

      pi_i <- (1 - beta) * pi_i + beta * c_i / n,    beta = alpha * n / (1 + alpha * n)

  i.e. add ``alpha`` per elite choice to the normalized vector, then renormalize.
- boolean (AutoGOAL ``WeightParam``)::

      p <- (1 - alpha) * p + alpha * mean(values)

- numeric, discrete or continuous (AutoGOAL ``MeanDevParam``)::

      mean <- (1 - alpha) * mean + alpha * mean(values)
      dev  <- (1 - alpha) * dev  + alpha * stdev(values)       (sample stdev, n >= 2)

- structure (AutoGOAL ``UnormalizedWeightParam``, additive, never renormalized)::

      W(a)       <- W(a)       + alpha * count(a)        a in algorithms and __END__
      Delta(p,a) <- Delta(p,a) + alpha * count(p -> a)

  Structure is sampled with score ``W(a) * Delta(prev, a)``. ``W`` follows AutoGOAL
  exactly; the transition deltas ``Delta`` are HyperGOAL's (XAutoLM) extension. Because
  one elite occurrence increments both factors, transition log-odds on a chain grow
  about twice as fast as with AutoGOAL's node-only weights.

Deliberate departures from AutoGOAL. Each stored distribution is the AutoGOAL update
projected onto a floored domain, so no option, boolean or spread can collapse to a point
mass (an absorbing state that sampling can never leave):

- categorical probabilities are kept ``>= CATEGORICAL_FLOOR_RATIO / n_options`` (KL
  projection onto the floored simplex: floored entries are raised, the others rescaled);
- booleans are kept in ``[BOOLEAN_FLOOR, 1 - BOOLEAN_FLOOR]``;
- ``dev >= NUMERIC_DEV_FLOOR_RATIO * (high - low)``, and ``>= DISCRETE_DEV_FLOOR`` for
  discrete domains (below one integer step, rounding makes sampling a point mass);
- ``dev`` is left unchanged when fewer than two elites touched a numeric handle (a single
  value carries no information about spread; AutoGOAL plugs in ``stdev = 0`` there,
  which decays ``dev`` towards zero);
- only successful selected pipelines are pooled (AutoGOAL can pool failed pipelines when
  fewer than ``k`` succeed), and a target is initialized from its declared prior when the
  Base model has never seen it (AutoGOAL silently drops updates for handles only seen
  by epsilon-greedy samplers);
- numeric priors start at ``mean = (low + high) / 2``, ``dev = (high - low) / 6`` on the
  declared bounds, and ``>= DISCRETE_DEV_FLOOR`` for discrete domains so the prior
  already satisfies the floor (AutoGOAL uses ``dev = high - low``), see
  ``hypergoal.optimization.sampling.params.default_numeric_dev``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hypergoal.core.registry import PIPE_SENTINEL_END, PIPE_SENTINEL_START
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import SamplerDecision
from hypergoal.optimization.sampling.params import (
    DISCRETE_DEV_FLOOR,
    default_numeric_dev,
)

LEARNING_RULE = "generation_batch"
"""Identifier recorded in run metadata for the update rule implemented here."""

CATEGORICAL_FLOOR_RATIO = 0.1
BOOLEAN_FLOOR = 0.02
NUMERIC_DEV_FLOOR_RATIO = 0.02

_CATEGORICAL_METHODS = frozenset({"categorical", "choice"})

TargetKey = tuple[str, str, int | None]
"""``(method, target, option_index)`` identity of one learning observation."""


@dataclass(frozen=True, slots=True)
class EliteSample:
    """What one selected, successfully evaluated pipeline contributes to learning."""

    evaluation_id: str
    evaluation_seq: int | None
    pipeline_hash: str
    step_names: tuple[str, ...]
    decisions: tuple[SamplerDecision, ...]


@dataclass(frozen=True, slots=True)
class NumericPool:
    """Pooled elite values of one numeric handle on its declared domain."""

    discrete: bool
    low: float
    high: float
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EliteBatch:
    """Elite observations pooled per target (AutoGOAL ``merge_updates``).

    ``contributors`` maps every observed ``(method, target, option_index)`` to the
    indices (into the pooled elite sequence) of the elites that produced it.
    """

    node_counts: Mapping[str, int]
    transition_counts: Mapping[tuple[str, str], int]
    categorical: Mapping[str, tuple[int, ...]]
    boolean: Mapping[str, tuple[bool, ...]]
    numeric: Mapping[str, NumericPool]
    contributors: Mapping[TargetKey, tuple[int, ...]]


def pool_elites(elites: Sequence[EliteSample]) -> EliteBatch:
    """Pool the decisions of the selected elites per target.

    Raises:
        ValueError: when two elites disagree on a handle's option count, numeric method
            or declared bounds, or a decision has an unsupported method.
    """

    node_counts: dict[str, int] = {}
    transition_counts: dict[tuple[str, str], int] = {}
    categorical: dict[str, list[int]] = {}
    boolean: dict[str, list[bool]] = {}
    numeric: dict[str, tuple[bool, float, float, list[float]]] = {}
    contributors: dict[TargetKey, list[int]] = {}

    def touch(key: TargetKey, elite_index: int) -> None:
        indices = contributors.setdefault(key, [])
        if not indices or indices[-1] != elite_index:
            indices.append(elite_index)

    for elite_index, elite in enumerate(elites):
        prev = PIPE_SENTINEL_START
        for name in (*elite.step_names, PIPE_SENTINEL_END):
            node_counts[name] = node_counts.get(name, 0) + 1
            touch(("pipe_node", name, None), elite_index)
            transition_counts[(prev, name)] = transition_counts.get((prev, name), 0) + 1
            touch(("pipe_transition", f"{prev}->{name}", None), elite_index)
            prev = name

        for decision in elite.decisions:
            target = decision.target
            if decision.method in _CATEGORICAL_METHODS:
                n_options = _decision_n_options(decision)
                if n_options == 1:
                    continue  # nothing to learn on a single-option choice
                counts = categorical.setdefault(target, [0] * n_options)
                if len(counts) != n_options:
                    raise ValueError(
                        f"Inconsistent n_options for categorical handle {target!r}: "
                        f"{len(counts)} vs {n_options}."
                    )
                index = int(decision.value)
                if not 0 <= index < n_options:
                    raise IndexError(
                        f"Categorical index {index} out of range for {target!r} "
                        f"(n_options={n_options})."
                    )
                counts[index] += 1
                touch(("categorical", target, index), elite_index)
            elif decision.method == "boolean":
                boolean.setdefault(target, []).append(bool(decision.value))
                touch(("boolean", target, None), elite_index)
            elif decision.method in {"discrete", "continuous"}:
                if decision.low is None or decision.high is None:
                    raise ValueError(
                        f"Numeric decision {target!r} lacks its declared bounds."
                    )
                domain = (
                    decision.method == "discrete",
                    float(decision.low),
                    float(decision.high),
                )
                pool = numeric.setdefault(target, (*domain, []))
                if pool[:3] != domain:
                    raise ValueError(
                        f"Inconsistent numeric domain for handle {target!r}: "
                        f"{pool[:3]} vs {domain}."
                    )
                pool[3].append(float(decision.value))
                touch((decision.method, target, None), elite_index)
            else:
                raise ValueError(
                    f"Unsupported decision method for learning: {decision.method!r}."
                )

    return EliteBatch(
        node_counts=node_counts,
        transition_counts=transition_counts,
        categorical={target: tuple(c) for target, c in categorical.items()},
        boolean={target: tuple(v) for target, v in boolean.items()},
        numeric={
            target: NumericPool(discrete=d, low=lo, high=hi, values=tuple(values))
            for target, (d, lo, hi, values) in numeric.items()
        },
        contributors={key: tuple(v) for key, v in contributors.items()},
    )


def ensure_targets(model: ProbabilityModel, batch: EliteBatch) -> None:
    """Create every Base-model entry the batch updates, from its declared prior.

    Hyperprior arms sample from a per-generation Effective clone, so the Base model may
    never have seen a handle. It must then start from the prior (uniform categorical,
    ``p = 0.5``, numeric midpoint with ``default_numeric_dev``), never from an elite value.
    """

    for name in batch.node_counts:
        model.ensure_pipe_node_weight(name)
    for prev, nxt in batch.transition_counts:
        model.ensure_pipe_transition_delta(prev, nxt)
    for handle, counts in batch.categorical.items():
        model.ensure_categorical(handle, n_options=len(counts))
    for handle in batch.boolean:
        model.ensure_boolean(handle)
    for handle, pool in batch.numeric.items():
        model.ensure_numeric(
            handle,
            mean=(pool.low + pool.high) / 2.0,
            dev=default_numeric_dev(pool.low, pool.high, discrete=pool.discrete),
        )


def apply_generation_update(
    model: ProbabilityModel, batch: EliteBatch, *, alpha: float
) -> None:
    """Apply one generation-level update to targets created by ``ensure_targets``.

    Raises:
        ValueError: if ``alpha`` is not in ``[0, 1]``.
        KeyError: if a target in ``batch`` was not ensured on ``model``.
    """

    a = validate_learning_factor(alpha)
    if a == 0.0:
        return  # learning disabled: leave every distribution exactly as it is

    for name, count in sorted(batch.node_counts.items()):
        if model.get_pipe_node_weight(name) is None:
            raise KeyError(f"Structure node {name!r} was not ensured before learning.")
        model.update_pipe_node_weight(name, step=a * count)
    for (prev, nxt), count in sorted(batch.transition_counts.items()):
        if model.get_pipe_transition_delta(prev, nxt) is None:
            raise KeyError(
                f"Structure transition {prev!r}->{nxt!r} was not ensured before learning."
            )
        model.update_pipe_transition_delta(prev, nxt, step=a * count)

    for handle, counts in sorted(batch.categorical.items()):
        weights = model.get_categorical(handle, n_options=len(counts))
        if weights is None:
            raise KeyError(f"Categorical {handle!r} was not ensured before learning.")
        model.set_categorical(
            handle,
            weights=blend_categorical(
                weights,
                counts,
                alpha=a,
                floor=CATEGORICAL_FLOOR_RATIO / len(counts),
            ),
        )

    for handle, values in sorted(batch.boolean.items()):
        p_true = model.get_boolean(handle)
        if p_true is None:
            raise KeyError(f"Boolean {handle!r} was not ensured before learning.")
        model.set_boolean(
            handle, p_true=ema_boolean(p_true, values, alpha=a, floor=BOOLEAN_FLOOR)
        )

    for handle, pool in sorted(batch.numeric.items()):
        params = model.get_numeric(handle)
        if params is None:
            raise KeyError(f"Numeric {handle!r} was not ensured before learning.")
        mean, dev = ema_numeric(
            params.mean, params.dev, pool.values, alpha=a, dev_floor=_dev_floor(pool)
        )
        model.set_numeric(handle, mean=mean, dev=dev)


def validate_learning_factor(alpha: float) -> float:
    """Return ``alpha`` as float, raising unless it is a rate in ``[0, 1]``.

    ``0`` disables learning (every update is the identity; useful as an ablation).
    """

    a = float(alpha)
    if not (math.isfinite(a) and 0.0 <= a <= 1.0):
        raise ValueError(f"learning_factor must be in [0, 1] (got {alpha!r}).")
    return a


def blend_categorical(
    weights: Sequence[float],
    counts: Sequence[int],
    *,
    alpha: float,
    floor: float,
) -> list[float]:
    """AutoGOAL ``DistributionParam`` update, projected onto ``p_i >= floor``."""

    if len(weights) != len(counts):
        raise ValueError("weights and counts must have the same length.")
    n = sum(counts)
    if n <= 0:
        raise ValueError("counts must contain at least one observation.")
    probs = _normalize(weights)
    beta = alpha * n / (1.0 + alpha * n)
    blended = [(1.0 - beta) * p + beta * (c / n) for p, c in zip(probs, counts)]
    return floored_simplex(blended, floor)


def ema_boolean(
    p_true: float, values: Sequence[bool], *, alpha: float, floor: float
) -> float:
    """AutoGOAL ``WeightParam`` update, clamped to ``[floor, 1 - floor]``."""

    if not values:
        raise ValueError("values must contain at least one observation.")
    p_new = (1.0 - alpha) * float(p_true) + alpha * (sum(values) / len(values))
    return min(1.0 - floor, max(floor, p_new))


def ema_numeric(
    mean: float,
    dev: float,
    values: Sequence[float],
    *,
    alpha: float,
    dev_floor: float,
) -> tuple[float, float]:
    """AutoGOAL ``MeanDevParam`` update; ``dev`` only moves with >= 2 observations."""

    if not values:
        raise ValueError("values must contain at least one observation.")
    mean_new = (1.0 - alpha) * float(mean) + alpha * statistics.fmean(values)
    dev_new = float(dev)
    if len(values) >= 2:
        dev_new = (1.0 - alpha) * dev_new + alpha * statistics.stdev(values)
    return mean_new, max(dev_new, dev_floor)


def floored_simplex(probs: Sequence[float], floor: float) -> list[float]:
    """Project a probability vector onto ``{q : q_i >= floor, sum(q) = 1}``.

    Entries that would fall below ``floor`` are raised to it and the remaining mass is
    shared among the other entries in proportion to their current values (the
    KL/information projection). Requires ``floor * len(probs) < 1``.
    """

    n = len(probs)
    if floor <= 0.0:
        return [float(p) for p in probs]
    if floor * n >= 1.0:
        raise ValueError(f"floor={floor!r} is infeasible for {n} options.")
    clamped: set[int] = set()
    while True:
        free = [i for i in range(n) if i not in clamped]
        budget = 1.0 - floor * len(clamped)
        mass = sum(float(probs[i]) for i in free)
        if mass <= 0.0:
            share = budget / len(free)
            return [floor if i in clamped else share for i in range(n)]
        newly = {i for i in free if float(probs[i]) * budget / mass < floor}
        if not newly:
            return [
                floor if i in clamped else float(probs[i]) * budget / mass
                for i in range(n)
            ]
        clamped |= newly


def _dev_floor(pool: NumericPool) -> float:
    span = pool.high - pool.low
    floor = NUMERIC_DEV_FLOOR_RATIO * span
    if pool.discrete and span > 0.0:
        floor = max(floor, DISCRETE_DEV_FLOOR)
    return floor


def _decision_n_options(decision: SamplerDecision) -> int:
    if decision.n_options is None or int(decision.n_options) <= 0:
        raise ValueError(
            f"Categorical decision {decision.target!r} must record n_options >= 1."
        )
    return int(decision.n_options)


def _normalize(weights: Sequence[float]) -> list[float]:
    values = [float(w) for w in weights]
    total = sum(values)
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError(f"Cannot normalize categorical weights with sum={total!r}.")
    return [w / total for w in values]
