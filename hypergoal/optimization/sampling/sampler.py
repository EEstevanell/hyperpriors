"""Sampling primitives.

This module intentionally preserves the *shape* of the legacy AutoGOAL/XAutoLM
`Sampler` API (choice/discrete/continuous/boolean/categorical), while keeping
dependencies stdlib-only.

The sampling layer is *not* responsible for learning updates. Learning is owned
by Search (PGE), which uses traces/updates produced during sampling.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from random import Random
from typing import TypeVar

T = TypeVar("T")


class Sampler:
    """RNG-backed sampling primitives.

    Args:
        random_state: Optional seed for deterministic sampling.
    """

    def __init__(self, *, random_state: int | None = None) -> None:
        self._rng = Random(random_state)

    def with_ancestor(self, symbol: str) -> "Sampler":
        """Return a child sampler namespaced under an ancestor symbol.

        The base sampler is uniform and ignores handles, so ancestor context does not
        affect sampling; we return `self` for API compatibility with model-backed samplers
        and to support CFG sampling under `ReplaySampler`.
        """

        _ = symbol
        return self

    def choice(self, options: list[T] | tuple[T, ...], handle: str | None = None) -> T:
        """Alias for categorical sampling.

        Args:
            options: Candidate values.
            handle: Optional stable identifier for this decision point.
                The base sampler ignores it, but model-based samplers use it.
        """

        return self.categorical(options, handle=handle)

    def distribution(
        self, name: str, /, *, handle: str | None = None, **kwargs: object
    ) -> object:
        """Dispatch to a specific distribution by name.

        Args:
            name: One of ``"discrete"``, ``"continuous"``, ``"boolean"``, ``"categorical"``.
            handle: Optional stable identifier for this decision point.
            **kwargs: Distribution-specific parameters.
        """

        try:
            method = getattr(self, name)
        except AttributeError as e:
            raise ValueError(f"Unrecognized distribution name: {name!r}") from e
        return method(handle=handle, **kwargs)

    def discrete(self, min: int = 0, max: int = 10, handle: str | None = None) -> int:
        """Sample an integer uniformly from ``[min, max]`` (inclusive)."""

        if min > max:
            raise ValueError("min must be <= max.")
        # Base sampler ignores handle.
        return self._rng.randint(min, max)

    def continuous(
        self, min: float = 0.0, max: float = 1.0, handle: str | None = None
    ) -> float:
        """Sample a float uniformly from ``[min, max]``."""

        if min > max:
            raise ValueError("min must be <= max.")
        return self._rng.uniform(min, max)

    def boolean(self, handle: str | None = None) -> bool:
        """Sample a boolean uniformly."""

        return self._rng.random() < 0.5

    def _categorical_index(self, n_options: int, *, handle: str | None) -> int:
        """Sample an index from ``range(n_options)``.

        Subclasses override this to implement non-uniform sampling.
        """

        if n_options <= 0:
            raise ValueError("options must be non-empty.")
        _ = handle
        return self._rng.randrange(n_options)

    def _categorical_index_from_weights(
        self, weights: Sequence[float], *, handle: str | None
    ) -> int:
        """Sample an index from ``range(len(weights))`` using unnormalized weights.

        Subclasses may override this to implement model-backed weighted sampling.
        """

        _ = handle
        if len(weights) <= 0:
            raise ValueError("weights must be non-empty.")
        ws = [float(w) for w in weights]
        if any((not math.isfinite(w)) or w < 0.0 for w in ws):
            raise ValueError("weights must be finite and >= 0.")
        if sum(ws) <= 0.0:
            raise ValueError("weights must sum to a value > 0.")
        return int(self._rng.choices(range(len(ws)), weights=ws, k=1)[0])

    def categorical(
        self, options: list[T] | tuple[T, ...], handle: str | None = None
    ) -> T:
        """Sample one element from options (uniform in the base sampler)."""

        idx = self._categorical_index(len(options), handle=handle)
        return options[idx]

    def weighted_choice(
        self,
        options: list[T] | tuple[T, ...],
        *,
        weights: Sequence[float],
        handle: str | None = None,
    ) -> T:
        """Sample one element from options using explicit weights."""

        if len(options) != len(weights):
            raise ValueError("options/weights length mismatch.")
        idx = self._categorical_index_from_weights(weights, handle=handle)
        return options[int(idx)]

    def weighted_categorical(
        self,
        options: list[T] | tuple[T, ...],
        *,
        weights: Sequence[float],
        handle: str | None = None,
    ) -> T:
        """Alias for weighted categorical sampling."""

        return self.weighted_choice(options, weights=weights, handle=handle)
