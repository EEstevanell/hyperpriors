"""Sampler protocol for the core grammar layer.

The core grammar layer must not depend on the optimization layer. However, it needs a
small sampling interface to:
- choose among alternatives (categorical),
- sample primitive distributions (discrete/continuous/boolean),
- support legacy-style `distribution(...)` dispatch.

The optimization layer provides concrete implementations (e.g., `Sampler`, `ModelSampler`,
`ReplaySampler`) that satisfy this protocol.
"""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

T = TypeVar("T")


@runtime_checkable
class SamplerLike(Protocol):
    """Minimal sampler surface required by CFG sampling."""

    def choice(
        self, options: list[T] | tuple[T, ...], handle: str | None = None
    ) -> T: ...

    def categorical(
        self, options: list[T] | tuple[T, ...], handle: str | None = None
    ) -> T: ...

    def discrete(
        self, min: int = 0, max: int = 10, handle: str | None = None
    ) -> int: ...

    def continuous(
        self, min: float = 0.0, max: float = 1.0, handle: str | None = None
    ) -> float: ...

    def boolean(self, handle: str | None = None) -> bool: ...

    def distribution(
        self, name: str, /, *, handle: str | None = None, **kwargs: object
    ) -> object: ...


@runtime_checkable
class SupportsWithAncestor(Protocol):
    """Optional context propagation hook for hierarchical probability models."""

    def with_ancestor(self, symbol: str) -> "SupportsWithAncestor": ...
