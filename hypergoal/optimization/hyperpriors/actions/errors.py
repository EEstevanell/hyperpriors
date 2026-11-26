"""Typed errors for the Hyperpriors Actions DSL core."""

from __future__ import annotations

from collections.abc import Mapping


class HyperpriorsActionError(RuntimeError):
    """Base class for Hyperpriors Actions DSL runtime failures."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.details: dict[str, object] = dict(details or {})


class HyperpriorsActionPayloadError(HyperpriorsActionError):
    """Raised when an ActionEnvelope/ActionSurfaceIndex payload is structurally invalid."""


class HyperpriorsPredicateError(HyperpriorsActionError):
    """Raised when a predicate AST is invalid or exceeds budgets."""


class HyperpriorsOverlayApplyError(HyperpriorsActionError):
    """Raised when applying accepted overlays fails (should be rare and actionable)."""
