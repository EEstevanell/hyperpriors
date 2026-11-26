"""Typed runtime errors for the hierarchical Hyperpriors strategy."""

from __future__ import annotations


class HierarchicalHyperpriorError(RuntimeError):
    """Base error for hierarchical Hyperpriors runtime failures."""

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.details: dict[str, object] = details or {}


class HierarchicalClusterInventoryError(HierarchicalHyperpriorError):
    """Raised when the deterministic cluster inventory cannot be constructed."""


class HierarchicalStageValidationError(HierarchicalHyperpriorError):
    """Raised when one hierarchical stage emits invalid or unreachable decisions."""


class HierarchicalStageExecutionError(HierarchicalHyperpriorError):
    """Raised when one hierarchical stage fails and the generation must abort."""


class HierarchicalMemoryOutputRejectedError(HierarchicalHyperpriorError):
    """Raised when the memory stage's LLM output fails schema or content validation.

    The memory stage runs after the generation's actions are compiled and its output is
    advisory continuity text, so callers record the rejection and continue without a
    continuity record for the generation.
    """
