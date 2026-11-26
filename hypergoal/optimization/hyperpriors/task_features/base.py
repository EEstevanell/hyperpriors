"""Base protocol for task-feature extractors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from hypergoal.optimization.hyperpriors.task_features.types import TaskFeatureInput


class TaskFeatureExtractor(Protocol):
    """Deterministic extractor contract for prompt task-context features."""

    def name(self) -> str:
        """Stable extractor name for diagnostics."""

    def supports(self, *, input: TaskFeatureInput) -> bool:
        """Return True when this extractor should run for the current task."""

    def extract(self, *, input: TaskFeatureInput) -> Mapping[str, str]:
        """Extract deterministic task-context features."""
