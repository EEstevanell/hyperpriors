"""Typed contracts for task-feature extraction used by Hyperpriors prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hypergoal.optimization.search.state import SearchState

UNKNOWN_TASK_FEATURE_VALUE = "unknown"

TaskFeatureMap = dict[str, str]


@dataclass(frozen=True, slots=True)
class TaskFeatureInput:
    """Runtime input passed to task-feature extractors."""

    state: "SearchState"
    dataset_description: str | None = None


def normalize_task_feature_value(value: object) -> str:
    """Return a normalized task-feature value or the canonical unknown sentinel."""

    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return UNKNOWN_TASK_FEATURE_VALUE
