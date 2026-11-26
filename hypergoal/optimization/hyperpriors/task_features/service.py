"""Deterministic composition service for task-feature extractors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError
from hypergoal.optimization.hyperpriors.task_features.base import TaskFeatureExtractor
from hypergoal.optimization.hyperpriors.task_features.extractors.core import (
    CoreTaskFeatureExtractor,
)
from hypergoal.optimization.hyperpriors.task_features.types import (
    TaskFeatureInput,
    TaskFeatureMap,
    normalize_task_feature_value,
)


class TaskFeatureExtractionService:
    """Compose extractors in a deterministic order and merge their outputs."""

    def __init__(self, *, extractors: Sequence[TaskFeatureExtractor]) -> None:
        if len(extractors) == 0:
            raise ValueError("extractors must not be empty.")
        self._extractors = tuple(extractors)

    @classmethod
    def default(cls) -> "TaskFeatureExtractionService":
        return cls(extractors=(CoreTaskFeatureExtractor(),))

    def extract(self, *, input: TaskFeatureInput) -> TaskFeatureMap:
        merged: TaskFeatureMap = {}
        for extractor in self._extractors:
            extractor_name = extractor.name()
            try:
                supported = bool(extractor.supports(input=input))
            except Exception as exc:  # pragma: no cover - defensive guard
                raise HyperpriorsConfigError(
                    "Task feature extractor support check failed.",
                    details={"extractor": extractor_name},
                ) from exc
            if not supported:
                continue
            try:
                extracted = extractor.extract(input=input)
            except Exception as exc:
                raise HyperpriorsConfigError(
                    "Task feature extractor failed.",
                    details={"extractor": extractor_name},
                ) from exc
            normalized = _normalize_extracted_map(
                extracted=extracted,
                extractor_name=extractor_name,
            )
            for key, value in normalized.items():
                if key not in merged:
                    merged[key] = value
        return dict(sorted(merged.items()))


def _normalize_extracted_map(
    *, extracted: Mapping[str, str], extractor_name: str
) -> TaskFeatureMap:
    if not isinstance(extracted, Mapping):
        raise HyperpriorsConfigError(
            "Task feature extractor output must be a mapping.",
            details={"extractor": extractor_name},
        )
    normalized: TaskFeatureMap = {}
    for raw_key, raw_value in extracted.items():
        if not isinstance(raw_key, str):
            raise HyperpriorsConfigError(
                "Task feature extractor emitted non-string key.",
                details={"extractor": extractor_name},
            )
        key = raw_key.strip()
        if not key:
            raise HyperpriorsConfigError(
                "Task feature extractor emitted empty key.",
                details={"extractor": extractor_name},
            )
        normalized[key] = normalize_task_feature_value(raw_value)
    return normalized
