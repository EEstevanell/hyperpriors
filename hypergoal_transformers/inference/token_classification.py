"""Token-classification inference wrappers for transformers contrib."""

from __future__ import annotations

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.types import Seq, Sentence, VectorCategorical

from hypergoal_transformers.shared.loading import build_pipeline


class TransformersTokenClassifierBase(AlgorithmBase):
    """Base class for token-classification wrappers."""

    model_name: str
    default_batch_size = 8
    default_max_length = 256
    default_truncation = True
    default_aggregation_strategy = "simple"

    def __init__(self) -> None:
        self._inference_batch_size = int(self.default_batch_size)
        self._inference_max_length = int(self.default_max_length)
        self._inference_truncation = bool(self.default_truncation)
        self._inference_aggregation_strategy = str(self.default_aggregation_strategy)
        self._pipeline = None

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        strategy = self._inference_aggregation_strategy
        if strategy == "none":
            strategy = None

        kwargs = {
            "task": "token-classification",
            "model_name": self.model_name,
        }
        if strategy is not None:
            kwargs["aggregation_strategy"] = strategy

        self._pipeline = build_pipeline(**kwargs)

    def run(self, X: Seq[Sentence]) -> Seq[VectorCategorical]:
        import numpy as np

        if len(X) == 0:
            return []

        self._ensure_pipeline()

        vectors: list[np.ndarray] = []
        for start in range(0, len(X), self._inference_batch_size):
            batch = [
                str(value) for value in X[start : start + self._inference_batch_size]
            ]
            preds = self._pipeline(
                batch,
                truncation=self._inference_truncation,
                max_length=self._inference_max_length,
            )

            for pred in preds:
                if not isinstance(pred, list):
                    pred = [pred]

                labels: list[str] = []
                for item in pred:
                    if not isinstance(item, dict):
                        continue
                    label = item.get("entity_group") or item.get("entity") or "O"
                    labels.append(str(label))
                vectors.append(np.asarray(labels, dtype=object))

        return vectors
