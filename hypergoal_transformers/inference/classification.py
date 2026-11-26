"""Classification inference wrappers for transformers contrib."""

from __future__ import annotations

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.types import Seq, Sentence, VectorCategorical

from hypergoal_transformers.shared.loading import build_pipeline


class TransformersTextClassifierBase(AlgorithmBase):
    """Base class for text-classification wrappers."""

    model_name: str
    default_batch_size = 8
    default_max_length = 256
    default_truncation = True

    def __init__(self) -> None:
        self._inference_batch_size = int(self.default_batch_size)
        self._inference_max_length = int(self.default_max_length)
        self._inference_truncation = bool(self.default_truncation)
        self._pipeline = None

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        self._pipeline = build_pipeline(
            task="text-classification",
            model_name=self.model_name,
        )

    def run(self, X: Seq[Sentence]) -> VectorCategorical:
        import numpy as np

        if len(X) == 0:
            return np.asarray([], dtype=object)

        self._ensure_pipeline()
        preds = self._pipeline(
            [str(value) for value in X],
            truncation=self._inference_truncation,
            max_length=self._inference_max_length,
            batch_size=self._inference_batch_size,
            top_k=1,
        )

        labels: list[str] = []
        for pred in preds:
            if isinstance(pred, list):
                labels.append(str(pred[0]["label"]))
            else:
                labels.append(str(pred["label"]))

        return np.asarray(labels)
