"""Embedding inference wrappers for transformers contrib."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.types import MatrixContinuousDense, Seq, Sentence

from hypergoal_transformers.shared.loading import resolved_model_device

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np


@dataclass(frozen=True, slots=True)
class _EmbeddingRecipe:
    """Small per-model embedding recipe used by encoder wrappers."""

    pooling: str = "mean"
    normalize: bool = False
    input_prefix: str = ""


_EMBEDDING_RECIPES: dict[str, _EmbeddingRecipe] = {
    "sentence-transformers/all-MiniLM-L6-v2": _EmbeddingRecipe(normalize=True),
    "sentence-transformers/all-mpnet-base-v2": _EmbeddingRecipe(normalize=True),
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": _EmbeddingRecipe(
        normalize=True
    ),
    "intfloat/e5-base-v2": _EmbeddingRecipe(normalize=True, input_prefix="passage: "),
    "intfloat/multilingual-e5-base": _EmbeddingRecipe(
        normalize=True, input_prefix="passage: "
    ),
    "BAAI/bge-m3": _EmbeddingRecipe(normalize=True),
    "Alibaba-NLP/gte-modernbert-base": _EmbeddingRecipe(normalize=True),
}


def _embedding_recipe_for(model_name: str) -> _EmbeddingRecipe:
    return _EMBEDDING_RECIPES.get(model_name, _EmbeddingRecipe())


class TransformersSentenceEmbeddingBase(AlgorithmBase):
    """Base class for sentence-embedding wrappers."""

    model_name: str
    default_batch_size = 16
    default_max_length = 256

    def __init__(self) -> None:
        self._inference_batch_size = int(self.default_batch_size)
        self._inference_max_length = int(self.default_max_length)
        self._tokenizer = None
        self._model = None

    def _ensure_model(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return

        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            use_fast=True,
            trust_remote_code=True,
        )
        self._model = AutoModel.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self._model.eval()
        self._device = resolved_model_device()
        self._model.to(self._device)

    def run(self, X: Seq[Sentence]) -> MatrixContinuousDense:
        import numpy as np
        import torch

        if len(X) == 0:
            return np.empty((0, 0), dtype=np.float32)

        self._ensure_model()
        recipe = _embedding_recipe_for(self.model_name)

        rows: list[np.ndarray] = []
        for start in range(0, len(X), self._inference_batch_size):
            batch = []
            for value in X[start : start + self._inference_batch_size]:
                text = str(value)
                if recipe.input_prefix:
                    text = f"{recipe.input_prefix}{text}"
                batch.append(text)
            encoded = self._tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=self._inference_max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}

            with torch.inference_mode():
                hidden = self._model(**encoded).last_hidden_state
                attention_mask = encoded.get("attention_mask")
                if attention_mask is None:
                    pooled = hidden.mean(dim=1)
                else:
                    expanded_mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                    weighted_hidden = hidden * expanded_mask
                    summed = weighted_hidden.sum(dim=1)
                    counts = expanded_mask.sum(dim=1).clamp(min=1e-6)
                    pooled = summed / counts
                if recipe.pooling == "cls":
                    pooled = hidden[:, 0, :]
                elif recipe.pooling != "mean":
                    raise ValueError(
                        "Unsupported embedding pooling strategy "
                        f"{recipe.pooling!r} for model {self.model_name!r}."
                    )
                if recipe.normalize:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                pooled = pooled.detach().cpu().numpy()
            rows.extend(pooled)

        return np.vstack(rows)
