from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip(
    "hypergoal_transformers",
    reason="hypergoal_transformers is an optional contrib requiring torch + transformers.",
    exc_type=ImportError,
)

from hypergoal_transformers.inference import (
    TransformersConditionalGenerationBase,
    TransformersSentenceEmbeddingBase,
    TransformersTextClassifierBase,
    TransformersTextGenerationBase,
    TransformersTokenClassifierBase,
)


class _NoPipelineTextClassifier(TransformersTextClassifierBase):
    model_name = "dummy"

    def _ensure_pipeline(self) -> None:
        raise AssertionError("pipeline should not be created for empty input")


class _NoPipelineTokenClassifier(TransformersTokenClassifierBase):
    model_name = "dummy"

    def _ensure_pipeline(self) -> None:
        raise AssertionError("pipeline should not be created for empty input")


class _NoPipelineGenerator(TransformersTextGenerationBase):
    model_name = "dummy"

    def _ensure_pipeline(self) -> None:
        raise AssertionError("pipeline should not be created for empty input")


def test_transformers_wrappers_handle_empty_inputs_without_loading_models() -> None:
    text_clf = _NoPipelineTextClassifier()
    token_clf = _NoPipelineTokenClassifier()
    generator = _NoPipelineGenerator()

    assert text_clf.run([]).shape == (0,)
    assert token_clf.run([]) == []
    assert generator.run([]) == []


class _CaptureGenerator(TransformersTextGenerationBase):
    model_name = "dummy"

    def __init__(self):
        super().__init__()
        self.last_kwargs: dict[str, object] = {}

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        def fake_pipeline(batch, **kwargs):
            self.last_kwargs = kwargs
            return [{"generated_text": f"generated:{item}"} for item in batch]

        self._pipeline = fake_pipeline


class _CaptureConditionalGenerator(TransformersConditionalGenerationBase):
    model_name = "dummy"

    def __init__(self):
        super().__init__()
        self.last_kwargs: dict[str, object] = {}

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        def fake_pipeline(batch, **kwargs):
            self.last_kwargs = kwargs
            return [{"summary_text": f"summary:{item}"} for item in batch]

        self._pipeline = fake_pipeline


def test_generation_wrappers_use_task_specific_kwargs_and_output_keys() -> None:
    decoder = _CaptureGenerator()
    seq2seq = _CaptureConditionalGenerator()

    assert decoder.run(["prompt"]) == ["generated:prompt"]
    assert decoder.last_kwargs.get("do_sample") is False
    assert "temperature" not in decoder.last_kwargs
    assert decoder.last_kwargs.get("return_full_text") is False

    assert seq2seq.run(["prompt"]) == ["summary:prompt"]
    assert seq2seq.last_kwargs.get("do_sample") is False
    assert "temperature" not in seq2seq.last_kwargs
    assert "return_full_text" not in seq2seq.last_kwargs


class _DummyTokenizer:
    def __call__(self, *_args, **_kwargs):
        import torch

        return {
            "input_ids": torch.tensor([[1, 2, 0], [3, 4, 5]]),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
        }


class _DummyModel:
    def eval(self) -> None:
        return None

    def to(self, _device) -> None:
        return None

    def __call__(self, **_kwargs):
        import torch

        hidden = torch.tensor(
            [
                [[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]],
                [[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]],
            ]
        )
        return SimpleNamespace(last_hidden_state=hidden)


class _DummyEmbedding(TransformersSentenceEmbeddingBase):
    model_name = "dummy"

    def _ensure_model(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return

        import torch

        self._tokenizer = _DummyTokenizer()
        self._model = _DummyModel()
        self._device = torch.device("cpu")


def test_embedding_wrapper_uses_attention_mask_for_mean_pooling() -> None:
    pytest.importorskip("torch")

    embedder = _DummyEmbedding()
    result = embedder.run(["a", "b"])
    expected = np.asarray([[2.0, 2.0], [4.0, 4.0]])

    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
