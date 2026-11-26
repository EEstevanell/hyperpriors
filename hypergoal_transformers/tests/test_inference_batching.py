from __future__ import annotations

from types import SimpleNamespace

import pytest


class _FakeTokenizer:
    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool,
        truncation: bool,
        max_length: int,
        return_tensors: str,
        pad_to_multiple_of: int | None = None,
    ) -> dict[str, object]:
        _ = (padding, truncation, max_length, return_tensors, pad_to_multiple_of)
        torch = pytest.importorskip("torch")
        batch = len(texts)
        return {
            "input_ids": torch.ones((batch, 3), dtype=torch.long),
            "attention_mask": torch.ones((batch, 3), dtype=torch.long),
        }


class _OOMThenLogitsModel:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def eval(self) -> None:
        return None

    def __call__(self, **enc: object) -> object:
        torch = pytest.importorskip("torch")
        batch_size = int(enc["input_ids"].shape[0])  # type: ignore[index, union-attr]
        self.batch_sizes.append(batch_size)
        if batch_size > 1:
            raise RuntimeError("CUDA out of memory")
        logits = torch.tensor([[1.0, 0.0]] * batch_size, dtype=torch.float32)
        return SimpleNamespace(logits=logits)


class _BrokenModel:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def eval(self) -> None:
        return None

    def __call__(self, **enc: object) -> object:
        batch_size = int(enc["input_ids"].shape[0])  # type: ignore[index, union-attr]
        self.batch_sizes.append(batch_size)
        raise RuntimeError("shape mismatch in projection head")


def test_classifier_predict_retries_with_smaller_batch_and_caches_success() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from hypergoal_transformers.catalog.generated.embedding import DistilBertBaseUncased
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    algo = HFTextClassifierFineTuneFull(base_model=DistilBertBaseUncased())
    model = _OOMThenLogitsModel()
    algo._tokenizer = _FakeTokenizer()
    algo._model = model
    algo._device = torch.device("cpu")
    algo._id2label = {0: "NEG", 1: "POS"}

    first = algo._predict(["alpha", "beta"], input_max_length=16)

    assert first == ["NEG", "NEG"]
    assert model.batch_sizes == [2, 1, 1]

    model.batch_sizes.clear()
    second = algo._predict(["gamma", "delta"], input_max_length=16)

    assert second == ["NEG", "NEG"]
    assert model.batch_sizes == [1, 1]


def test_classifier_predict_reraises_non_memory_errors_without_retry() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from hypergoal_transformers.catalog.generated.embedding import DistilBertBaseUncased
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    algo = HFTextClassifierFineTuneFull(base_model=DistilBertBaseUncased())
    model = _BrokenModel()
    algo._tokenizer = _FakeTokenizer()
    algo._model = model
    algo._device = torch.device("cpu")

    with pytest.raises(RuntimeError, match="shape mismatch in projection head"):
        algo._predict(["alpha", "beta"], input_max_length=16)

    assert model.batch_sizes == [2]
