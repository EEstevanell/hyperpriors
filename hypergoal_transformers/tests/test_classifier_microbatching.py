"""Encoder-classifier training splits each optimizer step into forward passes.

For a deterministic (dropout-free) model the split is an execution detail: whatever
pass size runs, and however many CUDA OOM fallbacks happen, the trained weights match
an unsplit run. With dropout the masks drawn depend on the split (same distribution).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypergoal_transformers.finetune import base as finetune_base  # noqa: E402
from hypergoal_transformers.finetune.config import TrainConfig  # noqa: E402
from hypergoal_transformers.finetune.training_data import (  # noqa: E402
    optimizer_step_indices,
)
from hypergoal_transformers.shared.runtime_tuning import (  # noqa: E402
    initial_train_microbatch_size,
)

_TEXTS = [
    " ".join(f"w{(row * 7 + col) % 11}" for col in range(1 + row % 6))
    for row in range(40)
]
_LABELS = ["pos" if row % 3 else "neg" for row in range(40)]


class _WordTokenizer:
    def __call__(self, texts, *, padding: bool, truncation: bool, max_length: int):
        _ = (padding, truncation)
        rows = [
            [1 + int(word[1:]) for word in text.split()][:max_length] for text in texts
        ]
        return {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}

    def pad(self, features, *, padding: bool, pad_to_multiple_of, return_tensors: str):
        _ = (padding, pad_to_multiple_of, return_tensors)
        width = max(len(item["input_ids"]) for item in features)
        return {
            key: torch.tensor(
                [item[key] + [0] * (width - len(item[key])) for item in features]
            )
            for key in ("input_ids", "attention_mask")
        }


class _MeanPoolClassifier(torch.nn.Module):
    """Padding-invariant classifier, so any split of a step gives the same gradient."""

    def __init__(self, *, oom_above: int | None = None, error: Exception | None = None):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(16, 4)
        self.head = torch.nn.Linear(4, 2)
        self.oom_above = oom_above
        self.error = error
        self.forward_sizes: list[int] = []

    def forward(self, *, input_ids, attention_mask, labels):
        size = int(input_ids.shape[0])
        self.forward_sizes.append(size)
        if self.error is not None:
            raise self.error
        if self.oom_above is not None and size > self.oom_above:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate")
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (self.embed(input_ids) * mask).sum(1) / mask.sum(1)
        loss = torch.nn.functional.cross_entropy(self.head(pooled), labels)
        return type("Output", (), {"loss": loss})()


def _cfg(*, batch_size: int = 4, accumulation: int = 4, epochs: int = 2) -> TrainConfig:
    return TrainConfig(
        train_batch_size=batch_size,
        input_max_length=64,
        target_max_length=None,
        learning_rate=0.05,
        epochs=epochs,
        weight_decay=0.0,
        warmup_ratio=0.0,
        gradient_accumulation_steps=accumulation,
        optimizer="adamw",
        lr_scheduler="linear",
    )


def _train(model: _MeanPoolClassifier, cfg: TrainConfig) -> dict[str, object]:
    import hypergoal_transformers
    from hypergoal_transformers.catalog.generated.embedding import BertBaseUncased
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    hypergoal_transformers.register_finetune_wrappers()
    algo = HFTextClassifierFineTuneFull(
        base_model=BertBaseUncased(train_batch_size_level=4, input_length_level=64),
        seed=0,
    )
    algo._tokenizer = _WordTokenizer()
    algo._model = model
    algo._device = torch.device("cpu")
    algo._ensure_model = lambda **_: None  # type: ignore[method-assign]
    algo._fit(_TEXTS, _LABELS, cfg)
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _assert_same_weights(left: dict[str, object], right: dict[str, object]) -> None:
    assert left.keys() == right.keys()
    for name in left:
        assert torch.allclose(left[name], right[name], atol=1e-5), name


def test_optimizer_step_indices_merges_consecutive_batches_and_keeps_leftovers() -> (
    None
):
    batches = [[0, 1], [2, 3], [4, 5], [6]]

    assert optimizer_step_indices(batches, accumulation_steps=2) == [
        [0, 1, 2, 3],
        [4, 5, 6],
    ]
    assert optimizer_step_indices(batches, accumulation_steps=1) == batches
    assert optimizer_step_indices([], accumulation_steps=4) == []


def test_initial_train_microbatch_size_caps_padded_tokens_per_pass() -> None:
    def size(effective: int, longest: int, min_rows: int = 1) -> int:
        return initial_train_microbatch_size(
            effective_batch_size=effective,
            longest_row_tokens=longest,
            min_rows=min_rows,
        )

    assert size(16, 64) == 16
    assert size(1024, 64) == 256
    assert size(1024, 512) == 32
    assert size(8, 10**6) == 1
    # Never below the sampled per-device batch, even for very long rows.
    assert size(64, 2048, min_rows=16) == 16


def test_forward_pass_size_does_not_change_trained_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _train(_MeanPoolClassifier(), _cfg())

    monkeypatch.setattr(finetune_base, "initial_train_microbatch_size", lambda **_: 1)
    one_row_model = _MeanPoolClassifier()
    one_row = _train(one_row_model, _cfg())

    assert set(one_row_model.forward_sizes) == {1}
    _assert_same_weights(reference, one_row)


def test_cuda_oom_halves_forward_pass_and_keeps_trained_weights() -> None:
    reference = _train(_MeanPoolClassifier(), _cfg())

    model = _MeanPoolClassifier(oom_above=2)
    recovered = _train(model, _cfg())

    # 16 -> 8 -> 4 fail once each on the first step; the size that fit then persists.
    assert model.forward_sizes[:4] == [16, 8, 4, 2]
    assert max(model.forward_sizes[4:]) == 2
    _assert_same_weights(reference, recovered)


def test_cuda_oom_at_one_row_and_other_errors_propagate() -> None:
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _train(_MeanPoolClassifier(oom_above=0), _cfg())

    model = _MeanPoolClassifier(error=ValueError("bad batch"))
    with pytest.raises(ValueError, match="bad batch"):
        _train(model, _cfg())
    assert model.forward_sizes == [16]


def test_scheduler_length_matches_optimizer_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, int] = {"total_steps": -1, "steps": 0}
    original_scheduler = finetune_base.training_scheduler
    original_step = finetune_base.optimizer_step

    def _scheduler(optimizer, cfg, *, total_steps):
        seen["total_steps"] = total_steps
        return original_scheduler(optimizer, cfg, total_steps=total_steps)

    def _step(**kwargs):
        seen["steps"] += 1
        original_step(**kwargs)

    monkeypatch.setattr(finetune_base, "training_scheduler", _scheduler)
    monkeypatch.setattr(finetune_base, "optimizer_step", _step)
    _train(_MeanPoolClassifier(), _cfg(batch_size=4, accumulation=4, epochs=3))

    # 40 rows -> 10 batches of 4 -> 3 steps per epoch (16 + 16 + 8 rows).
    assert seen["steps"] == seen["total_steps"] == 9
