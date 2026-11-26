from __future__ import annotations

import multiprocessing
import pickle
from types import SimpleNamespace

import pytest


class _PadTrackingTokenizer:
    def __init__(self) -> None:
        self.seen_pad_to_multiple_of: int | None = None
        self.pad_token_id = 0

    def pad(
        self,
        features: list[dict[str, object]],
        *,
        padding: bool = True,
        pad_to_multiple_of: int | None = None,
        return_tensors: str | None = "pt",
        **_: object,
    ) -> dict[str, object]:
        import torch

        _ = (padding, return_tensors)
        self.seen_pad_to_multiple_of = pad_to_multiple_of
        max_len = max(len(feature["input_ids"]) for feature in features)
        input_rows: list[list[int]] = []
        attention_rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        have_labels = "labels" in features[0]
        for feature in features:
            input_ids = list(feature["input_ids"])
            attention_mask = list(feature.get("attention_mask", [1] * len(input_ids)))
            pad_width = max_len - len(input_ids)
            input_rows.append(input_ids + [self.pad_token_id] * pad_width)
            attention_rows.append(attention_mask + [0] * pad_width)
            if have_labels:
                labels = list(feature["labels"])
                label_rows.append(labels + [-100] * (max_len - len(labels)))

        batch: dict[str, object] = {
            "input_ids": torch.tensor(input_rows, dtype=torch.long),
            "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        }
        if have_labels:
            batch["labels"] = torch.tensor(label_rows, dtype=torch.long)
        return batch


class _FakeSeq2SeqHFBaseCollator:
    seen_pad_to_multiple_of: int | None = None

    def __init__(
        self,
        *,
        tokenizer,
        model,
        padding: bool,
        pad_to_multiple_of: int | None,
        return_tensors: str,
    ) -> None:
        _ = (tokenizer, model, padding, return_tensors)
        self.__class__.seen_pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, object]]) -> dict[str, object]:
        return {"features": features}


class _FakeSeq2SeqModel:
    pass


class _PadTokenizeTrackingTokenizer:
    def __init__(self) -> None:
        self.last_kwargs: dict[str, object] | None = None

    def __call__(self, texts: list[str], **kwargs: object) -> dict[str, object]:
        _ = texts
        self.last_kwargs = dict(kwargs)
        return {
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]],
        }


def _run_sequence_classifier_collator_in_spawned_worker(
    queue: multiprocessing.queues.Queue,
    collator,
    samples,
) -> None:
    batch = collator(samples)
    queue.put(
        {
            "input_shape": tuple(int(value) for value in batch["input_ids"].shape),
            "labels": batch["labels"].tolist(),
        }
    )


def test_sequence_classifier_collator_passes_pad_to_multiple_of() -> None:
    pytest.importorskip("torch")

    from hypergoal_transformers.finetune.training_data import (
        SequenceClassifierSample,
        make_sequence_classifier_collator,
    )

    tokenizer = _PadTrackingTokenizer()
    collate = make_sequence_classifier_collator(
        tokenizer,
        pad_to_multiple_of=8,
    )
    _ = collate(
        [
            SequenceClassifierSample(
                input_ids=[1, 2],
                attention_mask=[1, 1],
                label=1,
                sequence_length=2,
            )
        ]
    )

    assert tokenizer.seen_pad_to_multiple_of == 8


def test_causal_lm_collator_passes_pad_to_multiple_of() -> None:
    pytest.importorskip("torch")

    from hypergoal_transformers.finetune.training_data import (
        CausalLMSample,
        make_causal_lm_collator,
    )

    tokenizer = _PadTrackingTokenizer()
    collate = make_causal_lm_collator(
        tokenizer,
        pad_to_multiple_of=8,
    )
    batch = collate(
        [
            CausalLMSample(
                input_ids=[1, 2],
                attention_mask=[1, 1],
                prompt_length=1,
                sequence_length=2,
            )
        ]
    )

    assert tokenizer.seen_pad_to_multiple_of == 8
    assert batch["labels"][0, 0].item() == -100


def test_seq2seq_collator_passes_pad_to_multiple_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers")

    from hypergoal_transformers.finetune.training_data import (
        Seq2SeqSample,
        make_seq2seq_collator,
    )

    import transformers

    monkeypatch.setattr(
        transformers,
        "DataCollatorForSeq2Seq",
        _FakeSeq2SeqHFBaseCollator,
    )
    collate = make_seq2seq_collator(
        _PadTrackingTokenizer(),
        _FakeSeq2SeqModel(),
        pad_to_multiple_of=8,
    )
    batch = collate(
        [
            Seq2SeqSample(
                input_ids=[1, 2],
                attention_mask=[1, 1],
                labels=[3, 4],
                sequence_length=2,
            )
        ]
    )

    assert _FakeSeq2SeqHFBaseCollator.seen_pad_to_multiple_of == 8
    assert len(batch["features"]) == 1


def test_sequence_classifier_collator_roundtrips_through_pickle() -> None:
    from hypergoal_transformers.finetune.training_data import (
        SequenceClassifierSample,
        make_sequence_classifier_collator,
    )

    collate = make_sequence_classifier_collator(
        _PadTrackingTokenizer(),
        pad_to_multiple_of=8,
    )
    restored = pickle.loads(pickle.dumps(collate))
    batch = restored(
        [
            SequenceClassifierSample(
                input_ids=[1, 2],
                attention_mask=[1, 1],
                label=1,
                sequence_length=2,
            )
        ]
    )

    assert batch["labels"].shape[0] == 1


def test_causal_lm_collator_roundtrips_through_pickle() -> None:
    from hypergoal_transformers.finetune.training_data import (
        CausalLMSample,
        make_causal_lm_collator,
    )

    collate = make_causal_lm_collator(
        _PadTrackingTokenizer(),
        pad_to_multiple_of=8,
    )
    restored = pickle.loads(pickle.dumps(collate))
    batch = restored(
        [
            CausalLMSample(
                input_ids=[1, 2],
                attention_mask=[1, 1],
                prompt_length=1,
                sequence_length=2,
            )
        ]
    )

    assert batch["labels"][0, 0].item() == -100


def test_seq2seq_collator_roundtrips_through_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers")

    from hypergoal_transformers.finetune.training_data import (
        Seq2SeqSample,
        make_seq2seq_collator,
    )

    import transformers

    monkeypatch.setattr(
        transformers,
        "DataCollatorForSeq2Seq",
        _FakeSeq2SeqHFBaseCollator,
    )
    collate = make_seq2seq_collator(
        _PadTrackingTokenizer(),
        _FakeSeq2SeqModel(),
        pad_to_multiple_of=8,
    )
    restored = pickle.loads(pickle.dumps(collate))
    batch = restored(
        [
            Seq2SeqSample(
                input_ids=[1, 2],
                attention_mask=[1, 1],
                labels=[3, 4],
                sequence_length=2,
            )
        ]
    )

    assert len(batch["features"]) == 1


def test_pad_tokenize_omits_padding_multiple_for_incompatible_max_length() -> None:
    from hypergoal_transformers.finetune.training_data import pad_tokenize

    tokenizer = _PadTokenizeTrackingTokenizer()
    _ = pad_tokenize(
        tokenizer,
        ["hello world"],
        max_length=257,
        pad_to_multiple_of=8,
    )

    assert tokenizer.last_kwargs is not None
    assert tokenizer.last_kwargs["max_length"] == 257
    assert "pad_to_multiple_of" not in tokenizer.last_kwargs


def test_pad_tokenize_keeps_padding_multiple_when_max_length_is_compatible() -> None:
    from hypergoal_transformers.finetune.training_data import pad_tokenize

    tokenizer = _PadTokenizeTrackingTokenizer()
    _ = pad_tokenize(
        tokenizer,
        ["hello world"],
        max_length=256,
        pad_to_multiple_of=8,
    )

    assert tokenizer.last_kwargs is not None
    assert tokenizer.last_kwargs["max_length"] == 256
    assert tokenizer.last_kwargs["pad_to_multiple_of"] == 8


def test_sequence_classifier_collator_works_in_spawned_worker_process() -> None:
    pytest.importorskip("torch")

    from hypergoal_transformers.finetune.training_data import (
        SequenceClassifierSample,
        make_sequence_classifier_collator,
    )

    samples = [
        SequenceClassifierSample(
            input_ids=[1, 2, 3],
            attention_mask=[1, 1, 1],
            label=1,
            sequence_length=3,
        ),
        SequenceClassifierSample(
            input_ids=[4, 5],
            attention_mask=[1, 1],
            label=0,
            sequence_length=2,
        ),
    ]
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(
        target=_run_sequence_classifier_collator_in_spawned_worker,
        args=(
            queue,
            make_sequence_classifier_collator(_PadTrackingTokenizer()),
            samples,
        ),
    )
    process.start()
    result = queue.get(timeout=15)
    process.join(timeout=15)

    assert process.exitcode == 0
    assert result["input_shape"][0] == 2
    assert result["labels"] == [1, 0]


def test_sequence_classifier_fit_tokenizes_once_per_train_call() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull
    from hypergoal_transformers.finetune.config import TrainConfig

    class _CountingTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token_id = 99

        def __init__(self) -> None:
            self.call_count = 0

        def _encode(self, text: str, max_length: int) -> dict[str, list[int]]:
            token_count = max(1, min(max_length, len(text.split())))
            input_ids = list(range(1, token_count + 1))
            return {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
            }

        def __call__(
            self,
            texts: list[str],
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int,
            return_tensors: str | None = None,
            **_: object,
        ) -> dict[str, object]:
            _ = truncation
            self.call_count += 1
            features = [self._encode(text, max_length) for text in texts]
            if padding or return_tensors == "pt":
                return self.pad(features, return_tensors=return_tensors)
            return {
                "input_ids": [feature["input_ids"] for feature in features],
                "attention_mask": [feature["attention_mask"] for feature in features],
            }

        def pad(
            self,
            features: list[dict[str, object]],
            *,
            return_tensors: str | None = "pt",
            **_: object,
        ) -> dict[str, object]:
            max_len = max(len(feature["input_ids"]) for feature in features)
            input_rows: list[list[int]] = []
            attention_rows: list[list[int]] = []
            for feature in features:
                input_ids = list(feature["input_ids"])
                attention_mask = list(
                    feature.get("attention_mask", [1] * len(input_ids))
                )
                pad_width = max_len - len(input_ids)
                input_rows.append(input_ids + [self.pad_token_id] * pad_width)
                attention_rows.append(attention_mask + [0] * pad_width)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(input_rows, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
                }
            return {
                "input_ids": input_rows,
                "attention_mask": attention_rows,
            }

    class _ClassifierModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, *, input_ids, attention_mask, labels):
            _ = attention_mask
            loss = (
                (input_ids.float().sum() * 0)
                + (labels.float().sum() * 0)
                + (self.weight * 0)
            )
            return SimpleNamespace(loss=loss)

    algo = HFTextClassifierFineTuneFull(
        base_model=DistilBertBaseUncased(
            train_batch_size_level=4,
            input_length_level=64,
        ),
        epochs=3,
        learning_rate=5e-5,
        seed=0,
    )
    tokenizer = _CountingTokenizer()
    algo._tokenizer = tokenizer
    algo._model = _ClassifierModel()
    algo._device = torch.device("cpu")
    algo._label2id = {"NEG": 0, "POS": 1}
    algo._id2label = {0: "NEG", 1: "POS"}

    cfg = TrainConfig(
        train_batch_size=2,
        input_max_length=16,
        target_max_length=None,
        learning_rate=5e-5,
        epochs=3,
        weight_decay=0.0,
        warmup_ratio=0.0,
        gradient_accumulation_steps=1,
        optimizer="adamw",
        lr_scheduler="linear",
    )

    algo._fit(["short text", "some much longer text"], ["POS", "NEG"], cfg)

    assert tokenizer.call_count == 1


def test_causal_lm_fit_handles_mixed_length_batches_without_tensor_stack_errors() -> (
    None
):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull
    from hypergoal_transformers.finetune.config import TrainConfig

    class _Tokenizer:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token_id = 99

        def _encode(self, text: str, max_length: int) -> dict[str, list[int]]:
            token_count = max(1, min(max_length, len(text.split())))
            input_ids = list(range(1, token_count + 1))
            return {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
            }

        def __call__(
            self,
            texts: list[str],
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int,
            return_tensors: str | None = None,
            **_: object,
        ) -> dict[str, object]:
            _ = truncation
            features = [self._encode(text, max_length) for text in texts]
            if padding or return_tensors == "pt":
                return self.pad(features, return_tensors=return_tensors)
            return {
                "input_ids": [feature["input_ids"] for feature in features],
                "attention_mask": [feature["attention_mask"] for feature in features],
            }

        def pad(
            self,
            features: list[dict[str, object]],
            *,
            return_tensors: str | None = "pt",
            **_: object,
        ) -> dict[str, object]:
            max_len = max(len(feature["input_ids"]) for feature in features)
            input_rows: list[list[int]] = []
            attention_rows: list[list[int]] = []
            for feature in features:
                input_ids = list(feature["input_ids"])
                attention_mask = list(
                    feature.get("attention_mask", [1] * len(input_ids))
                )
                pad_width = max_len - len(input_ids)
                input_rows.append(input_ids + [self.pad_token_id] * pad_width)
                attention_rows.append(attention_mask + [0] * pad_width)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(input_rows, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
                }
            return {
                "input_ids": input_rows,
                "attention_mask": attention_rows,
            }

    class _CausalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.seen_labels = None

        def forward(self, *, input_ids, attention_mask, labels):
            _ = attention_mask
            self.seen_labels = labels.detach().cpu()
            loss = (
                (input_ids.float().sum() * 0)
                + (labels.float().sum() * 0)
                + (self.weight * 0)
            )
            return SimpleNamespace(loss=loss)

    algo = HFTextGeneratorFineTuneFull(
        base_model=SshleiferTinyGpt2(
            train_batch_size_level=4,
            input_length_level=128,
            output_length_level=16,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    algo._tokenizer = _Tokenizer()
    algo._model = _CausalModel()
    algo._device = torch.device("cpu")

    cfg = TrainConfig(
        train_batch_size=2,
        input_max_length=16,
        target_max_length=None,
        learning_rate=5e-5,
        epochs=1,
        weight_decay=0.0,
        warmup_ratio=0.0,
        gradient_accumulation_steps=1,
        optimizer="adamw",
        lr_scheduler="linear",
    )

    algo._fit(
        ["short prompt", "prompt with many extra tokens"],
        [" yes", " no"],
        cfg,
    )

    assert algo._model.seen_labels is not None
    labels = algo._model.seen_labels
    assert labels.shape[0] == 2
    assert labels[0, 0].item() == -100
    assert labels[1, 0].item() == -100
    assert torch.any(labels[0] != -100)
    assert torch.any(labels[1] != -100)


def test_causal_lm_collator_masks_prompt_tokens_and_padding_from_prompt_length() -> (
    None
):
    torch = pytest.importorskip("torch")

    from hypergoal_transformers.finetune.training_data import (
        CausalLMSample,
        make_causal_lm_collator,
    )

    class _Tokenizer:
        pad_token_id = 0

        def pad(
            self,
            features: list[dict[str, object]],
            *,
            padding: bool = True,
            return_tensors: str = "pt",
            **_: object,
        ) -> dict[str, object]:
            _ = (padding, return_tensors)
            max_len = max(len(feature["input_ids"]) for feature in features)
            input_rows: list[list[int]] = []
            attention_rows: list[list[int]] = []
            for feature in features:
                input_ids = list(feature["input_ids"])
                attention_mask = list(feature["attention_mask"])
                pad_width = max_len - len(input_ids)
                input_rows.append(input_ids + [self.pad_token_id] * pad_width)
                attention_rows.append(attention_mask + [0] * pad_width)
            return {
                "input_ids": torch.tensor(input_rows, dtype=torch.long),
                "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
            }

    collate = make_causal_lm_collator(_Tokenizer())
    batch = collate(
        [
            CausalLMSample(
                input_ids=[10, 11, 12],
                attention_mask=[1, 1, 1],
                prompt_length=2,
                sequence_length=3,
            ),
            CausalLMSample(
                input_ids=[20, 21],
                attention_mask=[1, 1],
                prompt_length=1,
                sequence_length=2,
            ),
        ]
    )

    assert batch["labels"].tolist() == [[-100, -100, 12], [-100, 21, -100]]


def test_epoch_batch_indices_are_deterministic_and_length_aware() -> None:
    from hypergoal_transformers.finetune.training_data import epoch_batch_indices

    samples = [
        SimpleNamespace(sequence_length=length) for length in [1, 2, 3, 4, 5, 6, 7, 8]
    ]

    epoch_zero = epoch_batch_indices(
        samples,
        batch_size=2,
        seed=17,
        epoch=0,
        pool_size=len(samples),
    )
    epoch_zero_again = epoch_batch_indices(
        samples,
        batch_size=2,
        seed=17,
        epoch=0,
        pool_size=len(samples),
    )
    epoch_one = epoch_batch_indices(
        samples,
        batch_size=2,
        seed=17,
        epoch=1,
        pool_size=len(samples),
    )

    assert epoch_zero == epoch_zero_again
    assert epoch_zero != epoch_one

    for batch in epoch_zero:
        lengths = [samples[index].sequence_length for index in batch]
        assert lengths == sorted(lengths, reverse=True)
        assert max(lengths) - min(lengths) <= 1


def test_train_run_still_returns_outputs_for_all_finetune_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.catalog.generated.text_generation_conditional import (
        HfInternalTestingTinyRandomT5ForConditionalGeneration,
    )
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull
    from hypergoal_transformers.finetune.seq2seq import (
        HFTextGeneratorConditionalFineTuneFull,
    )

    call_order: list[str] = []

    classifier = HFTextClassifierFineTuneFull(
        base_model=DistilBertBaseUncased(),
        epochs=1,
        seed=0,
    )
    monkeypatch.setattr(
        classifier,
        "_fit",
        lambda xs, ys, cfg: call_order.append(f"classifier-fit:{len(xs)}:{len(ys)}"),
    )
    monkeypatch.setattr(
        classifier,
        "_predict",
        lambda xs, **kwargs: ["NEG" for _ in xs],
    )
    classifier.train()
    classifier_out = classifier.run(["alpha", "beta"], ["POS", "NEG"]).tolist()

    causal = HFTextGeneratorFineTuneFull(
        base_model=SshleiferTinyGpt2(),
        epochs=1,
        seed=0,
    )
    monkeypatch.setattr(
        causal,
        "_fit",
        lambda xs, ys, cfg: call_order.append(f"causal-fit:{len(xs)}:{len(ys)}"),
    )
    monkeypatch.setattr(
        causal,
        "_generate",
        lambda xs, **kwargs: [f"gen:{value}" for value in xs],
    )
    causal.train()
    causal_out = causal.run(["prompt one", "prompt two"], [" a", " b"])

    seq2seq = HFTextGeneratorConditionalFineTuneFull(
        base_model=HfInternalTestingTinyRandomT5ForConditionalGeneration(),
        epochs=1,
        seed=0,
    )
    monkeypatch.setattr(
        seq2seq,
        "_fit",
        lambda xs, ys, cfg: call_order.append(f"seq2seq-fit:{len(xs)}:{len(ys)}"),
    )
    monkeypatch.setattr(
        seq2seq,
        "_generate",
        lambda xs, **kwargs: [f"decoded:{value}" for value in xs],
    )
    seq2seq.train()
    seq2seq_out = seq2seq.run(
        ["translate: hello", "translate: world"],
        ["bonjour", "monde"],
    )

    assert classifier_out == ["NEG", "NEG"]
    assert causal_out == ["gen:prompt one", "gen:prompt two"]
    assert seq2seq_out == [
        "decoded:translate: hello",
        "decoded:translate: world",
    ]
    assert call_order == [
        "classifier-fit:2:2",
        "causal-fit:2:2",
        "seq2seq-fit:2:2",
    ]


def test_training_pair_sampling_divisor_one_keeps_all_pairs() -> None:
    from hypergoal_transformers.finetune.base import sample_training_pairs_by_divisor

    X = ["prompt 0", "prompt 1", "prompt 2"]
    y = ["target 0", "target 1", "target 2"]

    sampled_X, sampled_y = sample_training_pairs_by_divisor(
        X,
        y,
        train_dataset_size_divisor=1,
        seed=123,
    )

    assert sampled_X == X
    assert sampled_y == y
    assert sampled_X is not X
    assert sampled_y is not y


def test_training_pair_sampling_downsamples_deterministically() -> None:
    from hypergoal_transformers.finetune.base import sample_training_pairs_by_divisor

    X = [f"prompt {index}" for index in range(8)]
    y = [f"target {index}" for index in range(8)]

    sampled_once = sample_training_pairs_by_divisor(
        X,
        y,
        train_dataset_size_divisor=4,
        seed=17,
    )
    sampled_twice = sample_training_pairs_by_divisor(
        X,
        y,
        train_dataset_size_divisor=4,
        seed=17,
    )

    assert sampled_once == sampled_twice
    assert len(sampled_once[0]) == 2
    assert len(sampled_once[1]) == 2
    assert all(
        target == f"target {prompt.removeprefix('prompt ')}"
        for prompt, target in zip(*sampled_once)
    )


def test_training_pair_sampling_keeps_one_example_for_large_divisor() -> None:
    from hypergoal_transformers.finetune.base import sample_training_pairs_by_divisor

    sampled_X, sampled_y = sample_training_pairs_by_divisor(
        ["prompt 0", "prompt 1"],
        ["target 0", "target 1"],
        train_dataset_size_divisor=128,
        seed=1,
    )

    assert len(sampled_X) == 1
    assert len(sampled_y) == 1
    assert sampled_y[0] == f"target {sampled_X[0].removeprefix('prompt ')}"


def test_training_pair_sampling_rejects_invalid_divisor() -> None:
    from hypergoal_transformers.finetune.base import sample_training_pairs_by_divisor

    with pytest.raises(ValueError, match="train_dataset_size_divisor"):
        sample_training_pairs_by_divisor(
            ["prompt"],
            ["target"],
            train_dataset_size_divisor=0,
            seed=1,
        )


def test_training_pair_sampling_rejects_mismatched_pair_lengths() -> None:
    from hypergoal_transformers.finetune.base import sample_training_pairs_by_divisor

    with pytest.raises(ValueError, match="equal length"):
        sample_training_pairs_by_divisor(
            ["prompt 0", "prompt 1"],
            ["target 0"],
            train_dataset_size_divisor=2,
            seed=1,
        )
