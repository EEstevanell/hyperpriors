"""Training-data preparation helpers for transformers fine-tuning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from typing import Protocol, TypeVar

from hypergoal_transformers.finetune.config import BaseModelMetadata


@dataclass(frozen=True, slots=True)
class SequenceClassifierSample:
    """One pre-tokenized encoder-classification training example."""

    input_ids: list[int]
    attention_mask: list[int]
    label: int
    sequence_length: int


@dataclass(frozen=True, slots=True)
class CausalLMSample:
    """One pre-tokenized decoder-only training example."""

    input_ids: list[int]
    attention_mask: list[int]
    prompt_length: int
    sequence_length: int


@dataclass(frozen=True, slots=True)
class Seq2SeqSample:
    """One pre-tokenized encoder-decoder training example."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    sequence_length: int


@dataclass(frozen=True, slots=True)
class SequenceClassifierCollator:
    """Pickle-friendly classifier collator with dynamic padding."""

    tokenizer: object
    pad_to_multiple_of: int | None = None

    def __call__(self, samples: list[SequenceClassifierSample]) -> dict[str, object]:
        import torch

        padded = self.tokenizer.pad(
            [
                {
                    "input_ids": sample.input_ids,
                    "attention_mask": sample.attention_mask,
                }
                for sample in samples
            ],
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        padded["labels"] = torch.tensor(
            [sample.label for sample in samples],
            dtype=torch.long,
        )
        return padded


@dataclass(frozen=True, slots=True)
class CausalLMCollator:
    """Pickle-friendly causal-LM collator with prompt masking."""

    tokenizer: object
    pad_to_multiple_of: int | None = None

    def __call__(self, samples: list[CausalLMSample]) -> dict[str, object]:
        padded = self.tokenizer.pad(
            [
                {
                    "input_ids": sample.input_ids,
                    "attention_mask": sample.attention_mask,
                }
                for sample in samples
            ],
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        labels = padded["input_ids"].clone()
        attention_mask = padded.get("attention_mask")
        if attention_mask is not None:
            labels = labels.masked_fill(attention_mask == 0, -100)
        for row_index, sample in enumerate(samples):
            prompt_length = min(int(sample.prompt_length), int(labels.shape[1]))
            labels[row_index, :prompt_length] = -100
        padded["labels"] = labels.long()
        return padded


@dataclass(frozen=True, slots=True)
class Seq2SeqCollator:
    """Pickle-friendly seq2seq collator backed by HF dynamic padding."""

    base_collator: object

    def __call__(self, samples: list[Seq2SeqSample]) -> dict[str, object]:
        return self.base_collator(
            [
                {
                    "input_ids": sample.input_ids,
                    "attention_mask": sample.attention_mask,
                    "labels": sample.labels,
                }
                for sample in samples
            ]
        )


class PreparedSample(Protocol):
    """Sample protocol used by the length-aware epoch batch planner."""

    sequence_length: int


PreparedSampleT = TypeVar("PreparedSampleT", bound=PreparedSample)


def to_list_str(values: object) -> list[str]:
    """Normalize an arbitrary sequence-like input to `list[str]`."""

    if values is None:
        return []
    if isinstance(values, list):
        return [str(v) for v in values]
    try:
        return [str(v) for v in list(values)]  # type: ignore[arg-type]
    except Exception:
        return [str(values)]


def canonicalize_generation_targets(values: object) -> list[str]:
    """Normalize generative supervision to a canonical single-reference list."""

    if values is None:
        return []
    if isinstance(values, list):
        items = values
    else:
        try:
            items = list(values)  # type: ignore[arg-type]
        except Exception:
            return [str(values)]

    canonical: list[str] = []
    for item in items:
        if isinstance(item, str):
            canonical.append(item)
            continue
        if isinstance(item, (list, tuple)):
            if not item:
                raise ValueError(
                    "Generation targets must not contain an empty reference set."
                )
            canonical.append(str(item[0]))
            continue
        canonical.append(str(item))
    return canonical


def batch_indices(n: int, batch_size: int) -> list[tuple[int, int]]:
    """Return deterministic inclusive-exclusive batch index pairs."""

    out: list[tuple[int, int]] = []
    if n <= 0:
        return out
    step = max(1, int(batch_size))
    for start in range(0, n, step):
        out.append((start, min(n, start + step)))
    return out


def epoch_batch_indices(
    samples: Sequence[PreparedSampleT],
    *,
    batch_size: int,
    seed: int,
    epoch: int,
    pool_size: int | None = None,
) -> list[list[int]]:
    """Build deterministic, shuffled, length-aware batch index lists for one epoch."""

    sample_count = len(samples)
    if sample_count <= 0:
        return []

    resolved_batch_size = max(1, int(batch_size))
    resolved_pool_size = max(
        resolved_batch_size,
        int(pool_size) if pool_size is not None else resolved_batch_size * 8,
    )

    indices = list(range(sample_count))
    rng = Random(int(seed) + int(epoch))
    rng.shuffle(indices)

    batches: list[list[int]] = []
    for start in range(0, sample_count, resolved_pool_size):
        pool = indices[start : start + resolved_pool_size]
        pool.sort(
            key=lambda sample_index: int(samples[sample_index].sequence_length),
            reverse=True,
        )
        for pool_start in range(0, len(pool), resolved_batch_size):
            batches.append(pool[pool_start : pool_start + resolved_batch_size])

    rng.shuffle(batches)
    return batches


def optimizer_step_indices(
    batches: Sequence[Sequence[int]],
    *,
    accumulation_steps: int,
) -> list[list[int]]:
    """Merge each run of `accumulation_steps` consecutive batches into one step's indices.

    The last step of an epoch keeps the leftover batches, as before.
    """

    group = max(1, int(accumulation_steps))
    return [
        [index for batch in batches[start : start + group] for index in batch]
        for start in range(0, len(batches), group)
    ]


def pad_tokenize(
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    pad_to_multiple_of: int | None = None,
):
    """Tokenize with padding/truncation and PyTorch tensors."""

    kwargs: dict[str, object] = {
        "padding": True,
        "truncation": True,
        "max_length": max_length,
        "return_tensors": "pt",
    }
    if (
        pad_to_multiple_of is not None
        and int(max_length) >= int(pad_to_multiple_of)
        and int(max_length) % int(pad_to_multiple_of) == 0
    ):
        kwargs["pad_to_multiple_of"] = pad_to_multiple_of

    return tokenizer(
        texts,
        **kwargs,
    )


def validate_base_model_metadata(
    base_model: object,
    *,
    expected_family: str,
) -> BaseModelMetadata:
    """Validate the fine-tune/base-model boundary and return resolved metadata."""

    if getattr(base_model, "wrapper_origin", None) != "generated":
        raise TypeError(
            "Selected base_model must be a generated transformers wrapper exposing "
            "`wrapper_origin = 'generated'`."
        )
    model_name = getattr(base_model, "model_name", None)
    if not isinstance(model_name, str) or not model_name:
        raise TypeError(
            "Selected base_model must expose a non-empty string `model_name`."
        )
    family = getattr(base_model, "family", None)
    if family != expected_family:
        raise ValueError(
            f"Selected base_model {model_name!r} has family {family!r}; "
            f"expected family {expected_family!r}."
        )
    if not hasattr(base_model, "parameter_count"):
        raise TypeError("Selected base_model must expose `parameter_count` metadata.")
    parameter_count = getattr(base_model, "parameter_count")
    if type(parameter_count) is not int or parameter_count <= 0:
        raise TypeError(
            "Selected base_model must expose positive integer `parameter_count`."
        )
    if not hasattr(base_model, "context_window"):
        raise TypeError("Selected base_model must expose `context_window` metadata.")

    resource_modes_supported = getattr(base_model, "resource_modes_supported", None)
    if not isinstance(resource_modes_supported, (list, tuple)) or not (
        resource_modes_supported
        and all(isinstance(value, str) and value for value in resource_modes_supported)
    ):
        raise TypeError(
            "Selected base_model must expose `resource_modes_supported` as a non-empty string sequence."
        )

    train_batch_size_level = getattr(base_model, "train_batch_size_level", None)
    if type(train_batch_size_level) is not int or train_batch_size_level <= 0:
        raise TypeError(
            "Selected base_model must expose positive integer `train_batch_size_level`."
        )
    input_length_level = getattr(base_model, "input_length_level", None)
    if type(input_length_level) is not int or input_length_level <= 0:
        raise TypeError(
            "Selected base_model must expose positive integer `input_length_level`."
        )
    output_length_level = getattr(base_model, "output_length_level", None)
    if family in {"decoder-generation", "encoder-decoder-generation"}:
        if type(output_length_level) is not int or output_length_level <= 0:
            raise TypeError(
                "Selected generation-capable base_model must expose positive integer `output_length_level`."
            )
    elif output_length_level is not None and type(output_length_level) is not int:
        raise TypeError(
            "Selected base_model `output_length_level` must be a positive integer or None."
        )

    return BaseModelMetadata(
        model_name=model_name,
        family=family,
        parameter_count=int(parameter_count),
        context_window=getattr(base_model, "context_window"),
        resource_modes_supported=tuple(
            str(value) for value in resource_modes_supported
        ),
        train_batch_size_level=int(train_batch_size_level),
        input_length_level=int(input_length_level),
        output_length_level=(
            None if output_length_level is None else int(output_length_level)
        ),
    )


def _normalize_token_rows(value: object, *, field_name: str) -> list[list[int]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        raise TypeError(f"Tokenizer field {field_name!r} must be list-like.")
    if not value:
        return []
    first = value[0]
    if isinstance(first, list):
        return [[int(token) for token in row] for row in value]
    return [[int(token) for token in value]]


def _encode_texts(
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
) -> tuple[list[list[int]], list[list[int]]]:
    encoded = tokenizer(
        texts,
        padding=False,
        truncation=True,
        max_length=max_length,
    )
    input_rows = _normalize_token_rows(
        encoded.get("input_ids"),
        field_name="input_ids",
    )
    attention_value = encoded.get("attention_mask")
    if attention_value is None:
        attention_rows = [[1] * len(row) for row in input_rows]
    else:
        attention_rows = _normalize_token_rows(
            attention_value,
            field_name="attention_mask",
        )
    if len(input_rows) != len(attention_rows):
        raise ValueError(
            "Tokenizer returned mismatched input_ids and attention_mask rows."
        )
    return input_rows, attention_rows


def prepare_sequence_classifier_samples(
    tokenizer,
    texts: list[str],
    labels: list[str],
    *,
    max_length: int,
    label2id: dict[str, int],
) -> list[SequenceClassifierSample]:
    """Tokenize encoder-classification training rows once before epochs begin."""

    if len(texts) != len(labels):
        raise ValueError(
            "Classifier training inputs and labels must have equal length."
        )
    input_rows, attention_rows = _encode_texts(
        tokenizer,
        texts,
        max_length=max_length,
    )
    return [
        SequenceClassifierSample(
            input_ids=list(input_ids),
            attention_mask=list(attention_mask),
            label=int(label2id.get(label, 0)),
            sequence_length=len(input_ids),
        )
        for input_ids, attention_mask, label in zip(
            input_rows,
            attention_rows,
            labels,
            strict=True,
        )
    ]


def prepare_causal_lm_samples(
    tokenizer,
    prompts: list[str],
    targets: list[str],
    *,
    max_length: int,
) -> list[CausalLMSample]:
    """Tokenize prompt/target supervision once and store prompt lengths."""

    if len(prompts) != len(targets):
        raise ValueError("Causal LM prompts and targets must have equal length.")

    full_texts = [
        f"{prompt}{target}" for prompt, target in zip(prompts, targets, strict=True)
    ]
    full_input_rows, full_attention_rows = _encode_texts(
        tokenizer,
        full_texts,
        max_length=max_length,
    )
    prompt_input_rows, _prompt_attention_rows = _encode_texts(
        tokenizer,
        prompts,
        max_length=max_length,
    )

    samples: list[CausalLMSample] = []
    for input_ids, attention_mask, prompt_input_ids in zip(
        full_input_rows,
        full_attention_rows,
        prompt_input_rows,
        strict=True,
    ):
        prompt_length = min(len(prompt_input_ids), len(input_ids))
        samples.append(
            CausalLMSample(
                input_ids=list(input_ids),
                attention_mask=list(attention_mask),
                prompt_length=prompt_length,
                sequence_length=len(input_ids),
            )
        )
    return samples


def prepare_seq2seq_samples(
    tokenizer,
    texts: list[str],
    targets: list[str],
    *,
    input_max_length: int,
    target_max_length: int,
) -> list[Seq2SeqSample]:
    """Tokenize encoder-decoder source and target rows once before epochs begin."""

    if len(texts) != len(targets):
        raise ValueError("Seq2seq inputs and targets must have equal length.")
    input_rows, attention_rows = _encode_texts(
        tokenizer,
        texts,
        max_length=input_max_length,
    )
    label_rows, _label_attention_rows = _encode_texts(
        tokenizer,
        targets,
        max_length=target_max_length,
    )
    return [
        Seq2SeqSample(
            input_ids=list(input_ids),
            attention_mask=list(attention_mask),
            labels=list(labels),
            sequence_length=max(len(input_ids), len(labels)),
        )
        for input_ids, attention_mask, labels in zip(
            input_rows,
            attention_rows,
            label_rows,
            strict=True,
        )
    ]


def make_sequence_classifier_collator(
    tokenizer, *, pad_to_multiple_of: int | None = None
):
    """Return a collator that pads classifier rows dynamically per mini-batch."""

    return SequenceClassifierCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=pad_to_multiple_of,
    )


def make_causal_lm_collator(tokenizer, *, pad_to_multiple_of: int | None = None):
    """Return a collator that pads decoder rows and derives masked labels."""

    return CausalLMCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=pad_to_multiple_of,
    )


def make_seq2seq_collator(tokenizer, model, *, pad_to_multiple_of: int | None = None):
    """Return a seq2seq collator that pads inputs and labels dynamically."""

    from transformers import DataCollatorForSeq2Seq

    base_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=pad_to_multiple_of,
        return_tensors="pt",
    )

    return Seq2SeqCollator(base_collator=base_collator)
