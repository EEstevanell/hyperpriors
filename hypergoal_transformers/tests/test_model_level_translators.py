from __future__ import annotations

import pytest

from hypergoal_transformers.shared.runtime_tuning import (
    parameter_count_bucket,
    resolve_finetune_levels,
)


def test_parameter_count_bucket_orders_model_capacity_ranges() -> None:
    assert parameter_count_bucket(50_000_000) != parameter_count_bucket(8_000_000_000)


def test_resolve_finetune_levels_varies_by_family_and_capacity() -> None:
    encoder = resolve_finetune_levels(
        family="encoder-embedding",
        parameter_count=67_000_000,
        finetune_strategy="full",
        resource_mode="fp32",
        context_window=512,
        train_batch_size_level=8,
        input_length_level=256,
    )
    decoder = resolve_finetune_levels(
        family="decoder-generation",
        parameter_count=8_000_000_000,
        finetune_strategy="lora",
        resource_mode="int8",
        context_window=8192,
        train_batch_size_level=2,
        input_length_level=1024,
        output_length_level=256,
    )

    assert (
        encoder.train_microbatch_size != decoder.train_microbatch_size
        or encoder.input_max_length != decoder.input_max_length
    )
    assert decoder.generation_max_new_tokens is not None


def test_resolve_finetune_levels_maps_full_embedding_ratio_to_context_window() -> None:
    resolved = resolve_finetune_levels(
        family="encoder-embedding",
        parameter_count=50_000_000,
        finetune_strategy="full",
        resource_mode="fp32",
        context_window=64,
        train_batch_size_level=8,
        input_length_level=64,
    )

    assert resolved.train_microbatch_size == 8
    assert resolved.input_max_length == 64
    assert resolved.target_max_length is None
    assert resolved.generation_max_new_tokens is None


def test_resolve_finetune_levels_rejects_decoder_prompt_and_output_overflow() -> None:
    with pytest.raises(ValueError, match="exceeds context_window=64"):
        resolve_finetune_levels(
            family="decoder-generation",
            parameter_count=50_000_000,
            finetune_strategy="full",
            resource_mode="fp32",
            context_window=64,
            train_batch_size_level=8,
            input_length_level=64,
            output_length_level=16,
        )


def test_resolve_finetune_levels_rejects_non_integer_levels() -> None:
    with pytest.raises(ValueError, match="train_batch_size_level"):
        resolve_finetune_levels(
            family="encoder-embedding",
            parameter_count=50_000_000,
            finetune_strategy="full",
            resource_mode="fp32",
            context_window=64,
            train_batch_size_level="m",
            input_length_level=64,
        )


def test_resolve_finetune_levels_rejects_invalid_context_metadata() -> None:
    with pytest.raises(ValueError, match="context_window"):
        resolve_finetune_levels(
            family="encoder-embedding",
            parameter_count=50_000_000,
            finetune_strategy="full",
            resource_mode="fp32",
            context_window=None,
            train_batch_size_level=8,
            input_length_level=64,
        )
