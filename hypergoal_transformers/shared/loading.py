"""Shared Hugging Face loading helpers for inference and fine-tuning."""

from __future__ import annotations

from hypergoal.runtime.execution_policy import resolve_execution_policy


def resolved_pipeline_device() -> int | str:
    """Return the pipeline device derived from HyperGOAL execution policy."""

    return resolve_execution_policy().resolved_pipeline_device


def resolved_model_device():
    """Return the torch device derived from HyperGOAL execution policy."""

    import torch

    return torch.device(resolve_execution_policy().resolved_torch_device)


def build_pipeline(*, task: str, model_name: str, **kwargs):
    """Create a Hugging Face pipeline using the resolved HyperGOAL device."""

    import transformers

    return transformers.pipeline(
        task=task,
        model=model_name,
        tokenizer=model_name,
        trust_remote_code=True,
        device=resolved_pipeline_device(),
        **kwargs,
    )
