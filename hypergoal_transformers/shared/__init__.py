"""Shared helpers for transformers contrib internals."""

from __future__ import annotations

from hypergoal_transformers.shared.cache import (
    cache_dir,
    cache_env,
    call_with_cache_controls,
    from_pretrained_with_cache_fallback,
    is_recoverable_hf_load_error,
)
from hypergoal_transformers.shared.loading import (
    build_pipeline,
    resolved_model_device,
    resolved_pipeline_device,
)
from hypergoal_transformers.shared.runtime_tuning import (
    LoaderRuntimePolicy,
    resolved_allocated_cpu_count,
    resolved_loader_num_workers,
    resolved_loader_runtime_policy,
    resolved_pad_to_multiple_of,
)

__all__ = [
    "build_pipeline",
    "cache_dir",
    "cache_env",
    "call_with_cache_controls",
    "from_pretrained_with_cache_fallback",
    "is_recoverable_hf_load_error",
    "LoaderRuntimePolicy",
    "resolved_allocated_cpu_count",
    "resolved_loader_num_workers",
    "resolved_loader_runtime_policy",
    "resolved_model_device",
    "resolved_pad_to_multiple_of",
    "resolved_pipeline_device",
]
