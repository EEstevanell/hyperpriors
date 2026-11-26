"""Runtime tuning helpers for transformers training and inference."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import os

_ENV_SLURM_CPUS_PER_TASK = "SLURM_CPUS_PER_TASK"
_MAX_LOADER_WORKERS = 4
_DEFAULT_CPU_COUNT = 1
_DEFAULT_PREFETCH_FACTOR = 2

_SUPPORTED_FAMILIES = {
    "encoder-embedding",
    "decoder-generation",
    "encoder-decoder-generation",
}
_SUPPORTED_FINETUNE_STRATEGIES = {"full", "partial", "lora"}
_SUPPORTED_RESOURCE_MODES = {
    "fp32",
    "bf16",
    "fp16",
    "int8",
    "int4",
}
_INFERENCE_BATCH_LADDERS: dict[str, tuple[int, ...]] = {
    "encoder-embedding": (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1),
    "decoder-generation": (128, 64, 32, 16, 8, 4, 2, 1),
    "encoder-decoder-generation": (64, 32, 16, 8, 4, 2, 1),
}
# Upper bound on padded tokens in one encoder-classifier training forward pass. It
# only decides how an optimizer step's samples are split into forward passes; the
# step itself always covers the sampled batch size times the accumulation steps.
_TRAIN_MICROBATCH_TOKEN_BUDGET = 16_384
_INFERENCE_RESOURCE_BONUS = {
    "fp32": 0,
    "bf16": 1,
    "fp16": 1,
    "int8": 2,
    "int4": 3,
}


@dataclass(frozen=True, slots=True)
class LoaderRuntimePolicy:
    """Resolved DataLoader settings for the current runtime."""

    pin_memory: bool
    num_workers: int
    persistent_workers: bool
    prefetch_factor: int | None


@dataclass(frozen=True, slots=True)
class FinetuneLevelResolution:
    """Resolved absolute runtime values derived from model-owned search levels."""

    train_microbatch_size: int
    input_max_length: int
    target_max_length: int | None
    generation_max_new_tokens: int | None


@dataclass(frozen=True, slots=True)
class InferenceBatchCacheKey:
    """Key for caching a successful inference batch size on one wrapper instance."""

    family: str
    device_type: str
    device_index: int | None
    resource_mode: str
    input_max_length: int
    generation_max_new_tokens: int | None


def _normalized_family(family: str) -> str:
    value = str(family)
    if value not in _SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported transformers family: {family!r}")
    return value


def _normalized_strategy(strategy: str) -> str:
    value = str(strategy).lower()
    if value not in _SUPPORTED_FINETUNE_STRATEGIES:
        raise ValueError(
            f"Unsupported finetune strategy {strategy!r}. Expected one of full, partial, lora."
        )
    return value


def _normalized_resource_mode(resource_mode: str) -> str:
    value = str(resource_mode).lower()
    if value not in _SUPPORTED_RESOURCE_MODES:
        raise ValueError(f"Unsupported resource_mode: {resource_mode!r}")
    return value


def _validated_context_window(context_window: object) -> int:
    if type(context_window) is not int:
        raise ValueError(
            f"Invalid context_window={context_window!r}. Expected a positive integer."
        )
    if context_window <= 0:
        raise ValueError(
            f"Invalid context_window={context_window!r}. Expected a positive integer."
        )
    return int(context_window)


def _validated_positive_int(value: object, *, field_name: str) -> int:
    if type(value) is not int:
        raise ValueError(
            f"Invalid {field_name}={value!r}. Expected a positive integer."
        )
    if value <= 0:
        raise ValueError(
            f"Invalid {field_name}={value!r}. Expected a positive integer."
        )
    return int(value)


def parameter_count_bucket(parameter_count: object) -> str:
    """Bucket parameter counts for deterministic runtime policy lookup."""

    if type(parameter_count) is not int or parameter_count <= 0:
        raise ValueError(
            f"Invalid parameter_count={parameter_count!r}. Expected a positive integer."
        )
    count = int(parameter_count)

    if count <= 250_000_000:
        return "small"
    if count <= 1_500_000_000:
        return "medium"
    if count <= 8_000_000_000:
        return "large"
    return "xlarge"


def resolve_finetune_levels(
    *,
    family: str,
    parameter_count: object,
    finetune_strategy: str,
    resource_mode: str,
    context_window: object,
    train_batch_size_level: object,
    input_length_level: object,
    output_length_level: object | None = None,
) -> FinetuneLevelResolution:
    """Validate concrete model-owned finetune values for runtime use."""

    resolved_family = _normalized_family(family)
    _normalized_strategy(finetune_strategy)
    _normalized_resource_mode(resource_mode)
    train_microbatch_size = _validated_positive_int(
        train_batch_size_level,
        field_name="train_batch_size_level",
    )
    resolved_context_window = _validated_context_window(context_window)
    input_max_length = _validated_positive_int(
        input_length_level,
        field_name="input_length_level",
    )
    if input_max_length > resolved_context_window:
        raise ValueError(
            "Invalid input_length_level="
            f"{input_max_length!r}; it exceeds context_window={resolved_context_window}."
        )

    # Keep this validation in the runtime boundary so hand-authored wrappers cannot
    # bypass the generator's requirement for concrete model-size metadata.
    parameter_count_bucket(parameter_count)

    if resolved_family == "encoder-embedding":
        if output_length_level is not None:
            _validated_positive_int(
                output_length_level,
                field_name="output_length_level",
            )
        return FinetuneLevelResolution(
            train_microbatch_size=train_microbatch_size,
            input_max_length=input_max_length,
            target_max_length=None,
            generation_max_new_tokens=None,
        )

    if output_length_level is None:
        raise ValueError(
            "Generation-capable families require an output_length_level to resolve runtime lengths."
        )
    output_length = _validated_positive_int(
        output_length_level,
        field_name="output_length_level",
    )

    if resolved_family == "decoder-generation":
        if input_max_length + output_length > resolved_context_window:
            raise ValueError(
                "Invalid decoder finetune lengths: input_length_level="
                f"{input_max_length} plus output_length_level={output_length} "
                f"exceeds context_window={resolved_context_window}."
            )
        return FinetuneLevelResolution(
            train_microbatch_size=train_microbatch_size,
            input_max_length=input_max_length,
            target_max_length=None,
            generation_max_new_tokens=output_length,
        )

    if output_length > resolved_context_window:
        raise ValueError(
            "Invalid output_length_level="
            f"{output_length!r}; it exceeds context_window={resolved_context_window}."
        )

    return FinetuneLevelResolution(
        train_microbatch_size=train_microbatch_size,
        input_max_length=input_max_length,
        target_max_length=output_length,
        generation_max_new_tokens=output_length,
    )


def resolved_allocated_cpu_count(
    *,
    env: Mapping[str, str] | None = None,
    cpu_count_getter: Callable[[], int | None] = os.cpu_count,
) -> int:
    """Resolve the CPU count allocated to the current process."""

    env_map = os.environ if env is None else env
    raw_slurm_cpus = env_map.get(_ENV_SLURM_CPUS_PER_TASK)
    if raw_slurm_cpus is not None and raw_slurm_cpus.strip():
        try:
            resolved = int(raw_slurm_cpus)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {_ENV_SLURM_CPUS_PER_TASK} value {raw_slurm_cpus!r}; expected a positive integer."
            ) from exc
        if resolved <= 0:
            raise ValueError(
                f"Invalid {_ENV_SLURM_CPUS_PER_TASK} value {raw_slurm_cpus!r}; expected a positive integer."
            )
        return resolved

    cpu_count = cpu_count_getter()
    if cpu_count is None or int(cpu_count) <= 0:
        return _DEFAULT_CPU_COUNT
    return int(cpu_count)


def resolved_loader_num_workers(
    *,
    env: Mapping[str, str] | None = None,
    cpu_count_getter: Callable[[], int | None] = os.cpu_count,
) -> int:
    """Resolve a conservative worker count for PyTorch data loaders."""

    allocated_cpus = resolved_allocated_cpu_count(
        env=env,
        cpu_count_getter=cpu_count_getter,
    )
    if allocated_cpus <= 2:
        return 1
    return max(1, min(_MAX_LOADER_WORKERS, allocated_cpus // 2))


def resolved_loader_runtime_policy(
    device,
    *,
    env: Mapping[str, str] | None = None,
    cpu_count_getter: Callable[[], int | None] = os.cpu_count,
) -> LoaderRuntimePolicy:
    """Resolve DataLoader settings from device kind and allocated CPUs."""

    num_workers = resolved_loader_num_workers(
        env=env,
        cpu_count_getter=cpu_count_getter,
    )
    return LoaderRuntimePolicy(
        pin_memory=getattr(device, "type", None) == "cuda",
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        prefetch_factor=_DEFAULT_PREFETCH_FACTOR if num_workers > 0 else None,
    )


def resolved_pad_to_multiple_of(*, device, resource_mode: str) -> int | None:
    """Return the preferred dynamic padding multiple for the runtime."""

    if getattr(device, "type", None) != "cuda":
        return None
    if str(resource_mode).lower() not in {"fp16", "bf16"}:
        return None
    return 8


def inference_batch_ladder(family: str) -> tuple[int, ...]:
    """Return the ordered inference batch ladder for one transformers family."""

    resolved_family = _normalized_family(family)
    return _INFERENCE_BATCH_LADDERS[resolved_family]


def select_initial_inference_batch_size(
    *,
    family: str,
    parameter_count: object,
    resource_mode: str,
    input_max_length: int,
    generation_max_new_tokens: int | None = None,
) -> int:
    """Pick the first inference batch size to try before any backoff."""

    ladder = inference_batch_ladder(family)
    bucket = parameter_count_bucket(parameter_count)
    resolved_resource_mode = _normalized_resource_mode(resource_mode)

    bucket_penalty = {
        "small": 0,
        "medium": 1,
        "large": 2,
        "xlarge": 3,
    }[bucket]
    input_penalty = 0
    if int(input_max_length) > 128:
        input_penalty += 1
    if int(input_max_length) > 512:
        input_penalty += 1
    if int(input_max_length) > 1024:
        input_penalty += 1

    generation_penalty = 0
    if generation_max_new_tokens is not None and int(generation_max_new_tokens) > 64:
        generation_penalty += 1
    if generation_max_new_tokens is not None and int(generation_max_new_tokens) > 256:
        generation_penalty += 1

    start_index = max(
        0,
        min(
            len(ladder) - 1,
            bucket_penalty
            + input_penalty
            + generation_penalty
            - _INFERENCE_RESOURCE_BONUS[resolved_resource_mode],
        ),
    )
    return int(ladder[start_index])


def initial_train_microbatch_size(
    *,
    effective_batch_size: int,
    longest_row_tokens: int,
    min_rows: int,
) -> int:
    """Pick how many samples the first training forward pass of a step holds.

    Never fewer than `min_rows` (the sampled per-device batch), so no draw runs
    smaller passes than before; CUDA OOM backoff handles anything that does not fit.
    """

    token_cap = _TRAIN_MICROBATCH_TOKEN_BUDGET // max(1, int(longest_row_tokens))
    return max(1, int(min_rows), min(int(effective_batch_size), token_cap))


def is_retryable_inference_batch_error(exc: BaseException) -> bool:
    """Return whether an out-of-memory failure should trigger batch-size backoff.

    Used by inference batch backoff and by training forward-pass backoff.
    """

    try:
        import torch
    except ModuleNotFoundError:  # pragma: no cover - only matters in minimal envs
        torch = None  # type: ignore[assignment]

    if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False

    message = str(exc)
    return any(
        marker in message
        for marker in (
            "CUDA out of memory",
            "CUDA error: out of memory",
            "MPS backend out of memory",
        )
    )
