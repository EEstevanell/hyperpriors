"""Strategy helpers and validation for transformers fine-tuning."""

from __future__ import annotations

import contextlib
import math
import os

from hypergoal_transformers.finetune.config import (
    BaseModelMetadata,
    PrecisionPolicy,
    ResourceMode,
    TrainConfig,
)
from hypergoal_transformers.finetune.training_data import (
    validate_base_model_metadata as _validate_base_model_metadata,
)

_NO_DECAY_NAME_MARKERS: tuple[str, ...] = (
    "bias",
    "LayerNorm.weight",
    "layer_norm.weight",
    "layernorm.weight",
)
_UNFREEZE_DEPTH_FRACTIONS: dict[str, float] = {
    "xs": 0.125,
    "s": 0.25,
    "m": 0.5,
    "l": 1.0,
}
_ADAPTER_CAPACITY_TO_LORA: dict[str, tuple[int, int]] = {
    "xs": (4, 8),
    "s": (8, 16),
    "m": (16, 32),
    "l": (32, 64),
}


def _partition_weight_decay_params(model) -> tuple[list[object], list[object]]:
    decay_params: list[object] = []
    no_decay_params: list[object] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(marker in name for marker in _NO_DECAY_NAME_MARKERS):
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)
    return decay_params, no_decay_params


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch RNGs."""

    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolved_runtime_seed(fallback_seed: int) -> int:
    """Resolve runtime seed from environment or instance default."""

    seed_text = os.environ.get("HYPERGOAL_SEED")
    if seed_text is None:
        return int(fallback_seed)
    try:
        return int(seed_text)
    except ValueError as exc:
        raise ValueError(
            "Invalid HYPERGOAL_SEED value. Expected an integer runtime seed."
        ) from exc


def training_optimizer(model, cfg: TrainConfig):
    """Build the optimizer requested by the fine-tune config."""

    import torch
    from transformers import Adafactor

    decay_params, no_decay_params = _partition_weight_decay_params(model)
    if not decay_params and not no_decay_params:
        raise ValueError("No trainable parameters remain after applying the strategy.")
    param_groups = []
    if decay_params:
        param_groups.append(
            {
                "params": decay_params,
                "weight_decay": float(cfg.weight_decay),
            }
        )
    if no_decay_params:
        param_groups.append(
            {
                "params": no_decay_params,
                "weight_decay": 0.0,
            }
        )

    optimizer_name = str(cfg.optimizer).lower()
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            param_groups,
            lr=cfg.learning_rate,
        )
    if optimizer_name == "adafactor":
        return Adafactor(
            param_groups,
            lr=cfg.learning_rate,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer!r}")


def training_scheduler(optimizer, cfg: TrainConfig, *, total_steps: int):
    """Build the learning-rate scheduler requested by the fine-tune config."""

    from transformers import get_scheduler

    scheduler_name = str(cfg.lr_scheduler).lower()
    if scheduler_name not in {"linear", "cosine", "constant", "polynomial"}:
        raise ValueError(f"Unsupported lr_scheduler: {cfg.lr_scheduler!r}")

    warmup_ratio = float(cfg.warmup_ratio)
    if warmup_ratio <= 0.0:
        warmup_steps = 0
    else:
        warmup_steps = max(1, int(math.ceil(warmup_ratio * float(total_steps))))
    if total_steps > 1:
        warmup_steps = min(warmup_steps, int(total_steps) - 1)
    upstream_scheduler_name = scheduler_name
    if scheduler_name == "constant" and warmup_steps > 0:
        upstream_scheduler_name = "constant_with_warmup"
    return get_scheduler(
        upstream_scheduler_name,
        optimizer=optimizer,
        num_warmup_steps=max(0, warmup_steps),
        num_training_steps=max(1, total_steps),
    )


def validate_base_model_metadata(
    base_model: object,
    *,
    expected_family: str,
) -> BaseModelMetadata:
    """Validate wrapper/base-model compatibility via the training-data contract."""

    return _validate_base_model_metadata(
        base_model,
        expected_family=expected_family,
    )


def precision_policy_for_resource_mode(
    *, resource_mode: ResourceMode, device
) -> PrecisionPolicy:
    """Return the precision policy for the selected runtime mode."""

    import torch

    mode = str(resource_mode).lower()
    if mode == "bf16":
        return PrecisionPolicy(
            autocast_device_type="cuda",
            autocast_dtype=torch.bfloat16,
            use_grad_scaler=False,
        )
    if mode == "fp16":
        return PrecisionPolicy(
            autocast_device_type="cuda",
            autocast_dtype=torch.float16,
            use_grad_scaler=True,
        )
    if mode in {"fp32", "int8", "int4"}:
        return PrecisionPolicy(
            autocast_device_type=None,
            autocast_dtype=None,
            use_grad_scaler=False,
        )
    raise ValueError(f"Unsupported resource_mode: {resource_mode!r}")


def autocast_context(*, device, resource_mode: ResourceMode) -> object:
    """Return an autocast context suitable for the selected resource mode."""

    import torch

    policy = precision_policy_for_resource_mode(
        resource_mode=resource_mode, device=device
    )
    if policy.autocast_device_type is None or policy.autocast_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(
        device_type=policy.autocast_device_type,
        dtype=policy.autocast_dtype,
    )


def grad_scaler_for_resource_mode(*, device, resource_mode: ResourceMode):
    """Return a GradScaler for resource modes that need it."""

    import torch

    policy = precision_policy_for_resource_mode(
        resource_mode=resource_mode, device=device
    )
    if not policy.use_grad_scaler:
        return None

    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        return amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def backward_and_maybe_step(
    *,
    loss,
    optimizer,
    scheduler,
    scaler,
    should_step: bool,
) -> None:
    """Backpropagate and optionally apply one optimizer/scheduler step."""

    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
    if should_step:
        optimizer_step(optimizer=optimizer, scheduler=scheduler, scaler=scaler)


def optimizer_step(*, optimizer, scheduler, scaler) -> None:
    """Apply one optimizer/scheduler step to the accumulated gradients."""

    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def resource_mode_load_kwargs(
    *, resource_mode: ResourceMode, device
) -> dict[str, object]:
    """Return `from_pretrained` kwargs implied by the selected resource mode."""

    choice = str(resource_mode).lower()
    if choice not in {"int8", "int4"}:
        return {}
    from transformers import BitsAndBytesConfig

    if choice == "int8":
        return {
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
            "device_map": {"": int(device.index or 0)},
        }
    if choice == "int4":
        return {
            "quantization_config": BitsAndBytesConfig(load_in_4bit=True),
            "device_map": {"": int(device.index or 0)},
        }
    raise ValueError(f"Unsupported resource_mode: {resource_mode!r}")


def move_model_to_device(model, device, *, resource_mode: ResourceMode) -> None:
    """Move the model to the execution device when quantization does not handle it."""

    if str(resource_mode).lower() in {"int8", "int4"}:
        return
    model.to(device)


def validate_resource_mode(
    *,
    resource_mode: ResourceMode,
    family: str,
    device,
) -> None:
    """Validate whether the selected runtime mode is supported on the resolved device."""

    import torch

    choice = str(resource_mode).lower()
    if choice == "fp32":
        return
    if choice == "bf16":
        if device.type != "cuda":
            raise ValueError(
                "Requested resource_mode='bf16' but the resolved device is not CUDA."
            )
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
        if not callable(is_bf16_supported) or not bool(is_bf16_supported()):
            raise ValueError(
                "Requested resource_mode='bf16' but CUDA bf16 support is unavailable on the resolved device."
            )
        return
    if choice == "fp16":
        if device.type != "cuda":
            raise ValueError(
                "Requested resource_mode='fp16' but the resolved device is not CUDA."
            )
        return
    if choice in {"int8", "int4"}:
        if family not in {"decoder-generation", "encoder-decoder-generation"}:
            raise ValueError(
                f"Requested resource_mode={resource_mode!r} but quantized execution is not supported for family {family!r}."
            )
        if device.type != "cuda":
            raise ValueError(
                f"Requested resource_mode={resource_mode!r} but quantized execution requires CUDA."
            )
        return
    raise ValueError(f"Unsupported resource_mode: {resource_mode!r}")


def infer_lora_target_modules(model) -> list[str]:
    """Infer a conservative set of LoRA target module suffixes."""

    import torch.nn as nn

    candidates = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "c_attn",
        "c_proj",
        "q_lin",
        "k_lin",
        "v_lin",
        "out_lin",
        "query",
        "key",
        "value",
        "dense",
        "q",
        "k",
        "v",
        "o",
    ]

    suffixes: set[str] = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Module):
            continue
        suffix = name.split(".")[-1]
        if suffix in candidates:
            suffixes.add(suffix)

    if not suffixes:
        raise ValueError(
            "No supported LoRA target modules found for this model architecture."
        )
    return sorted(suffixes)


def _can_mark_trainable(parameter: object) -> bool:
    dtype = getattr(parameter, "dtype", None)
    is_floating_point = getattr(dtype, "is_floating_point", False)
    is_complex = getattr(dtype, "is_complex", False)
    return bool(is_floating_point or is_complex)


class PartialUnfreezeMixin:
    """Strategy mixin that unfreezes the final transformer blocks plus task heads."""

    unfreeze_depth_level: str

    def _resolved_unfreeze_depth(self, total_layers: int) -> int:
        level = str(getattr(self, "unfreeze_depth_level", "xs")).lower()
        fraction = _UNFREEZE_DEPTH_FRACTIONS.get(level)
        if fraction is None:
            raise ValueError(
                "Unsupported unfreeze_depth_level="
                f"{getattr(self, 'unfreeze_depth_level', None)!r}."
            )
        return min(total_layers, max(1, int(math.ceil(total_layers * fraction))))

    def _set_partial_trainable_layers(self) -> None:
        if self._model is None:
            return

        for parameter in self._model.parameters():
            parameter.requires_grad = False

        import re

        patterns = [
            ("decoder", re.compile(r"(?:^|\.)transformer\.h\.(\d+)\.")),
            ("decoder", re.compile(r"(?:^|\.)h\.(\d+)\.")),
            ("decoder", re.compile(r"(?:^|\.)model\.layers\.(\d+)\.")),
            ("decoder", re.compile(r"(?:^|\.)layers\.(\d+)\.")),
            ("encoder", re.compile(r"(?:^|\.)encoder\.layer\.(\d+)\.")),
            ("encoder", re.compile(r"(?:^|\.)encoder\.block\.(\d+)\.")),
            ("decoder", re.compile(r"(?:^|\.)decoder\.layer\.(\d+)\.")),
            ("decoder", re.compile(r"(?:^|\.)decoder\.block\.(\d+)\.")),
            ("encoder", re.compile(r"(?:^|\.)layer\.(\d+)\.")),
        ]

        stack_to_params: dict[str, dict[int, list[object]]] = {}
        for name, parameter in self._model.named_parameters():
            for stack_name, pattern in patterns:
                match = pattern.search(name)
                if not match:
                    continue
                index = int(match.group(1))
                stack_to_params.setdefault(stack_name, {}).setdefault(index, []).append(
                    parameter
                )
                break

        if stack_to_params:
            for index_to_params in stack_to_params.values():
                indices = sorted(index_to_params.keys())
                trainable_layers = self._resolved_unfreeze_depth(len(indices))
                for index in indices[-trainable_layers:]:
                    for parameter in index_to_params[index]:
                        if _can_mark_trainable(parameter):
                            parameter.requires_grad = True

        head_keywords = tuple(
            keyword
            for keyword in getattr(self, "_partial_head_keywords", ())
            if keyword
        )
        if not head_keywords:
            return
        for name, parameter in self._model.named_parameters():
            if any(
                keyword in name for keyword in head_keywords
            ) and _can_mark_trainable(parameter):
                parameter.requires_grad = True


class LoRAMixin:
    """Strategy mixin that applies LoRA adapters to the active model."""

    adapter_capacity_level: str
    lora_dropout: float
    lora_bias: str

    def _resolved_lora_capacity(self) -> tuple[int, int]:
        level = str(getattr(self, "adapter_capacity_level", "xs")).lower()
        capacity = _ADAPTER_CAPACITY_TO_LORA.get(level)
        if capacity is None:
            raise ValueError(
                "Unsupported adapter_capacity_level="
                f"{getattr(self, 'adapter_capacity_level', None)!r}."
            )
        return capacity

    def _apply_lora(self, *, task_type: str) -> None:
        if self._model is None:
            return

        from peft import LoraConfig, TaskType, get_peft_model

        target_modules = infer_lora_target_modules(self._model)
        task = getattr(TaskType, str(task_type), None)
        if task is None:
            raise ValueError(f"Unsupported PEFT TaskType: {task_type!r}")
        lora_r, lora_alpha = self._resolved_lora_capacity()
        config = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(self.lora_dropout),
            bias=str(self.lora_bias),
            inference_mode=False,
            task_type=task,
            target_modules=target_modules,
        )
        self._model = get_peft_model(self._model, config)
