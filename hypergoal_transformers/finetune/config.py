"""Fine-tuning configuration types for `hypergoal_transformers`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Mode = Literal["train", "eval"]
ResourceMode = Literal["fp32", "bf16", "fp16", "int8", "int4"]


@dataclass(slots=True)
class TrainConfig:
    """Training-loop configuration owned by the fine-tune strategy."""

    train_batch_size: int
    input_max_length: int
    target_max_length: int | None
    learning_rate: float
    epochs: int
    weight_decay: float
    warmup_ratio: float
    gradient_accumulation_steps: int
    optimizer: str
    lr_scheduler: str
    train_dataset_size_divisor: int = 1


@dataclass(frozen=True, slots=True)
class PrecisionPolicy:
    """Autocast and scaler decisions for a selected resource mode."""

    autocast_device_type: str | None
    autocast_dtype: object | None
    use_grad_scaler: bool


@dataclass(frozen=True, slots=True)
class BaseModelMetadata:
    """Validated metadata read from a selected pretrained base model."""

    model_name: str
    family: str
    parameter_count: object
    context_window: object
    resource_modes_supported: tuple[str, ...]
    train_batch_size_level: int
    input_length_level: int
    output_length_level: int | None
