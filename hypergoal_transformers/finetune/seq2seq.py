"""Public encoder-decoder fine-tuning algorithms."""

from __future__ import annotations

from hypergoal.core.grammar import (
    CategoricalValue,
    ContinuousValue,
    DiscreteValue,
    select_algorithm,
)
from hypergoal.core.registry import register_algorithm
from hypergoal.types import GeneratedText, Prompt, Seq, Target

from hypergoal_transformers.catalog.generated.text_generation_conditional import (
    HfInternalTestingTinyRandomT5ForConditionalGeneration,
)
from hypergoal_transformers.finetune.base import Seq2SeqFineTunerBase
from hypergoal_transformers.finetune.config import ResourceMode, TrainConfig
from hypergoal_transformers.finetune.strategies import (
    LoRAMixin,
    PartialUnfreezeMixin,
    validate_base_model_metadata,
)
from hypergoal_transformers.finetune.training_data import (
    canonicalize_generation_targets,
    to_list_str,
)
from hypergoal_transformers.shared.runtime_tuning import resolve_finetune_levels

SEQ2SEQ_GENERATION_BASE_MODEL = select_algorithm(
    Seq[Prompt],
    Seq[GeneratedText],
    include_tags=["seq2seq-base-model"],
    exclude_tags=["finetune"],
)

OPTIMIZER = CategoricalValue("adamw", "adafactor")
LR_SCHEDULER = CategoricalValue("linear", "cosine", "constant", "polynomial")
WARMUP_RATIO = CategoricalValue(0.0, 0.03, 0.06, 0.1, 0.2)
GRADIENT_ACCUMULATION = CategoricalValue(1, 2, 4, 8, 16, 32)
RESOURCE_MODE_GENERATION = CategoricalValue("fp32", "bf16", "fp16", "int8", "int4")
LEARNING_RATE_FULL = CategoricalValue(5e-6, 1e-5, 2e-5, 5e-5, 1e-4)
LEARNING_RATE_LORA = CategoricalValue(1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4)
ADAPTER_CAPACITY_LEVEL = CategoricalValue("xs", "s", "m", "l")
LORA_DROPOUT = CategoricalValue(0.0, 0.05, 0.1, 0.2)
LORA_BIAS = CategoricalValue("none", "lora_only")
UNFREEZE_DEPTH_LEVEL = CategoricalValue("xs", "s", "m", "l")
TRAIN_DATASET_SIZE_DIVISOR = CategoricalValue(1, 2, 4, 8, 16, 32, 64, 128)


def _resolved_seq2seq_levels(
    *,
    family: str,
    parameter_count: object,
    resource_mode: ResourceMode,
    context_window: object,
    finetune_strategy: str,
    base_model: object,
) -> tuple[int, int, int, int]:
    resolved = resolve_finetune_levels(
        family=family,
        parameter_count=parameter_count,
        finetune_strategy=finetune_strategy,
        resource_mode=resource_mode,
        context_window=context_window,
        train_batch_size_level=getattr(base_model, "train_batch_size_level"),
        input_length_level=getattr(base_model, "input_length_level"),
        output_length_level=getattr(base_model, "output_length_level"),
    )
    assert resolved.target_max_length is not None
    assert resolved.generation_max_new_tokens is not None
    return (
        resolved.train_microbatch_size,
        resolved.input_max_length,
        resolved.target_max_length,
        resolved.generation_max_new_tokens,
    )


class _Seq2SeqConfigMixin:
    def _set_seq2seq_config(
        self,
        *,
        base_model: object,
        generation_temperature: float,
        generation_do_sample: bool,
    ) -> None:
        metadata = validate_base_model_metadata(
            base_model, expected_family="encoder-decoder-generation"
        )
        self.base_model = base_model
        self.model_name = metadata.model_name
        self.family = metadata.family
        self.parameter_count = metadata.parameter_count
        self.context_window = metadata.context_window
        self.resource_modes_supported = metadata.resource_modes_supported
        self.generation_temperature = float(generation_temperature)
        self.generation_do_sample = bool(generation_do_sample)


@register_algorithm(
    description="HF seq2seq fine-tune (full) on Seq[Prompt] -> Seq[GeneratedText]",
    tags=[
        "transformers",
        "text-generation-conditional",
        "encoder-decoder-generation",
        "finetune",
        "full",
    ],
)
class HFTextGeneratorConditionalFineTuneFull(_Seq2SeqConfigMixin, Seq2SeqFineTunerBase):
    def __init__(
        self,
        *,
        base_model: SEQ2SEQ_GENERATION_BASE_MODEL = HfInternalTestingTinyRandomT5ForConditionalGeneration(),
        generation_temperature: ContinuousValue(0.1, 2.0) = 1.0,
        generation_do_sample: CategoricalValue(True, False) = False,
        learning_rate: LEARNING_RATE_FULL = 5e-5,
        epochs: DiscreteValue(1, 5) = 1,
        weight_decay: CategoricalValue(0.0, 0.001, 0.01, 0.05, 0.1) = 0.0,
        warmup_ratio: WARMUP_RATIO = 0.03,
        gradient_accumulation_steps: GRADIENT_ACCUMULATION = 1,
        optimizer: OPTIMIZER = "adamw",
        lr_scheduler: LR_SCHEDULER = "linear",
        resource_mode: RESOURCE_MODE_GENERATION = "fp32",
        train_dataset_size_divisor: TRAIN_DATASET_SIZE_DIVISOR = 1,
        seed: int = 0,
    ) -> None:
        self._set_seq2seq_config(
            base_model=base_model,
            generation_temperature=generation_temperature,
            generation_do_sample=generation_do_sample,
        )
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.optimizer = str(optimizer)
        self.lr_scheduler = str(lr_scheduler)
        self.resource_mode: ResourceMode = str(resource_mode)  # type: ignore[assignment]
        self.train_dataset_size_divisor = int(train_dataset_size_divisor)
        self.finetune_strategy = "full"
        super().__init__(seed=int(seed))

    def run(self, X: Seq[Prompt], y: Target[Seq[GeneratedText]]) -> Seq[GeneratedText]:
        xs = to_list_str(X)
        ys = canonicalize_generation_targets(y)
        (
            train_batch_size,
            input_max_length,
            target_max_length,
            generation_max_new_tokens,
        ) = _resolved_seq2seq_levels(
            family=self.family,
            parameter_count=self.parameter_count,
            resource_mode=self.resource_mode,
            context_window=self.context_window,
            finetune_strategy=self.finetune_strategy,
            base_model=self.base_model,
        )
        cfg = TrainConfig(
            train_batch_size=train_batch_size,
            input_max_length=input_max_length,
            target_max_length=target_max_length,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            train_dataset_size_divisor=self.train_dataset_size_divisor,
        )
        if self._mode == "train":
            self._fit(xs, ys, cfg)
        return self._generate(
            xs,
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
            generation_temperature=self.generation_temperature,
            generation_do_sample=self.generation_do_sample,
        )


@register_algorithm(
    description="HF seq2seq fine-tune (partial) on Seq[Prompt] -> Seq[GeneratedText]",
    tags=[
        "transformers",
        "text-generation-conditional",
        "encoder-decoder-generation",
        "finetune",
        "partial-finetune",
    ],
)
class HFTextGeneratorConditionalFineTunePartial(
    PartialUnfreezeMixin, _Seq2SeqConfigMixin, Seq2SeqFineTunerBase
):
    def __init__(
        self,
        *,
        base_model: SEQ2SEQ_GENERATION_BASE_MODEL = HfInternalTestingTinyRandomT5ForConditionalGeneration(),
        unfreeze_depth_level: UNFREEZE_DEPTH_LEVEL = "s",
        generation_temperature: ContinuousValue(0.1, 2.0) = 1.0,
        generation_do_sample: CategoricalValue(True, False) = False,
        learning_rate: LEARNING_RATE_FULL = 5e-5,
        epochs: DiscreteValue(1, 5) = 1,
        weight_decay: CategoricalValue(0.0, 0.001, 0.01, 0.05, 0.1) = 0.0,
        warmup_ratio: WARMUP_RATIO = 0.03,
        gradient_accumulation_steps: GRADIENT_ACCUMULATION = 1,
        optimizer: OPTIMIZER = "adamw",
        lr_scheduler: LR_SCHEDULER = "linear",
        resource_mode: RESOURCE_MODE_GENERATION = "fp32",
        train_dataset_size_divisor: TRAIN_DATASET_SIZE_DIVISOR = 1,
        seed: int = 0,
    ) -> None:
        self.unfreeze_depth_level = str(unfreeze_depth_level)
        self._set_seq2seq_config(
            base_model=base_model,
            generation_temperature=generation_temperature,
            generation_do_sample=generation_do_sample,
        )
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.optimizer = str(optimizer)
        self.lr_scheduler = str(lr_scheduler)
        self.resource_mode: ResourceMode = str(resource_mode)  # type: ignore[assignment]
        self.train_dataset_size_divisor = int(train_dataset_size_divisor)
        self.finetune_strategy = "partial"
        super().__init__(seed=int(seed))

    def _apply_strategy(self) -> None:
        self._set_partial_trainable_layers()

    def run(self, X: Seq[Prompt], y: Target[Seq[GeneratedText]]) -> Seq[GeneratedText]:
        xs = to_list_str(X)
        ys = canonicalize_generation_targets(y)
        (
            train_batch_size,
            input_max_length,
            target_max_length,
            generation_max_new_tokens,
        ) = _resolved_seq2seq_levels(
            family=self.family,
            parameter_count=self.parameter_count,
            resource_mode=self.resource_mode,
            context_window=self.context_window,
            finetune_strategy=self.finetune_strategy,
            base_model=self.base_model,
        )
        cfg = TrainConfig(
            train_batch_size=train_batch_size,
            input_max_length=input_max_length,
            target_max_length=target_max_length,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            train_dataset_size_divisor=self.train_dataset_size_divisor,
        )
        if self._mode == "train":
            self._fit(xs, ys, cfg)
        return self._generate(
            xs,
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
            generation_temperature=self.generation_temperature,
            generation_do_sample=self.generation_do_sample,
        )


@register_algorithm(
    description="HF seq2seq fine-tune (LoRA) on Seq[Prompt] -> Seq[GeneratedText]",
    tags=[
        "transformers",
        "text-generation-conditional",
        "encoder-decoder-generation",
        "finetune",
        "lora",
    ],
)
class HFTextGeneratorConditionalFineTuneLoRA(
    LoRAMixin, _Seq2SeqConfigMixin, Seq2SeqFineTunerBase
):
    def __init__(
        self,
        *,
        base_model: SEQ2SEQ_GENERATION_BASE_MODEL = HfInternalTestingTinyRandomT5ForConditionalGeneration(),
        adapter_capacity_level: ADAPTER_CAPACITY_LEVEL = "s",
        lora_dropout: LORA_DROPOUT = 0.0,
        lora_bias: LORA_BIAS = "none",
        generation_temperature: ContinuousValue(0.1, 2.0) = 1.0,
        generation_do_sample: CategoricalValue(True, False) = False,
        learning_rate: LEARNING_RATE_LORA = 5e-5,
        epochs: DiscreteValue(1, 5) = 1,
        weight_decay: CategoricalValue(0.0, 0.001, 0.01, 0.05, 0.1) = 0.0,
        warmup_ratio: WARMUP_RATIO = 0.03,
        gradient_accumulation_steps: GRADIENT_ACCUMULATION = 1,
        optimizer: OPTIMIZER = "adamw",
        lr_scheduler: LR_SCHEDULER = "linear",
        resource_mode: RESOURCE_MODE_GENERATION = "fp32",
        train_dataset_size_divisor: TRAIN_DATASET_SIZE_DIVISOR = 1,
        seed: int = 0,
    ) -> None:
        self.adapter_capacity_level = str(adapter_capacity_level)
        self.lora_dropout = float(lora_dropout)
        self.lora_bias = str(lora_bias)
        self._set_seq2seq_config(
            base_model=base_model,
            generation_temperature=generation_temperature,
            generation_do_sample=generation_do_sample,
        )
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.optimizer = str(optimizer)
        self.lr_scheduler = str(lr_scheduler)
        self.resource_mode: ResourceMode = str(resource_mode)  # type: ignore[assignment]
        self.train_dataset_size_divisor = int(train_dataset_size_divisor)
        self.finetune_strategy = "lora"
        super().__init__(seed=int(seed))

    def _apply_strategy(self) -> None:
        self._apply_lora(task_type="SEQ_2_SEQ_LM")

    def run(self, X: Seq[Prompt], y: Target[Seq[GeneratedText]]) -> Seq[GeneratedText]:
        xs = to_list_str(X)
        ys = canonicalize_generation_targets(y)
        (
            train_batch_size,
            input_max_length,
            target_max_length,
            generation_max_new_tokens,
        ) = _resolved_seq2seq_levels(
            family=self.family,
            parameter_count=self.parameter_count,
            resource_mode=self.resource_mode,
            context_window=self.context_window,
            finetune_strategy=self.finetune_strategy,
            base_model=self.base_model,
        )
        cfg = TrainConfig(
            train_batch_size=train_batch_size,
            input_max_length=input_max_length,
            target_max_length=target_max_length,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            train_dataset_size_divisor=self.train_dataset_size_divisor,
        )
        if self._mode == "train":
            self._fit(xs, ys, cfg)
        return self._generate(
            xs,
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
            generation_temperature=self.generation_temperature,
            generation_do_sample=self.generation_do_sample,
        )


__all__ = [
    "HFTextGeneratorConditionalFineTuneFull",
    "HFTextGeneratorConditionalFineTunePartial",
    "HFTextGeneratorConditionalFineTuneLoRA",
]
