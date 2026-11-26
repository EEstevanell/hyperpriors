"""Public encoder-classifier fine-tuning algorithms."""

from __future__ import annotations

from hypergoal.core.grammar import CategoricalValue, DiscreteValue, select_algorithm
from hypergoal.core.registry import register_algorithm
from hypergoal.types import (
    MatrixContinuousDense,
    Seq,
    Sentence,
    Target,
    Text,
    VectorCategorical,
)

from hypergoal_transformers.catalog.generated.embedding import DistilBertBaseUncased
from hypergoal_transformers.finetune.base import SequenceClassifierFineTunerBase
from hypergoal_transformers.finetune.config import ResourceMode, TrainConfig
from hypergoal_transformers.finetune.strategies import (
    LoRAMixin,
    PartialUnfreezeMixin,
    validate_base_model_metadata,
)
from hypergoal_transformers.finetune.training_data import to_list_str
from hypergoal_transformers.shared.runtime_tuning import resolve_finetune_levels

ENCODER_CLASSIFIER_BASE_MODEL = select_algorithm(
    Seq[Sentence],
    MatrixContinuousDense,
    include_tags=["classification-base-model"],
    exclude_tags=["finetune"],
)

OPTIMIZER = CategoricalValue("adamw")
LR_SCHEDULER = CategoricalValue("linear", "cosine", "constant")
WARMUP_RATIO = CategoricalValue(0.0, 0.03, 0.06, 0.1, 0.2)
GRADIENT_ACCUMULATION = CategoricalValue(1, 2, 4, 8, 16, 32)
RESOURCE_MODE_ENCODER = CategoricalValue("fp32", "bf16", "fp16")
LEARNING_RATE_FULL = CategoricalValue(5e-6, 1e-5, 2e-5, 5e-5, 1e-4)
LEARNING_RATE_LORA = CategoricalValue(1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4)
ADAPTER_CAPACITY_LEVEL = CategoricalValue("xs", "s", "m", "l")
LORA_DROPOUT = CategoricalValue(0.0, 0.05, 0.1, 0.2)
LORA_BIAS = CategoricalValue("none", "lora_only")
UNFREEZE_DEPTH_LEVEL = CategoricalValue("xs", "s", "m", "l")


def _resolved_classifier_levels(
    *,
    family: str,
    parameter_count: object,
    resource_mode: ResourceMode,
    context_window: object,
    finetune_strategy: str,
    base_model: object,
) -> tuple[int, int]:
    resolved = resolve_finetune_levels(
        family=family,
        parameter_count=parameter_count,
        finetune_strategy=finetune_strategy,
        resource_mode=resource_mode,
        context_window=context_window,
        train_batch_size_level=getattr(base_model, "train_batch_size_level"),
        input_length_level=getattr(base_model, "input_length_level"),
    )
    return resolved.train_microbatch_size, resolved.input_max_length


@register_algorithm(
    description="HF text classifier fine-tune (full) on Seq[Text] -> VectorCategorical",
    tags=["transformers", "classifier", "encoder-classifier", "finetune", "full"],
)
class HFTextClassifierFineTuneFull(SequenceClassifierFineTunerBase):
    def __init__(
        self,
        *,
        base_model: ENCODER_CLASSIFIER_BASE_MODEL = DistilBertBaseUncased(),
        learning_rate: LEARNING_RATE_FULL = 5e-5,
        epochs: DiscreteValue(1, 5) = 1,
        weight_decay: CategoricalValue(0.0, 0.001, 0.01, 0.05, 0.1) = 0.0,
        warmup_ratio: WARMUP_RATIO = 0.03,
        gradient_accumulation_steps: GRADIENT_ACCUMULATION = 1,
        optimizer: OPTIMIZER = "adamw",
        lr_scheduler: LR_SCHEDULER = "linear",
        resource_mode: RESOURCE_MODE_ENCODER = "fp32",
        seed: int = 0,
    ) -> None:
        metadata = validate_base_model_metadata(
            base_model, expected_family="encoder-embedding"
        )
        self.base_model = base_model
        self.model_name = metadata.model_name
        self.family = metadata.family
        self.parameter_count = metadata.parameter_count
        self.context_window = metadata.context_window
        self.resource_modes_supported = metadata.resource_modes_supported
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.optimizer = str(optimizer)
        self.lr_scheduler = str(lr_scheduler)
        self.resource_mode: ResourceMode = str(resource_mode)  # type: ignore[assignment]
        self.finetune_strategy = "full"
        super().__init__(seed=int(seed))

    def run(self, X: Seq[Text], y: Target[VectorCategorical]) -> VectorCategorical:
        import numpy as np

        xs = to_list_str(X)
        ys = to_list_str(y)
        train_batch_size, input_max_length = _resolved_classifier_levels(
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
            target_max_length=None,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
        )
        if self._mode == "train":
            self._fit(xs, ys, cfg)
        preds = self._predict(
            xs,
            input_max_length=input_max_length,
        )
        return np.asarray(preds, dtype=object)


@register_algorithm(
    description="HF text classifier fine-tune (partial) on Seq[Text] -> VectorCategorical",
    tags=[
        "transformers",
        "classifier",
        "encoder-classifier",
        "finetune",
        "partial-finetune",
    ],
)
class HFTextClassifierFineTunePartial(
    PartialUnfreezeMixin, SequenceClassifierFineTunerBase
):
    def __init__(
        self,
        *,
        base_model: ENCODER_CLASSIFIER_BASE_MODEL = DistilBertBaseUncased(),
        unfreeze_depth_level: UNFREEZE_DEPTH_LEVEL = "s",
        learning_rate: LEARNING_RATE_FULL = 5e-5,
        epochs: DiscreteValue(1, 5) = 1,
        weight_decay: CategoricalValue(0.0, 0.001, 0.01, 0.05, 0.1) = 0.0,
        warmup_ratio: WARMUP_RATIO = 0.03,
        gradient_accumulation_steps: GRADIENT_ACCUMULATION = 1,
        optimizer: OPTIMIZER = "adamw",
        lr_scheduler: LR_SCHEDULER = "linear",
        resource_mode: RESOURCE_MODE_ENCODER = "fp32",
        seed: int = 0,
    ) -> None:
        metadata = validate_base_model_metadata(
            base_model, expected_family="encoder-embedding"
        )
        self.base_model = base_model
        self.model_name = metadata.model_name
        self.family = metadata.family
        self.parameter_count = metadata.parameter_count
        self.context_window = metadata.context_window
        self.resource_modes_supported = metadata.resource_modes_supported
        self.unfreeze_depth_level = str(unfreeze_depth_level)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.optimizer = str(optimizer)
        self.lr_scheduler = str(lr_scheduler)
        self.resource_mode: ResourceMode = str(resource_mode)  # type: ignore[assignment]
        self.finetune_strategy = "partial"
        super().__init__(seed=int(seed))

    def _apply_strategy(self) -> None:
        self._set_partial_trainable_layers()

    def run(self, X: Seq[Text], y: Target[VectorCategorical]) -> VectorCategorical:
        import numpy as np

        xs = to_list_str(X)
        ys = to_list_str(y)
        train_batch_size, input_max_length = _resolved_classifier_levels(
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
            target_max_length=None,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
        )
        if self._mode == "train":
            self._fit(xs, ys, cfg)
        preds = self._predict(
            xs,
            input_max_length=input_max_length,
        )
        return np.asarray(preds, dtype=object)


@register_algorithm(
    description="HF text classifier fine-tune (LoRA) on Seq[Text] -> VectorCategorical",
    tags=["transformers", "classifier", "encoder-classifier", "finetune", "lora"],
)
class HFTextClassifierFineTuneLoRA(LoRAMixin, SequenceClassifierFineTunerBase):
    def __init__(
        self,
        *,
        base_model: ENCODER_CLASSIFIER_BASE_MODEL = DistilBertBaseUncased(),
        adapter_capacity_level: ADAPTER_CAPACITY_LEVEL = "s",
        lora_dropout: LORA_DROPOUT = 0.0,
        lora_bias: LORA_BIAS = "none",
        learning_rate: LEARNING_RATE_LORA = 5e-5,
        epochs: DiscreteValue(1, 5) = 1,
        weight_decay: CategoricalValue(0.0, 0.001, 0.01, 0.05, 0.1) = 0.0,
        warmup_ratio: WARMUP_RATIO = 0.03,
        gradient_accumulation_steps: GRADIENT_ACCUMULATION = 1,
        optimizer: OPTIMIZER = "adamw",
        lr_scheduler: LR_SCHEDULER = "linear",
        resource_mode: RESOURCE_MODE_ENCODER = "fp32",
        seed: int = 0,
    ) -> None:
        metadata = validate_base_model_metadata(
            base_model, expected_family="encoder-embedding"
        )
        self.base_model = base_model
        self.model_name = metadata.model_name
        self.family = metadata.family
        self.parameter_count = metadata.parameter_count
        self.context_window = metadata.context_window
        self.resource_modes_supported = metadata.resource_modes_supported
        self.adapter_capacity_level = str(adapter_capacity_level)
        self.lora_dropout = float(lora_dropout)
        self.lora_bias = str(lora_bias)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.optimizer = str(optimizer)
        self.lr_scheduler = str(lr_scheduler)
        self.resource_mode: ResourceMode = str(resource_mode)  # type: ignore[assignment]
        self.finetune_strategy = "lora"
        super().__init__(seed=int(seed))

    def _apply_strategy(self) -> None:
        self._apply_lora(task_type="SEQ_CLS")

    def run(self, X: Seq[Text], y: Target[VectorCategorical]) -> VectorCategorical:
        import numpy as np

        xs = to_list_str(X)
        ys = to_list_str(y)
        train_batch_size, input_max_length = _resolved_classifier_levels(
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
            target_max_length=None,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
        )
        if self._mode == "train":
            self._fit(xs, ys, cfg)
        preds = self._predict(
            xs,
            input_max_length=input_max_length,
        )
        return np.asarray(preds, dtype=object)


__all__ = [
    "HFTextClassifierFineTuneFull",
    "HFTextClassifierFineTunePartial",
    "HFTextClassifierFineTuneLoRA",
]
