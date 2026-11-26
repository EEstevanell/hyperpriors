"""Shared fine-tuning base classes for `hypergoal_transformers`."""

from __future__ import annotations

from contextlib import contextmanager
import random

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal_transformers.finetune.config import Mode, TrainConfig
from hypergoal_transformers.finetune.strategies import (
    autocast_context,
    backward_and_maybe_step,
    grad_scaler_for_resource_mode,
    move_model_to_device,
    optimizer_step,
    resource_mode_load_kwargs,
    resolved_runtime_seed,
    set_seed,
    training_optimizer,
    training_scheduler,
    validate_resource_mode,
)
from hypergoal_transformers.finetune.training_data import (
    SequenceClassifierSample,
    batch_indices,
    epoch_batch_indices,
    make_causal_lm_collator,
    make_seq2seq_collator,
    make_sequence_classifier_collator,
    optimizer_step_indices,
    pad_tokenize,
    prepare_causal_lm_samples,
    prepare_seq2seq_samples,
    prepare_sequence_classifier_samples,
)
from hypergoal_transformers.shared.cache import from_pretrained_with_cache_fallback
from hypergoal_transformers.shared.loading import resolved_model_device
from hypergoal_transformers.shared.runtime_tuning import (
    InferenceBatchCacheKey,
    inference_batch_ladder,
    initial_train_microbatch_size,
    is_retryable_inference_batch_error,
    resolved_loader_runtime_policy,
    resolved_pad_to_multiple_of,
    select_initial_inference_batch_size,
)


@contextmanager
def temporary_padding_side(tokenizer, padding_side: str):
    """Temporarily override tokenizer padding side when supported."""

    if not hasattr(tokenizer, "padding_side"):
        yield
        return

    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = padding_side
    try:
        yield
    finally:
        tokenizer.padding_side = previous_padding_side


def training_loader_kwargs(device) -> dict[str, object]:
    """Return device-specific DataLoader keyword arguments for training."""

    policy = resolved_loader_runtime_policy(device)
    loader_kwargs: dict[str, object] = {
        "pin_memory": policy.pin_memory,
        "num_workers": policy.num_workers,
    }
    if policy.persistent_workers:
        loader_kwargs["persistent_workers"] = True
    if policy.prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = policy.prefetch_factor
    return loader_kwargs


def move_batch_to_device(batch: dict[str, object], device) -> dict[str, object]:
    """Move one collated training batch to the resolved runtime device."""

    non_blocking = getattr(device, "type", None) == "cuda"
    return {
        key: value.to(device, non_blocking=non_blocking) for key, value in batch.items()
    }


def sample_training_pairs_by_divisor(
    X: list[str],
    y: list[str],
    *,
    train_dataset_size_divisor: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Return a deterministic shuffled subset of aligned training pairs."""

    divisor = int(train_dataset_size_divisor)
    if divisor < 1:
        raise ValueError("train_dataset_size_divisor must be >= 1.")
    if len(X) != len(y):
        raise ValueError(
            "Training inputs and targets must have equal length before sampling."
        )
    if divisor == 1:
        return list(X), list(y)
    if not X:
        return [], []

    sample_size = min(len(X), max(1, len(X) // divisor))
    indices = list(range(len(X)))
    random.Random(int(seed)).shuffle(indices)
    selected = indices[:sample_size]
    return [X[index] for index in selected], [y[index] for index in selected]


def ensure_padding_token(tokenizer, model) -> None:
    """Ensure decoder-style models expose a usable pad token."""

    if getattr(tokenizer, "pad_token", None) is not None:
        return
    eos = getattr(tokenizer, "eos_token", None)
    if eos is None:
        return
    tokenizer.pad_token = eos
    if hasattr(model, "config") and getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id


def sanitize_sequence_classifier_config(config) -> None:
    """Normalize config fields that third-party classifier heads expect to be floats."""

    if not hasattr(config, "classifier_dropout"):
        return
    if getattr(config, "classifier_dropout", None) is not None:
        return

    fallback_attrs = (
        "classifier_dropout_prob",
        "hidden_dropout_prob",
        "dropout",
        "embd_pdrop",
        "resid_pdrop",
        "attention_probs_dropout_prob",
    )
    for attr_name in fallback_attrs:
        candidate = getattr(config, attr_name, None)
        if isinstance(candidate, (int, float)):
            config.classifier_dropout = float(candidate)
            return
    config.classifier_dropout = 0.0


def validate_resolved_lengths_against_context_window(
    *,
    model_name: str,
    context_window: object,
    input_length_level: str,
    input_max_length: int,
    output_length_level: str | None = None,
    target_max_length: int | None = None,
    generation_max_new_tokens: int | None = None,
) -> None:
    """Fail explicitly when resolved lengths exceed the selected model context."""

    if not isinstance(context_window, int):
        return
    if context_window <= 0:
        raise ValueError(
            f"Model {model_name!r} exposes invalid context_window={context_window!r}."
        )

    checks: list[tuple[str, str, int | None]] = [
        ("input_max_length", str(input_length_level), int(input_max_length)),
        ("target_max_length", str(output_length_level), target_max_length),
        (
            "generation_max_new_tokens",
            str(output_length_level),
            generation_max_new_tokens,
        ),
    ]
    for field_name, level, value in checks:
        if value is None:
            continue
        if int(value) > int(context_window):
            raise ValueError(
                f"Resolved {field_name}={value} from level={level!r} for model "
                f"{model_name!r} exceeds context_window={context_window}."
            )


class FineTuneBase(AlgorithmBase):
    """Lifecycle base for stateful train/eval transformers algorithms."""

    model_name: str

    def __init__(self, *, seed: int) -> None:
        self._mode: Mode = "train"
        self._seed = int(seed)
        self._device = None
        self._tokenizer = None
        self._model = None
        self._inference_batch_cache: dict[InferenceBatchCacheKey, int] = {}

    def _runtime_seed(self) -> int:
        return resolved_runtime_seed(self._seed)

    def reset(self) -> None:
        self._tokenizer = None
        self._model = None
        self._device = None
        self._inference_batch_cache = {}
        self._mode = "train"

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def _ensure_model(self, **kwargs) -> None:  # pragma: no cover - abstract hook
        raise NotImplementedError

    def _inference_batch_cache_key(
        self,
        *,
        input_max_length: int,
        generation_max_new_tokens: int | None,
    ) -> InferenceBatchCacheKey:
        assert self._device is not None
        device_index = getattr(self._device, "index", None)
        return InferenceBatchCacheKey(
            family=str(getattr(self, "family")),
            device_type=str(getattr(self._device, "type", "unknown")),
            device_index=(None if device_index is None else int(device_index)),
            resource_mode=str(getattr(self, "resource_mode", "fp32")),
            input_max_length=int(input_max_length),
            generation_max_new_tokens=(
                None
                if generation_max_new_tokens is None
                else int(generation_max_new_tokens)
            ),
        )

    def _candidate_inference_batch_sizes(
        self,
        *,
        input_max_length: int,
        generation_max_new_tokens: int | None,
    ) -> tuple[int, ...]:
        family = str(getattr(self, "family"))
        ladder = inference_batch_ladder(family)
        cache_key = self._inference_batch_cache_key(
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
        )
        cached = self._inference_batch_cache.get(cache_key)
        if cached is not None:
            return (int(cached),) + tuple(size for size in ladder if size < int(cached))

        initial_size = select_initial_inference_batch_size(
            family=family,
            parameter_count=getattr(self, "parameter_count"),
            resource_mode=str(getattr(self, "resource_mode", "fp32")),
            input_max_length=int(input_max_length),
            generation_max_new_tokens=generation_max_new_tokens,
        )
        try:
            start_index = ladder.index(int(initial_size))
        except ValueError:
            return (int(initial_size),) + ladder
        return ladder[start_index:]

    def _run_with_inference_batch_backoff(
        self,
        *,
        sample_count: int,
        input_max_length: int,
        generation_max_new_tokens: int | None,
        run_once,
    ) -> list[str]:
        cache_key = self._inference_batch_cache_key(
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
        )
        last_exc: Exception | None = None
        attempted_effective_sizes: set[int] = set()
        for batch_size in self._candidate_inference_batch_sizes(
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
        ):
            effective_batch_size = max(1, min(int(sample_count), int(batch_size)))
            if effective_batch_size in attempted_effective_sizes:
                continue
            attempted_effective_sizes.add(effective_batch_size)
            try:
                result = run_once(int(effective_batch_size))
            except Exception as exc:
                if not is_retryable_inference_batch_error(exc):
                    raise
                last_exc = exc
                continue
            self._inference_batch_cache[cache_key] = int(effective_batch_size)
            return result

        message = (
            f"Unable to find a feasible inference batch size for model {self.model_name!r} "
            f"after retrying the family ladder for {getattr(self, 'family', None)!r}."
        )
        raise RuntimeError(message) from last_exc


class SequenceClassifierFineTunerBase(FineTuneBase):
    """Shared implementation for encoder sequence-classification fine-tuners."""

    _partial_head_keywords: tuple[str, ...] = (
        "classifier",
        "classification_head",
        "pre_classifier",
        "score",
    )

    def __init__(self, *, seed: int) -> None:
        super().__init__(seed=seed)
        self._label2id: dict[str, int] | None = None
        self._id2label: dict[int, str] | None = None

    def reset(self) -> None:
        super().reset()
        self._label2id = None
        self._id2label = None

    def _ensure_model(self, *, num_labels: int | None = None) -> None:
        if (
            self._tokenizer is not None
            and self._model is not None
            and self._device is not None
        ):
            if (
                num_labels is not None
                and hasattr(self._model, "config")
                and getattr(self._model.config, "num_labels", None) != num_labels
            ):
                self._tokenizer = None
                self._model = None
                self._device = None
            else:
                return
        if (
            self._tokenizer is not None
            and self._model is not None
            and self._device is not None
        ):
            return

        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self._device = resolved_model_device()
        validate_resource_mode(
            resource_mode=getattr(self, "resource_mode", "fp32"),
            family="encoder-classifier",
            device=self._device,
        )
        set_seed(self._runtime_seed())
        self._tokenizer = from_pretrained_with_cache_fallback(
            AutoTokenizer.from_pretrained,
            self.model_name,
            use_fast=True,
            trust_remote_code=True,
        )
        config = from_pretrained_with_cache_fallback(
            AutoConfig.from_pretrained,
            self.model_name,
            trust_remote_code=True,
        )
        load_kwargs = resource_mode_load_kwargs(
            resource_mode=getattr(self, "resource_mode", "fp32"),
            device=self._device,
        )
        resolved_num_labels = 2 if num_labels is None else max(2, int(num_labels))
        if hasattr(config, "num_labels"):
            config.num_labels = resolved_num_labels
        if self._label2id is not None:
            config.label2id = dict(self._label2id)
        if self._id2label is not None:
            config.id2label = dict(self._id2label)
        sanitize_sequence_classifier_config(config)
        self._model = from_pretrained_with_cache_fallback(
            AutoModelForSequenceClassification.from_pretrained,
            self.model_name,
            config=config,
            ignore_mismatched_sizes=True,
            trust_remote_code=True,
            **load_kwargs,
        )
        if hasattr(self._model, "config"):
            if self._label2id is not None:
                self._model.config.label2id = dict(self._label2id)
            if self._id2label is not None:
                self._model.config.id2label = dict(self._id2label)
        move_model_to_device(
            self._model,
            self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )
        self._model.train()

    def _ensure_label_mapping(self, labels: list[str]) -> None:
        if self._label2id is not None and self._id2label is not None:
            return

        unique = sorted(set(labels))
        if len(unique) < 2:
            unique = unique + ["__other__"]
        self._label2id = {label: i for i, label in enumerate(unique)}
        self._id2label = {i: label for label, i in self._label2id.items()}

        if self._model is not None and hasattr(self._model, "config"):
            self._model.config.label2id = dict(self._label2id)
            self._model.config.id2label = dict(self._id2label)

            num_labels = len(self._label2id)
            if getattr(self._model.config, "num_labels", None) != num_labels:
                self._model.config.num_labels = num_labels

    def _apply_strategy(self) -> None:
        return None

    def _fit(self, X: list[str], y: list[str], cfg: TrainConfig) -> None:
        runtime_seed = self._runtime_seed()
        set_seed(runtime_seed)
        self._ensure_label_mapping(y)
        assert self._label2id is not None
        self._ensure_model(num_labels=len(self._label2id))
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        self._apply_strategy()

        samples = prepare_sequence_classifier_samples(
            self._tokenizer,
            X,
            y,
            max_length=cfg.input_max_length,
            label2id=self._label2id,
        )
        pad_to_multiple_of = resolved_pad_to_multiple_of(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )
        batch_size = max(1, cfg.train_batch_size)
        accumulation_steps = max(1, cfg.gradient_accumulation_steps)
        # Each optimizer step covers `accumulation_steps` consecutive sampled
        # batches. How a step's samples are split into forward passes is only an
        # execution detail: the gradient is always the mean over the whole step.
        epoch_steps = [
            optimizer_step_indices(
                epoch_batch_indices(
                    samples,
                    batch_size=batch_size,
                    seed=runtime_seed,
                    epoch=epoch,
                ),
                accumulation_steps=accumulation_steps,
            )
            for epoch in range(cfg.epochs)
        ]
        total_steps = max(1, sum(len(steps) for steps in epoch_steps))
        optimizer = training_optimizer(self._model, cfg)
        scheduler = training_scheduler(optimizer, cfg, total_steps=total_steps)
        scaler = grad_scaler_for_resource_mode(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )

        self._model.train()
        optimizer.zero_grad(set_to_none=True)
        collate = make_sequence_classifier_collator(
            self._tokenizer,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        # Rows are padded per pass to the longest row in it, so the longest truncated
        # row bounds every pass's width.
        longest_row = max(
            (int(sample.sequence_length) for sample in samples), default=1
        )
        if pad_to_multiple_of:
            longest_row = -(-longest_row // pad_to_multiple_of) * pad_to_multiple_of
        microbatch_size = initial_train_microbatch_size(
            effective_batch_size=batch_size * accumulation_steps,
            longest_row_tokens=longest_row,
            min_rows=batch_size,
        )
        for steps in epoch_steps:
            for step_indices in steps:
                # Longest rows first so each forward pass pads as little as possible.
                step_samples = sorted(
                    (samples[index] for index in step_indices),
                    key=lambda sample: int(sample.sequence_length),
                    reverse=True,
                )
                microbatch_size = self._backward_step_with_oom_backoff(
                    step_samples,
                    microbatch_size=microbatch_size,
                    collate=collate,
                    optimizer=optimizer,
                    scaler=scaler,
                )
                optimizer_step(optimizer=optimizer, scheduler=scheduler, scaler=scaler)

    def _backward_step_with_oom_backoff(
        self,
        step_samples: list[SequenceClassifierSample],
        *,
        microbatch_size: int,
        collate,
        optimizer,
        scaler,
    ) -> int:
        """Accumulate one step's gradients, halving the forward-pass size on CUDA OOM.

        Returns the micro-batch size that fit, so later steps start from it.
        """

        import torch

        while True:
            try:
                self._backward_step(
                    step_samples,
                    microbatch_size=microbatch_size,
                    collate=collate,
                    scaler=scaler,
                )
                return microbatch_size
            except Exception as exc:
                if microbatch_size == 1 or not is_retryable_inference_batch_error(exc):
                    raise
            # Outside the handler, so the failed pass's tensors are already released.
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            microbatch_size //= 2

    def _backward_step(
        self,
        step_samples: list[SequenceClassifierSample],
        *,
        microbatch_size: int,
        collate,
        scaler,
    ) -> None:
        assert self._model is not None
        for start, end in batch_indices(len(step_samples), microbatch_size):
            batch = move_batch_to_device(collate(step_samples[start:end]), self._device)
            with autocast_context(
                device=self._device,
                resource_mode=getattr(self, "resource_mode", "fp32"),
            ):
                loss = self._model(**batch).loss
            # The model's loss is a per-sample mean; weighting each pass by its
            # share of the step makes the summed gradient the mean over the step.
            loss = loss * ((end - start) / len(step_samples))
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()

    def _predict(self, X: list[str], *, input_max_length: int) -> list[str]:
        import torch

        num_labels = len(self._label2id) if self._label2id is not None else None
        self._ensure_model(num_labels=num_labels)
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None
        validate_resolved_lengths_against_context_window(
            model_name=self.model_name,
            context_window=getattr(self, "context_window", None),
            input_length_level=getattr(self.base_model, "input_length_level", "50%"),
            input_max_length=input_max_length,
        )

        self._model.eval()
        id2label = self._id2label
        pad_to_multiple_of = resolved_pad_to_multiple_of(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )

        def _run_once(predict_batch_size: int) -> list[str]:
            preds: list[str] = []
            for start, end in batch_indices(len(X), predict_batch_size):
                enc = pad_tokenize(
                    self._tokenizer,
                    X[start:end],
                    max_length=input_max_length,
                    pad_to_multiple_of=pad_to_multiple_of,
                )
                enc = {
                    k: v.to(
                        self._device,
                        non_blocking=getattr(self._device, "type", None) == "cuda",
                    )
                    for k, v in enc.items()
                }
                with torch.inference_mode():
                    logits = self._model(**enc).logits
                    idx = torch.argmax(logits, dim=-1).detach().cpu().tolist()
                for i in idx:
                    if id2label is not None:
                        preds.append(str(id2label.get(int(i), str(i))))
                    else:
                        preds.append(str(i))
            return preds

        return self._run_with_inference_batch_backoff(
            sample_count=len(X),
            input_max_length=input_max_length,
            generation_max_new_tokens=None,
            run_once=_run_once,
        )


class CausalLMFineTunerBase(FineTuneBase):
    """Shared implementation for decoder-only generative fine-tuners."""

    hf_task = "text-generation"
    _partial_head_keywords: tuple[str, ...] = (
        "lm_head",
        "embed_out",
        "output_layer",
        "final_logits_bias",
        "score",
    )

    def _ensure_model(self) -> None:
        if (
            self._tokenizer is not None
            and self._model is not None
            and self._device is not None
        ):
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_seed(self._runtime_seed())
        self._device = resolved_model_device()
        validate_resource_mode(
            resource_mode=getattr(self, "resource_mode", "fp32"),
            family="decoder-generation",
            device=self._device,
        )
        self._tokenizer = from_pretrained_with_cache_fallback(
            AutoTokenizer.from_pretrained,
            self.model_name,
            use_fast=True,
            trust_remote_code=True,
        )
        load_kwargs = resource_mode_load_kwargs(
            resource_mode=getattr(self, "resource_mode", "fp32"),
            device=self._device,
        )
        self._model = from_pretrained_with_cache_fallback(
            AutoModelForCausalLM.from_pretrained,
            self.model_name,
            trust_remote_code=True,
            **load_kwargs,
        )
        move_model_to_device(
            self._model,
            self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )
        ensure_padding_token(self._tokenizer, self._model)

    def _apply_strategy(self) -> None:
        return None

    def _fit(self, X: list[str], y: list[str], cfg: TrainConfig) -> None:
        from torch.utils.data import DataLoader

        runtime_seed = self._runtime_seed()
        X, y = sample_training_pairs_by_divisor(
            X,
            y,
            train_dataset_size_divisor=cfg.train_dataset_size_divisor,
            seed=runtime_seed,
        )
        set_seed(runtime_seed)
        self._ensure_model()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None
        validate_resolved_lengths_against_context_window(
            model_name=self.model_name,
            context_window=getattr(self, "context_window", None),
            input_length_level=getattr(self.base_model, "input_length_level", "50%"),
            input_max_length=cfg.input_max_length,
            output_length_level=getattr(self.base_model, "output_length_level", None),
            generation_max_new_tokens=None,
        )

        self._apply_strategy()

        samples = prepare_causal_lm_samples(
            self._tokenizer,
            X,
            y,
            max_length=cfg.input_max_length,
        )
        pad_to_multiple_of = resolved_pad_to_multiple_of(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )
        batch_size = max(1, cfg.train_batch_size)
        total_batches = max(1, (len(samples) + batch_size - 1) // batch_size)
        total_steps = max(
            1,
            (total_batches * max(1, cfg.epochs) + cfg.gradient_accumulation_steps - 1)
            // cfg.gradient_accumulation_steps,
        )
        optimizer = training_optimizer(self._model, cfg)
        scheduler = training_scheduler(optimizer, cfg, total_steps=total_steps)
        scaler = grad_scaler_for_resource_mode(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )

        self._model.train()
        optimizer.zero_grad(set_to_none=True)
        collate = make_causal_lm_collator(
            self._tokenizer,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        loader_kwargs = training_loader_kwargs(self._device)
        for epoch in range(cfg.epochs):
            batch_sampler = epoch_batch_indices(
                samples,
                batch_size=batch_size,
                seed=runtime_seed,
                epoch=epoch,
            )
            loader = DataLoader(
                samples,
                batch_sampler=batch_sampler,
                collate_fn=collate,
                **loader_kwargs,
            )
            epoch_total_batches = max(1, len(batch_sampler))
            for batch_index, batch in enumerate(loader, start=1):
                batch = move_batch_to_device(batch, self._device)

                with autocast_context(
                    device=self._device,
                    resource_mode=getattr(self, "resource_mode", "fp32"),
                ):
                    out = self._model(**batch)
                    loss = out.loss
                loss = loss / cfg.gradient_accumulation_steps
                should_step = (
                    batch_index % cfg.gradient_accumulation_steps == 0
                    or batch_index == epoch_total_batches
                )
                backward_and_maybe_step(
                    loss=loss,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    should_step=should_step,
                )

    def _generate(
        self,
        X: list[str],
        *,
        input_max_length: int,
        generation_max_new_tokens: int,
        generation_temperature: float,
        generation_do_sample: bool,
    ) -> list[str]:
        import torch

        set_seed(self._runtime_seed())
        self._ensure_model()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None
        validate_resolved_lengths_against_context_window(
            model_name=self.model_name,
            context_window=getattr(self, "context_window", None),
            input_length_level=getattr(self.base_model, "input_length_level", "50%"),
            input_max_length=input_max_length,
            output_length_level=getattr(self.base_model, "output_length_level", None),
            generation_max_new_tokens=generation_max_new_tokens,
        )

        self._model.eval()
        pad_to_multiple_of = resolved_pad_to_multiple_of(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )

        def _run_once(predict_batch_size: int) -> list[str]:
            outputs: list[str] = []
            for start, end in batch_indices(len(X), predict_batch_size):
                batch = X[start:end]
                with temporary_padding_side(self._tokenizer, "left"):
                    enc = pad_tokenize(
                        self._tokenizer,
                        batch,
                        max_length=input_max_length,
                        pad_to_multiple_of=pad_to_multiple_of,
                    )
                enc = {
                    key: value.to(
                        self._device,
                        non_blocking=getattr(self._device, "type", None) == "cuda",
                    )
                    for key, value in enc.items()
                }
                with torch.inference_mode():
                    generation_kwargs = {
                        "input_ids": enc.get("input_ids"),
                        "attention_mask": enc.get("attention_mask"),
                        "max_new_tokens": int(generation_max_new_tokens),
                        "pad_token_id": getattr(self._tokenizer, "pad_token_id", None),
                        "eos_token_id": getattr(self._tokenizer, "eos_token_id", None),
                    }
                    if generation_do_sample:
                        generation_kwargs["do_sample"] = True
                        generation_kwargs["temperature"] = float(generation_temperature)
                    out_ids = self._model.generate(**generation_kwargs)

                prompt_width = int(enc["input_ids"].shape[1])
                for row_index in range(int(out_ids.shape[0])):
                    generated_ids = out_ids[row_index, prompt_width:]
                    decoded = self._tokenizer.decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )
                    outputs.append(str(decoded))
            return outputs

        return self._run_with_inference_batch_backoff(
            sample_count=len(X),
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
            run_once=_run_once,
        )


class Seq2SeqFineTunerBase(FineTuneBase):
    """Shared implementation for encoder-decoder generative fine-tuners."""

    hf_task = "text2text-generation"
    _partial_head_keywords: tuple[str, ...] = (
        "lm_head",
        "output_layer",
        "final_logits_bias",
        "score",
    )

    def _ensure_model(self) -> None:
        if (
            self._tokenizer is not None
            and self._model is not None
            and self._device is not None
        ):
            return

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        set_seed(self._runtime_seed())
        self._device = resolved_model_device()
        validate_resource_mode(
            resource_mode=getattr(self, "resource_mode", "fp32"),
            family="encoder-decoder-generation",
            device=self._device,
        )
        self._tokenizer = from_pretrained_with_cache_fallback(
            AutoTokenizer.from_pretrained,
            self.model_name,
            use_fast=True,
            trust_remote_code=True,
        )
        load_kwargs = resource_mode_load_kwargs(
            resource_mode=getattr(self, "resource_mode", "fp32"),
            device=self._device,
        )
        self._model = from_pretrained_with_cache_fallback(
            AutoModelForSeq2SeqLM.from_pretrained,
            self.model_name,
            trust_remote_code=True,
            **load_kwargs,
        )
        move_model_to_device(
            self._model,
            self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )
        ensure_padding_token(self._tokenizer, self._model)

    def _apply_strategy(self) -> None:
        return None

    def _fit(self, X: list[str], y: list[str], cfg: TrainConfig) -> None:
        from torch.utils.data import DataLoader

        runtime_seed = self._runtime_seed()
        X, y = sample_training_pairs_by_divisor(
            X,
            y,
            train_dataset_size_divisor=cfg.train_dataset_size_divisor,
            seed=runtime_seed,
        )
        set_seed(runtime_seed)
        self._ensure_model()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None
        validate_resolved_lengths_against_context_window(
            model_name=self.model_name,
            context_window=getattr(self, "context_window", None),
            input_length_level=getattr(self.base_model, "input_length_level", "50%"),
            input_max_length=cfg.input_max_length,
            output_length_level=getattr(self.base_model, "output_length_level", None),
            target_max_length=cfg.target_max_length,
        )

        self._apply_strategy()

        target_max_length = (
            cfg.target_max_length
            if cfg.target_max_length is not None
            else cfg.input_max_length
        )
        samples = prepare_seq2seq_samples(
            self._tokenizer,
            X,
            y,
            input_max_length=cfg.input_max_length,
            target_max_length=target_max_length,
        )
        pad_to_multiple_of = resolved_pad_to_multiple_of(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )
        batch_size = max(1, cfg.train_batch_size)
        total_batches = max(1, (len(samples) + batch_size - 1) // batch_size)
        total_steps = max(
            1,
            (total_batches * max(1, cfg.epochs) + cfg.gradient_accumulation_steps - 1)
            // cfg.gradient_accumulation_steps,
        )
        optimizer = training_optimizer(self._model, cfg)
        scheduler = training_scheduler(optimizer, cfg, total_steps=total_steps)
        scaler = grad_scaler_for_resource_mode(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )

        self._model.train()
        optimizer.zero_grad(set_to_none=True)
        collate = make_seq2seq_collator(
            self._tokenizer,
            self._model,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        loader_kwargs = training_loader_kwargs(self._device)
        for epoch in range(cfg.epochs):
            batch_sampler = epoch_batch_indices(
                samples,
                batch_size=batch_size,
                seed=runtime_seed,
                epoch=epoch,
            )
            loader = DataLoader(
                samples,
                batch_sampler=batch_sampler,
                collate_fn=collate,
                **loader_kwargs,
            )
            epoch_total_batches = max(1, len(batch_sampler))
            for batch_index, batch in enumerate(loader, start=1):
                batch = move_batch_to_device(batch, self._device)

                with autocast_context(
                    device=self._device,
                    resource_mode=getattr(self, "resource_mode", "fp32"),
                ):
                    out = self._model(**batch)
                    loss = out.loss
                loss = loss / cfg.gradient_accumulation_steps
                should_step = (
                    batch_index % cfg.gradient_accumulation_steps == 0
                    or batch_index == epoch_total_batches
                )
                backward_and_maybe_step(
                    loss=loss,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    should_step=should_step,
                )

    def _generate(
        self,
        X: list[str],
        *,
        input_max_length: int,
        generation_max_new_tokens: int,
        generation_temperature: float,
        generation_do_sample: bool,
    ) -> list[str]:
        import torch

        set_seed(self._runtime_seed())
        self._ensure_model()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None
        validate_resolved_lengths_against_context_window(
            model_name=self.model_name,
            context_window=getattr(self, "context_window", None),
            input_length_level=getattr(self.base_model, "input_length_level", "50%"),
            input_max_length=input_max_length,
            output_length_level=getattr(self.base_model, "output_length_level", None),
            generation_max_new_tokens=generation_max_new_tokens,
        )

        self._model.eval()
        pad_to_multiple_of = resolved_pad_to_multiple_of(
            device=self._device,
            resource_mode=getattr(self, "resource_mode", "fp32"),
        )

        def _run_once(predict_batch_size: int) -> list[str]:
            outputs: list[str] = []
            for start, end in batch_indices(len(X), predict_batch_size):
                batch = X[start:end]
                enc = pad_tokenize(
                    self._tokenizer,
                    batch,
                    max_length=input_max_length,
                    pad_to_multiple_of=pad_to_multiple_of,
                )
                enc = {
                    k: v.to(
                        self._device,
                        non_blocking=getattr(self._device, "type", None) == "cuda",
                    )
                    for k, v in enc.items()
                }
                with torch.inference_mode():
                    generation_kwargs = {
                        "input_ids": enc.get("input_ids"),
                        "attention_mask": enc.get("attention_mask"),
                        "max_new_tokens": int(generation_max_new_tokens),
                        "pad_token_id": getattr(self._tokenizer, "pad_token_id", None),
                        "eos_token_id": getattr(self._tokenizer, "eos_token_id", None),
                    }
                    if generation_do_sample:
                        generation_kwargs["do_sample"] = True
                        generation_kwargs["temperature"] = float(generation_temperature)
                    out_ids = self._model.generate(**generation_kwargs)
                decoded = self._tokenizer.batch_decode(
                    out_ids,
                    skip_special_tokens=True,
                )
                outputs.extend([str(value) for value in decoded])
            return outputs

        return self._run_with_inference_batch_backoff(
            sample_count=len(X),
            input_max_length=input_max_length,
            generation_max_new_tokens=generation_max_new_tokens,
            run_once=_run_once,
        )
