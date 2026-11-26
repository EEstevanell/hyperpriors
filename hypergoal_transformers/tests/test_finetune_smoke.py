from __future__ import annotations

import os

import pytest

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _offline() -> bool:
    return bool(
        os.environ.get("HF_HUB_OFFLINE")
        or os.environ.get("TRANSFORMERS_OFFLINE")
        or os.environ.get("HUGGINGFACE_HUB_OFFLINE")
    )


@pytest.fixture(autouse=True)
def _hf_temp_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
):
    root = tmp_path_factory.mktemp("hypergoal_hf_cache")
    hub = root / "hub"
    transformers_cache = root / "transformers"
    hub.mkdir(parents=True, exist_ok=True)
    transformers_cache.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HF_HOME", str(root))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(transformers_cache))
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")


@pytest.mark.finetune_smoke
def test_finetune_text_classification_smoke_cpu() -> None:
    if _offline():
        pytest.skip("offline HF mode")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    algo = HFTextClassifierFineTuneFull(
        base_model=DistilBertBaseUncased(
            train_batch_size_level=4,
            input_length_level=64,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    X = ["good", "bad"]
    y = ["POS", "NEG"]

    algo.reset()
    algo.train()
    preds_train = algo.run(X, y)
    assert len(preds_train) == 2

    algo.eval()
    preds_eval = algo.run(X, y)
    assert len(preds_eval) == 2
    assert algo._model is not None
    assert getattr(algo._model.config, "num_labels", None) == 2


@pytest.mark.finetune_smoke
def test_finetune_text_classification_multiclass_smoke_cpu() -> None:
    if _offline():
        pytest.skip("offline HF mode")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    algo = HFTextClassifierFineTuneFull(
        base_model=DistilBertBaseUncased(
            train_batch_size_level=4,
            input_length_level=64,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    X = ["alpha", "beta", "gamma"]
    y = ["label_a", "label_b", "label_c"]

    algo.reset()
    algo.train()
    preds_train = algo.run(X, y)
    assert len(preds_train) == 3
    assert algo._model is not None
    assert getattr(algo._model.config, "num_labels", None) == 3

    algo.eval()
    preds_eval = algo.run(X, y)
    assert len(preds_eval) == 3


@pytest.mark.finetune_smoke
def test_finetune_text_classification_lora_smoke_cpu() -> None:
    if _offline():
        pytest.skip("offline HF mode")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneLoRA

    algo = HFTextClassifierFineTuneLoRA(
        base_model=DistilBertBaseUncased(
            train_batch_size_level=4,
            input_length_level=64,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    X = ["good", "bad"]
    y = ["POS", "NEG"]

    algo.reset()
    algo.train()
    preds_train = algo.run(X, y)
    assert len(preds_train) == 2
    assert algo._model is not None
    assert algo._model.__class__.__name__ == "PeftModelForSequenceClassification"

    algo.eval()
    preds_eval = algo.run(X, y)
    assert len(preds_eval) == 2


@pytest.mark.finetune_smoke
def test_classifier_tokenizer_prefers_fast_variant_when_available() -> None:
    if _offline():
        pytest.skip("offline HF mode")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    algo = HFTextClassifierFineTuneFull(
        base_model=DistilBertBaseUncased(
            train_batch_size_level=4,
            input_length_level=64,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )

    algo._ensure_label_mapping(["POS", "NEG"])
    algo._ensure_model(num_labels=2)

    assert algo._tokenizer is not None
    assert getattr(algo._tokenizer, "is_fast", False) is True


@pytest.mark.finetune_smoke
def test_finetune_causal_lm_smoke_cpu() -> None:
    if _offline():
        pytest.skip("offline HF mode")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull

    algo = HFTextGeneratorFineTuneFull(
        base_model=SshleiferTinyGpt2(
            train_batch_size_level=4,
            input_length_level=128,
            output_length_level=16,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    X = ["Q: 1+1=", "Q: what is the capital of France?"]
    y = [" 2", " Paris"]

    algo.reset()
    algo.train()
    _ = algo.run(X, y)

    algo.eval()
    out = algo.run(["Q: 2+2=", "Q: opposite of hot?"], [" 4", " cold"])
    assert len(out) == 2
    assert isinstance(out[0], str)
    assert isinstance(out[1], str)


@pytest.mark.finetune_smoke
def test_finetune_seq2seq_smoke_cpu() -> None:
    if _offline():
        pytest.skip("offline HF mode")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.text_generation_conditional import (
        HfInternalTestingTinyRandomT5ForConditionalGeneration,
    )
    from hypergoal_transformers.finetune.seq2seq import (
        HFTextGeneratorConditionalFineTuneFull,
    )

    algo = HFTextGeneratorConditionalFineTuneFull(
        base_model=HfInternalTestingTinyRandomT5ForConditionalGeneration(
            train_batch_size_level=2,
            input_length_level=64,
            output_length_level=16,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    X = ["translate English to French: hello"]
    y = ["bonjour"]

    algo.reset()
    algo.train()
    _ = algo.run(X, y)

    algo.eval()
    out = algo.run(["translate English to French: world"], ["monde"])
    assert len(out) == 1
    assert isinstance(out[0], str)


def test_causal_lm_generation_uses_per_row_prompt_lengths() -> None:
    torch = pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 99
        padding_side = "right"

        def __init__(self) -> None:
            self.seen_padding_sides: list[str] = []

        def __call__(
            self,
            texts: list[str],
            *,
            padding: bool,
            truncation: bool,
            max_length: int,
            return_tensors: str,
        ):
            _ = (padding, truncation, max_length, return_tensors)
            self.seen_padding_sides.append(self.padding_side)
            token_rows: list[list[int]] = []
            for text in texts:
                prompt_len = len(text.split())
                token_rows.append([10 + i for i in range(prompt_len)])
            padded_width = max(len(row) for row in token_rows) + 2
            rows = []
            masks = []
            for row in token_rows:
                pad_width = padded_width - len(row)
                if self.padding_side == "left":
                    rows.append(([0] * pad_width) + row)
                    masks.append(([0] * pad_width) + ([1] * len(row)))
                else:
                    rows.append(row + [0] * pad_width)
                    masks.append([1] * len(row) + [0] * pad_width)
            return {
                "input_ids": torch.tensor(rows, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

        def decode(self, token_ids, *, skip_special_tokens: bool):
            _ = skip_special_tokens
            values = token_ids.detach().cpu().tolist()
            return "|".join(str(value) for value in values)

    class _FakeModel:
        def eval(self) -> None:
            return None

        def generate(
            self,
            *,
            input_ids,
            attention_mask,
            max_new_tokens: int,
            pad_token_id: int | None,
            eos_token_id: int | None,
        ):
            _ = (max_new_tokens, pad_token_id, eos_token_id)
            return torch.tensor(
                [
                    [0, 0, 0, 10, 11, 201, 202],
                    [0, 0, 10, 11, 12, 301, 302],
                ],
                dtype=torch.long,
            )

    algo = HFTextGeneratorFineTuneFull(
        base_model=SshleiferTinyGpt2(
            train_batch_size_level=4,
            input_length_level=128,
            output_length_level=16,
        ),
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    tokenizer = _FakeTokenizer()
    algo._tokenizer = tokenizer
    algo._model = _FakeModel()
    algo._device = torch.device("cpu")

    outputs = algo._generate(
        ["short prompt", "a much longer"],
        input_max_length=16,
        generation_max_new_tokens=2,
        generation_temperature=1.0,
        generation_do_sample=False,
    )

    assert outputs == ["201|202", "301|302"]
    assert tokenizer.seen_padding_sides == ["left"]
    assert tokenizer.padding_side == "right"


def test_partial_unfreeze_only_enables_last_layers_and_output_head() -> None:
    pytest.importorskip("torch")
    import torch.nn as nn

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        BertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import (
        HFTextClassifierFineTunePartial,
    )

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList(
                [
                    nn.ModuleDict({"dense": nn.Linear(2, 2)}),
                    nn.ModuleDict({"dense": nn.Linear(2, 2)}),
                    nn.ModuleDict({"dense": nn.Linear(2, 2)}),
                ]
            )
            self.q_proj = nn.Linear(2, 2)
            self.classifier = nn.Linear(2, 2)

    algo = HFTextClassifierFineTunePartial(
        base_model=BertBaseUncased(
            train_batch_size_level=4,
            input_length_level=64,
        ),
        unfreeze_depth_level="xs",
        epochs=1,
        learning_rate=5e-5,
        seed=0,
    )
    algo._model = _DummyModel()
    algo._set_partial_trainable_layers()

    trainable = {
        name for name, param in algo._model.named_parameters() if param.requires_grad
    }

    assert "classifier.weight" in trainable
    assert "classifier.bias" in trainable
    assert "encoder.layer.2.dense.weight" in trainable
    assert "encoder.layer.2.dense.bias" in trainable
    assert "encoder.layer.1.dense.weight" not in trainable
    assert "q_proj.weight" not in trainable


def test_runtime_seed_prefers_system_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull
    from hypergoal_transformers.finetune.strategies import resolved_runtime_seed

    monkeypatch.setenv("HYPERGOAL_SEED", "1234")

    algo = HFTextClassifierFineTuneFull(seed=7)

    assert algo._runtime_seed() == 1234
    assert resolved_runtime_seed(7) == 1234


def test_runtime_seed_falls_back_to_constructor_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull

    monkeypatch.delenv("HYPERGOAL_SEED", raising=False)

    algo = HFTextGeneratorFineTuneFull(seed=19)

    assert algo._runtime_seed() == 19


def test_runtime_seed_rejects_invalid_env_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull

    monkeypatch.setenv("HYPERGOAL_SEED", "not-an-int")

    algo = HFTextGeneratorFineTuneFull(seed=5)

    with pytest.raises(ValueError, match="Invalid HYPERGOAL_SEED"):
        algo._runtime_seed()


def test_precision_policy_uses_cuda_grad_scaler_only_without_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.strategies import (
        precision_policy_for_resource_mode,
    )

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False, raising=False)

    policy = precision_policy_for_resource_mode(
        resource_mode="fp16",
        device=torch.device("cuda"),
    )

    assert policy.autocast_device_type == "cuda"
    assert policy.autocast_dtype == torch.float16
    assert policy.use_grad_scaler is True


def test_precision_policy_prefers_cuda_bf16_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.strategies import (
        precision_policy_for_resource_mode,
    )

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True, raising=False)

    policy = precision_policy_for_resource_mode(
        resource_mode="bf16",
        device=torch.device("cuda"),
    )

    assert policy.autocast_device_type == "cuda"
    assert policy.autocast_dtype == torch.bfloat16
    assert policy.use_grad_scaler is False


def test_classifier_quantized_resource_modes_are_not_supported() -> None:
    pytest.importorskip("torch")
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.strategies import validate_resource_mode

    import torch

    with pytest.raises(
        ValueError,
        match="quantized execution is not supported for family 'encoder-classifier'",
    ):
        validate_resource_mode(
            resource_mode="int8",
            family="encoder-classifier",
            device=torch.device("cpu"),
        )


def test_generation_target_canonicalization_uses_first_reference() -> None:
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.training_data import (
        canonicalize_generation_targets,
    )

    targets = [
        ("first answer", "second answer"),
        "plain answer",
    ]

    assert canonicalize_generation_targets(targets) == [
        "first answer",
        "plain answer",
    ]


def test_generation_target_canonicalization_rejects_empty_reference_sets() -> None:
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.training_data import (
        canonicalize_generation_targets,
    )

    with pytest.raises(ValueError, match="empty reference set"):
        canonicalize_generation_targets([()])
