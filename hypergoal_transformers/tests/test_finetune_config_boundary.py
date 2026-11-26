from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_generated_text_generator_wrapper_exposes_model_owned_levels() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )

    wrapper = SshleiferTinyGpt2()

    assert wrapper.wrapper_origin == "generated"
    assert wrapper.model_name == "sshleifer/tiny-gpt2"
    assert wrapper.name == "sshleifer/tiny-gpt2"
    assert wrapper.family == "decoder-generation"
    assert wrapper.train_batch_size_level == 8
    assert wrapper.input_length_level == 512
    assert wrapper.output_length_level == 64
    assert not hasattr(wrapper, "batch_size")
    assert not hasattr(wrapper, "max_length")
    assert not hasattr(wrapper, "max_new_tokens")
    assert not hasattr(wrapper, "temperature")
    assert not hasattr(wrapper, "truncation")
    assert not hasattr(wrapper, "do_sample")


def test_causal_lm_finetune_uses_model_owned_resource_levels() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull

    base_model = SshleiferTinyGpt2(
        train_batch_size_level=4,
        input_length_level=128,
        output_length_level=32,
    )
    algo = HFTextGeneratorFineTuneFull(
        base_model=base_model,
        generation_temperature=0.7,
        generation_do_sample=True,
    )

    assert algo.base_model is base_model
    assert base_model.train_batch_size_level == 4
    assert base_model.input_length_level == 128
    assert base_model.output_length_level == 32
    assert algo.generation_temperature == 0.7
    assert algo.generation_do_sample is True
    assert not hasattr(algo, "train_batch_size")
    assert not hasattr(algo, "predict_batch_size")
    assert not hasattr(algo, "input_max_length")
    assert not hasattr(algo, "generation_max_new_tokens")


def test_classifier_finetune_requires_generated_wrapper_marker() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    class _BadBaseModel:
        model_name = "broken"

    with pytest.raises(TypeError, match="generated transformers wrapper"):
        HFTextClassifierFineTuneFull(base_model=_BadBaseModel())


def test_classifier_finetune_rejects_wrong_model_family() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    with pytest.raises(
        ValueError,
        match="expected family 'encoder-embedding'",
    ):
        HFTextClassifierFineTuneFull(
            base_model=SshleiferTinyGpt2(),
        )


def test_classifier_finetune_rejects_generated_wrapper_missing_metadata() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    class _MissingMetadataBaseModel:
        wrapper_origin = "generated"
        model_name = "fake-encoder"
        family = "encoder-embedding"

    with pytest.raises(
        TypeError,
        match="parameter_count",
    ):
        HFTextClassifierFineTuneFull(base_model=_MissingMetadataBaseModel())


def test_base_model_metadata_rejects_missing_parameter_count_before_training() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from hypergoal_transformers.finetune.training_data import (
        validate_base_model_metadata,
    )

    class _InvalidParameterCountBaseModel:
        wrapper_origin = "generated"
        model_name = "fake-decoder"
        family = "decoder-generation"
        parameter_count = None
        context_window = 128
        resource_modes_supported = ("fp32",)
        train_batch_size_level = 2
        input_length_level = 64
        output_length_level = 16

    with pytest.raises(TypeError, match="positive integer `parameter_count`"):
        validate_base_model_metadata(
            _InvalidParameterCountBaseModel(),
            expected_family="decoder-generation",
        )


def test_classifier_finetune_accepts_generated_wrapper_with_level_surface() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    base_model = DistilBertBaseUncased(
        train_batch_size_level=4,
        input_length_level=64,
    )
    algo = HFTextClassifierFineTuneFull(base_model=base_model)

    assert algo.base_model is base_model
    assert algo.model_name == "distilbert-base-uncased"
    assert base_model.train_batch_size_level == 4
    assert base_model.input_length_level == 64
    assert not hasattr(algo, "train_batch_size")
    assert not hasattr(algo, "predict_batch_size")
    assert not hasattr(algo, "input_max_length")
    assert not hasattr(base_model, "batch_size")
    assert not hasattr(base_model, "max_length")


def test_classifier_loader_sanitizes_none_classifier_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers
    import hypergoal_transformers.finetune.base as finetune_base

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    class _FakeTokenizer:
        is_fast = True

    class _FakeConfig:
        def __init__(self) -> None:
            self.classifier_dropout = None
            self.embd_pdrop = 0.0
            self.num_labels = None
            self.label2id: dict[str, int] = {}
            self.id2label: dict[int, str] = {}

    class _FakeModel:
        def __init__(self, config: _FakeConfig) -> None:
            self.config = config

        def train(self) -> None:
            return None

    captured: dict[str, object] = {}

    def _fake_loader(factory, *args, **kwargs):
        qualname = getattr(factory, "__qualname__", "")
        if qualname == "AutoTokenizer.from_pretrained":
            return _FakeTokenizer()
        if qualname == "AutoConfig.from_pretrained":
            return _FakeConfig()
        if qualname.endswith("from_pretrained") and "AutoModel" in repr(factory):
            config = kwargs["config"]
            captured["classifier_dropout"] = getattr(config, "classifier_dropout", None)
            return _FakeModel(config)
        raise AssertionError(f"Unexpected loader factory: {qualname}")

    monkeypatch.setattr(
        finetune_base,
        "from_pretrained_with_cache_fallback",
        _fake_loader,
    )
    monkeypatch.setattr(
        finetune_base,
        "resolved_model_device",
        lambda: SimpleNamespace(type="cpu", index=None),
    )
    monkeypatch.setattr(finetune_base, "validate_resource_mode", lambda **_: None)
    monkeypatch.setattr(finetune_base, "set_seed", lambda *_: None)
    monkeypatch.setattr(finetune_base, "resource_mode_load_kwargs", lambda **_: {})
    monkeypatch.setattr(finetune_base, "move_model_to_device", lambda *_, **__: None)

    algo = HFTextClassifierFineTuneFull(base_model=DistilBertBaseUncased())
    algo._ensure_label_mapping(["POS", "NEG"])
    algo._ensure_model(num_labels=2)

    assert captured["classifier_dropout"] == 0.0


def test_finetune_model_loaders_do_not_disable_safetensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    import hypergoal_transformers
    import hypergoal_transformers.finetune.base as finetune_base

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.catalog.generated.embedding import (
        DistilBertBaseUncased,
    )
    from hypergoal_transformers.catalog.generated.text_generation import (
        SshleiferTinyGpt2,
    )
    from hypergoal_transformers.catalog.generated.text_generation_conditional import (
        HfInternalTestingTinyRandomT5ForConditionalGeneration,
    )
    from hypergoal_transformers.finetune.causal_lm import HFTextGeneratorFineTuneFull
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull
    from hypergoal_transformers.finetune.seq2seq import (
        HFTextGeneratorConditionalFineTuneFull,
    )

    class _FakeTokenizer:
        is_fast = True
        pad_token_id = 0
        eos_token_id = 1

    class _FakeConfig:
        def __init__(self) -> None:
            self.classifier_dropout = 0.0
            self.embd_pdrop = 0.0
            self.num_labels = None
            self.label2id: dict[str, int] = {}
            self.id2label: dict[int, str] = {}

    class _FakeModel:
        def __init__(self, config: object | None = None) -> None:
            self.config = config if config is not None else _FakeConfig()

        def train(self) -> None:
            return None

    model_loader_calls: list[dict[str, object]] = []

    def _fake_loader(factory, *args, **kwargs):
        qualname = getattr(factory, "__qualname__", "")
        if qualname == "AutoTokenizer.from_pretrained":
            return _FakeTokenizer()
        if qualname == "AutoConfig.from_pretrained":
            return _FakeConfig()
        if qualname.endswith("from_pretrained") and "AutoModel" in repr(factory):
            model_loader_calls.append(
                {
                    "qualname": qualname,
                    "args": args,
                    "kwargs": dict(kwargs),
                }
            )
            return _FakeModel(config=kwargs.get("config"))
        raise AssertionError(f"Unexpected loader factory: {qualname}")

    monkeypatch.setattr(
        finetune_base,
        "from_pretrained_with_cache_fallback",
        _fake_loader,
    )
    monkeypatch.setattr(
        finetune_base,
        "resolved_model_device",
        lambda: SimpleNamespace(type="cpu", index=None),
    )
    monkeypatch.setattr(finetune_base, "validate_resource_mode", lambda **_: None)
    monkeypatch.setattr(finetune_base, "set_seed", lambda *_: None)
    monkeypatch.setattr(finetune_base, "resource_mode_load_kwargs", lambda **_: {})
    monkeypatch.setattr(finetune_base, "move_model_to_device", lambda *_, **__: None)
    monkeypatch.setattr(finetune_base, "ensure_padding_token", lambda *_, **__: None)
    monkeypatch.setattr(
        finetune_base,
        "sanitize_sequence_classifier_config",
        lambda config: None,
    )

    classifier = HFTextClassifierFineTuneFull(base_model=DistilBertBaseUncased())
    classifier._ensure_label_mapping(["POS", "NEG"])
    classifier._ensure_model(num_labels=2)

    HFTextGeneratorFineTuneFull(base_model=SshleiferTinyGpt2())._ensure_model()
    HFTextGeneratorConditionalFineTuneFull(
        base_model=HfInternalTestingTinyRandomT5ForConditionalGeneration()
    )._ensure_model()

    assert len(model_loader_calls) == 3
    for call in model_loader_calls:
        assert "use_safetensors" not in call["kwargs"]
