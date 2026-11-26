from __future__ import annotations

import pytest

transformers = pytest.importorskip("transformers")
transformers_pipelines = pytest.importorskip("transformers.pipelines")

import hypergoal_transformers.shared.loading as loading  # noqa: E402


def test_build_pipeline_raises_original_error_when_task_is_unsupported(
    monkeypatch,
) -> None:
    calls: list[tuple[str, int | str]] = []

    def fake_pipeline(
        *,
        task: str,
        model: str,
        tokenizer: str,
        trust_remote_code: bool,
        device: int | str,
        **kwargs: object,
    ) -> object:
        _ = (model, tokenizer, trust_remote_code, kwargs)
        calls.append((task, device))
        raise KeyError("Unknown task text2text-generation")

    monkeypatch.setattr(
        loading,
        "resolved_pipeline_device",
        lambda: -1,
    )
    monkeypatch.setattr(transformers, "pipeline", fake_pipeline)
    monkeypatch.setattr(transformers_pipelines, "pipeline", fake_pipeline)

    with pytest.raises(KeyError, match="Unknown task text2text-generation"):
        loading.build_pipeline(
            task="text2text-generation",
            model_name="hf-internal-testing/tiny-random-T5ForConditionalGeneration",
        )

    assert calls == [("text2text-generation", -1)]
