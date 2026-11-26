from __future__ import annotations

from datasets import Dataset, DatasetDict
import pytest


def _patch_loader(
    monkeypatch: pytest.MonkeyPatch,
    module,
    dataset_or_loader,
) -> None:
    monkeypatch.setattr(module, "configure_example_runtime", lambda: None)
    if callable(dataset_or_loader):
        monkeypatch.setattr(module, "load_dataset", dataset_or_loader)
        return
    monkeypatch.setattr(
        module, "load_dataset", lambda *args, **kwargs: dataset_or_loader
    )


def test_load_cnn_dailymail_benchmark_formats_prompts_and_merges_search_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.examples import cnn_dailymail_data

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "article": ["Train article."],
                    "highlights": ["Train summary."],
                    "id": ["train-1"],
                }
            ),
            "validation": Dataset.from_dict(
                {
                    "article": ["Validation article."],
                    "highlights": ["Validation summary."],
                    "id": ["validation-1"],
                }
            ),
            "test": Dataset.from_dict(
                {
                    "article": ["Test article."],
                    "highlights": ["Test summary."],
                    "id": ["test-1"],
                }
            ),
        }
    )
    _patch_loader(monkeypatch, cnn_dailymail_data, dataset_dict)

    benchmark = cnn_dailymail_data.load_cnn_dailymail_benchmark()

    assert benchmark.train_split_names == ("train", "validation")
    assert benchmark.test_split_name == "test"
    assert len(benchmark.search_prompts) == 2
    assert len(benchmark.search_prompts) == len(benchmark.search_targets)
    assert len(benchmark.search_targets) == len(benchmark.search_reference_sets)
    assert benchmark.search_prompts[0].startswith("Summarize the following article.")
    assert "Article:\nTrain article." in benchmark.search_prompts[0]
    assert benchmark.search_reference_sets[0] == ("Train summary.",)
    assert benchmark.official_test_targets == ["Test summary."]


def test_load_xsum_benchmark_validates_required_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.examples import xsum_data

    bad_dataset = DatasetDict(
        {
            "train": Dataset.from_dict({"document": ["Doc"], "id": ["1"]}),
            "validation": Dataset.from_dict({"document": ["Doc"], "id": ["2"]}),
            "test": Dataset.from_dict({"document": ["Doc"], "id": ["3"]}),
        }
    )
    _patch_loader(monkeypatch, xsum_data, bad_dataset)

    with pytest.raises(ValueError, match="summary"):
        xsum_data.load_xsum_benchmark()


def test_load_xsum_benchmark_filters_blank_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.examples import xsum_data

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "document": ["Train document.", ""],
                    "summary": ["Train summary.", "Should be filtered."],
                }
            ),
            "validation": Dataset.from_dict(
                {
                    "document": ["Validation document."],
                    "summary": ["Validation summary."],
                }
            ),
            "test": Dataset.from_dict(
                {
                    "document": ["Test document."],
                    "summary": ["Test summary."],
                }
            ),
        }
    )
    _patch_loader(monkeypatch, xsum_data, dataset_dict)

    benchmark = xsum_data.load_xsum_benchmark()

    assert len(benchmark.search_prompts) == 2
    assert benchmark.search_targets == ["Train summary.", "Validation summary."]


def test_load_e2e_benchmark_preserves_multiple_references_per_mr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.examples import e2e_nlg_data

    train_dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "meaning_representation": [
                        "name[The Eagle], food[Japanese]",
                        "name[The Eagle], food[Japanese]",
                    ],
                    "target": [
                        "The Eagle serves Japanese food.",
                        "Japanese food is served at The Eagle.",
                    ],
                    "references": [[], []],
                    "gem_id": ["train-1", "train-2"],
                    "gem_parent_id": ["parent-1", "parent-1"],
                }
            )
        }
    )
    eval_dataset = DatasetDict(
        {
            "validation": Dataset.from_dict(
                {
                    "meaning_representation": ["name[The Mill], food[French]"],
                    "references": [["The Mill serves French food."]],
                }
            ),
            "test": Dataset.from_dict(
                {
                    "meaning_representation": ["name[Loch Fyne], food[French]"],
                    "references": [
                        [
                            "Loch Fyne serves French food.",
                            "French food is served at Loch Fyne.",
                        ]
                    ],
                }
            ),
        }
    )

    def _fake_load_dataset(*args, **kwargs):
        dataset_name = args[0]
        if dataset_name == "csv":
            return train_dataset
        if dataset_name == "json":
            assert kwargs.get("field") == "test"
            return eval_dataset
        raise AssertionError(
            f"Unexpected load_dataset call: args={args!r}, kwargs={kwargs!r}"
        )

    _patch_loader(monkeypatch, e2e_nlg_data, _fake_load_dataset)

    benchmark = e2e_nlg_data.load_e2e_nlg_benchmark()

    assert benchmark.train_split_names == ("train", "validation")
    assert benchmark.test_split_name == "test"
    assert len(benchmark.search_prompts) == 2
    assert benchmark.search_reference_sets[0] == (
        "The Eagle serves Japanese food.",
        "Japanese food is served at The Eagle.",
    )
    assert benchmark.search_targets[0] == "The Eagle serves Japanese food."
    assert benchmark.search_prompts[0].startswith(
        "Generate a natural language restaurant description from this meaning representation."
    )
    assert benchmark.official_test_reference_sets[0] == (
        "Loch Fyne serves French food.",
        "French food is served at Loch Fyne.",
    )


def test_load_squad_v2_benchmark_concatenates_context_and_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.examples import squad_v2_data

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "id": ["train-1"],
                    "title": ["title"],
                    "context": ["Paris is the capital of France."],
                    "question": ["What is the capital of France?"],
                    "answers": [
                        {
                            "text": ["Paris", "City of Paris"],
                            "answer_start": [0, 0],
                        }
                    ],
                }
            ),
            "validation": Dataset.from_dict(
                {
                    "id": ["validation-1"],
                    "title": ["title"],
                    "context": ["Berlin is in Germany."],
                    "question": ["What city is in Germany?"],
                    "answers": [{"text": ["Berlin"], "answer_start": [0]}],
                }
            ),
        }
    )
    _patch_loader(monkeypatch, squad_v2_data, dataset_dict)

    benchmark = squad_v2_data.load_squad_v2_benchmark()

    assert benchmark.train_split_names == ("train",)
    assert benchmark.test_split_name == "validation"
    assert len(benchmark.search_prompts) == 1
    prompt = benchmark.search_prompts[0]
    assert prompt.startswith("Answer the question using only the provided context.")
    assert "No answer is valid if the context does not support one." in prompt
    assert "answer with an empty string." in prompt
    assert "Context:\nParis is the capital of France." in prompt
    assert "Question:\nWhat is the capital of France?" in prompt
    assert benchmark.search_targets == ["Paris"]
    assert benchmark.search_reference_sets == [("Paris", "City of Paris")]
    assert benchmark.official_test_reference_sets == [("Berlin",)]


def test_text_generation_benchmark_dataclass_shape() -> None:
    from hypergoal.examples.text_generation_data import TextGenerationBenchmarkDataset

    benchmark = TextGenerationBenchmarkDataset(
        search_prompts=["prompt"],
        search_targets=["target"],
        search_reference_sets=[("target",)],
        official_test_prompts=["holdout prompt"],
        official_test_targets=["holdout target"],
        official_test_reference_sets=[("holdout target",)],
        train_split_names=("train", "validation"),
        test_split_name="test",
        task_kind="summarization",
    )

    assert benchmark.search_prompts == ["prompt"]
    assert benchmark.official_test_reference_sets == [("holdout target",)]
    assert benchmark.task_kind == "summarization"
