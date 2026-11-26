from __future__ import annotations

import sys
from types import ModuleType

import pytest

from hypergoal.examples.imdb_data import load_imdb_full


def _install_fake_datasets_module(
    *,
    monkeypatch: pytest.MonkeyPatch,
    dataset_payload: dict[str, dict[str, list[object]]],
) -> None:
    fake_datasets = ModuleType("datasets")

    def _fake_load_dataset(name: str) -> dict[str, dict[str, list[object]]]:
        if name != "stanfordnlp/imdb":
            raise ValueError(f"Unexpected dataset name: {name!r}")
        return dataset_payload

    setattr(fake_datasets, "load_dataset", _fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)


def test_load_imdb_full_merges_validation_into_search_train_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_datasets_module(
        monkeypatch=monkeypatch,
        dataset_payload={
            "train": {"text": ["t1", "t2"], "label": [1, 0]},
            "validation": {"text": ["v1"], "label": [1]},
            "test": {"text": ["x1", "x2"], "label": [0, 1]},
        },
    )

    data = load_imdb_full()

    assert len(data.search_texts) == 3
    assert len(data.search_labels) == 3
    assert len(data.official_test_texts) == 2
    assert len(data.official_test_labels) == 2
    assert data.train_split_names == ("train", "validation")
    assert data.train_includes_eval_split is True
    assert data.test_split_name == "test"


def test_load_imdb_full_can_keep_only_train_for_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_datasets_module(
        monkeypatch=monkeypatch,
        dataset_payload={
            "train": {"text": ["t1", "t2"], "label": [1, 0]},
            "validation": {"text": ["v1"], "label": [1]},
            "test": {"text": ["x1", "x2"], "label": [0, 1]},
        },
    )

    data = load_imdb_full(include_eval_in_train=False)

    assert len(data.search_texts) == 2
    assert len(data.search_labels) == 2
    assert data.train_split_names == ("train",)
    assert data.train_includes_eval_split is False


def test_load_imdb_full_requires_official_test_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_datasets_module(
        monkeypatch=monkeypatch,
        dataset_payload={
            "train": {"text": ["t1", "t2"], "label": [1, 0]},
        },
    )

    with pytest.raises(ValueError, match="must expose a 'test' split"):
        load_imdb_full()
