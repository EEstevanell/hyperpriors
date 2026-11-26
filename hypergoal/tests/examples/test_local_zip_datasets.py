from __future__ import annotations

from collections.abc import Sequence
import csv
import hashlib
import io
from pathlib import Path
import zipfile

import pytest

from hypergoal.examples import (
    ag_news_data,
    liar_data,
    local_zip_datasets,
    olid_data,
    sst2_data,
    trec6_data,
    twenty_newsgroups_data,
)
from hypergoal.examples.text_classification_data import (
    TextClassificationBenchmarkDataset,
    resolve_search_partition,
)


def test_ag_news_loader_uses_local_archive_and_extracts_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))

    dataset = ag_news_data.load_ag_news_benchmark()

    assert dataset.train_split_names == ("train",)
    assert dataset.test_split_name == "test"
    assert dataset.train_includes_eval_split is False
    assert len(dataset.search_texts) == len(dataset.search_labels) > 0
    assert len(dataset.official_test_texts) == len(dataset.official_test_labels) > 0
    assert (
        tmp_path / ".hypergoal" / "data" / "ag_news" / "archive_contents" / "train.csv"
    ).exists()


def test_liar_loader_uses_local_archive_and_extracts_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))

    dataset = liar_data.load_liar_benchmark()

    assert dataset.train_split_names == ("train",)
    assert dataset.test_split_name == "test"
    assert len(dataset.search_texts) == len(dataset.search_labels) > 0
    assert len(dataset.official_test_texts) == len(dataset.official_test_labels) > 0
    assert (
        tmp_path
        / ".hypergoal"
        / "data"
        / "liar"
        / "archive_contents"
        / "liar"
        / "train.csv"
    ).exists()


def test_sst2_loader_uses_official_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))

    dataset = sst2_data.load_sst2_benchmark()

    assert dataset.train_split_names == ("train",)
    assert dataset.validation_split_name == "validation"
    assert dataset.test_split_name == "test"
    assert dataset.train_includes_eval_split is True
    assert dataset.protocol_id == "sst2-official-partitions-v1"
    assert len(dataset.search_texts) == len(dataset.search_labels) == 67_349
    assert dataset.validation_texts is not None
    assert dataset.validation_labels is not None
    assert len(dataset.validation_texts) == len(dataset.validation_labels) == 872
    assert len(dataset.official_test_texts) == len(dataset.official_test_labels)
    assert len(dataset.official_test_texts) == 1_821
    assert set(dataset.search_labels) == {"neg", "pos"}
    assert set(dataset.validation_labels) == {"neg", "pos"}
    assert set(dataset.official_test_labels) == {"neg", "pos"}
    assert not set(dataset.validation_texts) & set(dataset.official_test_texts)
    assert not set(dataset.validation_texts) & set(dataset.search_texts)
    assert resolve_search_partition(dataset).validation_start == 67_349


_SST2_SYNTHETIC_PARTITIONS: dict[str, list[tuple[str, ...]]] = {
    "train": [
        ("train:0", "a gorgeous film ", "1"),
        ("train:1", "dull", "0"),
        ("train:2", "witty", "1"),
    ],
    "validation": [
        ("validation:0", "a charming journey .", "1"),
        ("validation:1", "bleak and desperate .", "0"),
    ],
    "test": [
        ("test:0", "a sour little movie .", "0"),
        ("test:1", "it 's not bad at all .", "1"),
    ],
}


def _sst2_csv(rows: Sequence[Sequence[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


def _use_synthetic_sst2_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, str],
) -> Path:
    archive_path = tmp_path / "sst2.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    original = local_zip_datasets._LOCAL_ARCHIVE_SPECS["sst2"]
    monkeypatch.setitem(
        local_zip_datasets._LOCAL_ARCHIVE_SPECS,
        "sst2",
        type(original)(
            zip_name=original.zip_name,
            sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            required_members=original.required_members,
        ),
    )
    monkeypatch.setattr(local_zip_datasets, "_archive_path", lambda _: archive_path)
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    return tmp_path / ".hypergoal" / "data" / "sst2" / "archive_contents"


def _synthetic_sst2_members(
    partitions: dict[str, list[tuple[str, ...]]] = _SST2_SYNTHETIC_PARTITIONS,
    header: tuple[str, ...] = ("id", "sentence", "label"),
) -> dict[str, str]:
    members = {
        f"sst2/{name}.csv": _sst2_csv([header, *rows])
        for name, rows in partitions.items()
    }
    members["sst2/PROVENANCE.json"] = "{}\n"
    return members


def test_sst2_loader_reads_synthetic_official_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_synthetic_sst2_archive(tmp_path, monkeypatch, _synthetic_sst2_members())

    dataset = sst2_data.load_sst2_benchmark()

    assert dataset == TextClassificationBenchmarkDataset(
        search_texts=["a gorgeous film", "dull", "witty"],
        search_labels=["pos", "neg", "pos"],
        official_test_texts=["a sour little movie .", "it 's not bad at all ."],
        official_test_labels=["neg", "pos"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=True,
        validation_texts=["a charming journey .", "bleak and desperate ."],
        validation_labels=["pos", "neg"],
        validation_split_name="validation",
        protocol_id=sst2_data.SST2_PROTOCOL_ID,
    )
    partition = resolve_search_partition(dataset)
    assert partition.validation_start == 3
    assert partition.texts[3:] == ["a charming journey .", "bleak and desperate ."]


def test_sst2_loader_re_extracts_stale_legacy_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extracted_root = _use_synthetic_sst2_archive(
        tmp_path, monkeypatch, _synthetic_sst2_members()
    )
    (extracted_root / "sst2").mkdir(parents=True)
    for name in ("train.csv", "test.csv"):
        (extracted_root / "sst2" / name).write_text(
            "idx,sentence,label\n0,stale,1\n", encoding="utf-8"
        )

    dataset = sst2_data.load_sst2_benchmark()

    assert dataset.search_texts == ["a gorgeous film", "dull", "witty"]
    assert (extracted_root / "sst2" / "validation.csv").exists()


def _with_validation_rows(rows: list[tuple[str, ...]]) -> dict[str, str]:
    return _synthetic_sst2_members({**_SST2_SYNTHETIC_PARTITIONS, "validation": rows})


@pytest.mark.parametrize(
    ("members", "message"),
    [
        (
            _synthetic_sst2_members(header=("idx", "sentence", "label")),
            "must have columns",
        ),
        (
            _with_validation_rows([("train:0", "a", "1"), ("validation:1", "b", "0")]),
            "must be unique and start with 'validation:'",
        ),
        (
            _with_validation_rows(
                [("validation:0", "a", "1"), ("validation:0", "b", "0")]
            ),
            "must be unique",
        ),
        (
            _with_validation_rows([("validation:0", "a", "-1")]),
            "has label '-1'",
        ),
        (
            _with_validation_rows([("validation:0", "  ", "1")]),
            "empty sentence",
        ),
        (
            _with_validation_rows([("validation:0", "a", "1", "extra")]),
            "has 4 fields",
        ),
        (
            _with_validation_rows([("validation:0", "a", "1")]),
            "both SST-2 classes",
        ),
    ],
)
def test_sst2_loader_rejects_malformed_partition_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, str],
    message: str,
) -> None:
    _use_synthetic_sst2_archive(tmp_path, monkeypatch, members)

    with pytest.raises(ValueError, match=message):
        sst2_data.load_sst2_benchmark()


def test_trec6_loader_uses_local_archive_and_preserves_six_coarse_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))

    dataset = trec6_data.load_trec6_benchmark()

    assert dataset.train_split_names == ("train",)
    assert dataset.test_split_name == "test"
    assert len(dataset.search_texts) == len(dataset.search_labels) == 5452
    assert len(dataset.official_test_texts) == len(dataset.official_test_labels) == 500
    assert set(dataset.search_labels) == {
        "abbreviation",
        "description",
        "entity",
        "human",
        "location",
        "numeric",
    }
    assert (
        tmp_path / ".hypergoal" / "data" / "trec6" / "archive_contents" / "train.csv"
    ).exists()


def test_olid_loader_uses_local_archive_and_preserves_binary_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))

    dataset = olid_data.load_olid_benchmark()

    assert dataset.train_split_names == ("train",)
    assert dataset.test_split_name == "test"
    assert len(dataset.search_texts) == len(dataset.search_labels) == 13_240
    assert len(dataset.official_test_texts) == len(dataset.official_test_labels) == 860
    assert set(dataset.search_labels) == {"offensive", "not_offensive"}
    assert (
        tmp_path / ".hypergoal" / "data" / "olid" / "archive_contents" / "train.csv"
    ).exists()


def test_twenty_newsgroups_loader_uses_local_archive_and_reads_large_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))

    dataset = twenty_newsgroups_data.load_twenty_newsgroups_benchmark()

    assert dataset.train_split_names == ("train",)
    assert dataset.test_split_name == "test"
    assert len(dataset.search_texts) == len(dataset.search_labels) == 11_314
    assert (
        len(dataset.official_test_texts) == len(dataset.official_test_labels) == 7_532
    )
    assert set(dataset.search_labels) == {
        "alt.atheism",
        "comp.graphics",
        "comp.os.ms-windows.misc",
        "comp.sys.ibm.pc.hardware",
        "comp.sys.mac.hardware",
        "comp.windows.x",
        "misc.forsale",
        "rec.autos",
        "rec.motorcycles",
        "rec.sport.baseball",
        "rec.sport.hockey",
        "sci.crypt",
        "sci.electronics",
        "sci.med",
        "sci.space",
        "soc.religion.christian",
        "talk.politics.guns",
        "talk.politics.mideast",
        "talk.politics.misc",
        "talk.religion.misc",
    }
    assert any(not text for text in dataset.search_texts)
    assert (
        tmp_path
        / ".hypergoal"
        / "data"
        / "twenty_newsgroups"
        / "archive_contents"
        / "train.csv"
    ).exists()


def test_validate_local_dataset_archive_rejects_hash_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = local_zip_datasets._LOCAL_ARCHIVE_SPECS["ag_news"]
    monkeypatch.setitem(
        local_zip_datasets._LOCAL_ARCHIVE_SPECS,
        "ag_news",
        type(original)(
            zip_name=original.zip_name,
            sha256="0" * 64,
            required_members=original.required_members,
        ),
    )

    with pytest.raises(RuntimeError, match="hash mismatch"):
        local_zip_datasets.validate_local_dataset_archive("ag_news")
