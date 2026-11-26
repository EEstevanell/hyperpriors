"""Tests for the SST-2 official-partitions archive builder.

All inputs are tiny synthetic legacy-GLUE and treebank zips under ``tmp_path``;
the real archives are never read.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts import build_sst2_official_partitions as builder

_GLUE_TRAIN = [
    ("a gorgeous film ", 1),
    ("dull ", 0),
    ("it 's not bad at all .", 1),
    ("a gorgeous film ", 1),
]
_GLUE_DEV = [
    ("it 's a charming ( and often affecting ) journey . ", 1),
    ("unflinchingly bleak and desperate ", 0),
    ("as exuberant as she was in amélie . ", 1),
]
_GLUE_TEST = ["it 's not bad at all .", "a sour little movie / at best ."]

_DEV_TREES = (
    "(3 (2 It) (4 (2 's) (3 (2 a) (4 (4 charming) (2 (2 -LRB-) (2 and) "
    "(2 often) (3 affecting) (2 -RRB-)) (2 journey)))) (2 .))\n"
    "(2 (2 A) (2 neutral) (2 sentence))\n"
    "(1 (2 Unflinchingly) (1 (1 bleak) (2 and) (1 desperate)))\n"
    "(4 (2 As) (3 exuberant) (2 as) (2 she) (2 was) (2 in) (2 AmÃ©lie) (2 .))\n"
)
_TEST_TREES = (
    "(0 (2 A) (1 sour) (2 little) (2 movie) (2 \\/) (2 at) (2 best) (2 .))\n"
    "(2 (2 Neither) (2 here) (2 nor) (2 there))\n"
    "(3 (2 It) (2 's) (3 (2 not) (2 bad)) (2 at) (2 all) (2 .))\n"
)


def _csv(rows: Sequence[tuple[int, str, int]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("idx", "sentence", "label"))
    writer.writerows(rows)
    return buffer.getvalue()


def _write_zip(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def _write_inputs(
    tmp_path: Path,
    *,
    glue_train: Sequence[tuple[str, int]] = _GLUE_TRAIN,
    glue_dev: Sequence[tuple[str, int]] = _GLUE_DEV,
    glue_test: Sequence[str] = _GLUE_TEST,
    dev_trees: str = _DEV_TREES,
    test_trees: str = _TEST_TREES,
) -> tuple[Path, Path, builder.SourceContract]:
    train_rows = [(idx, text, label) for idx, (text, label) in enumerate(glue_train)]
    dev_rows = [(idx, text, label) for idx, (text, label) in enumerate(glue_dev)]
    legacy = _write_zip(
        tmp_path / "legacy.zip",
        {
            "sst2/test.csv": _csv([(i, text, -1) for i, text in enumerate(glue_test)]),
            "sst2/train.csv": _csv([*train_rows, *dev_rows]),
        },
    )
    trees = _write_zip(
        tmp_path / "trees.zip",
        {
            "trees/train.txt": "",
            "trees/dev.txt": dev_trees,
            "trees/test.txt": test_trees,
        },
    )
    contract = builder.SourceContract(
        legacy_sha256=hashlib.sha256(legacy.read_bytes()).hexdigest(),
        train_rows=len(glue_train),
        validation_rows=len(glue_dev),
        test_rows=len(glue_test),
    )
    return legacy, trees, contract


def _read_member_rows(payload: bytes, member: str) -> list[list[str]]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        text = archive.read(member).decode("utf-8")
    return list(csv.reader(io.StringIO(text)))


def test_parse_ptb_tree_returns_root_label_and_leaf_sentence() -> None:
    assert builder.parse_ptb_tree("(3 (2 It) (4 (2 's) (4 good)))") == (
        3,
        "It 's good",
    )


@pytest.mark.parametrize(
    "line",
    ["(3 (2 It) (4 good)", "(3 (2 It)))", "(x (2 It))", "(3 (2 a)) (2 b)", "It"],
)
def test_parse_ptb_tree_rejects_malformed_trees(line: str) -> None:
    with pytest.raises(ValueError):
        builder.parse_ptb_tree(line)


def test_binary_tree_examples_map_labels_and_drop_neutral() -> None:
    payload = "(0 (2 a))\n(1 (2 b))\n(2 (2 c))\n(3 (2 d))\n\n(4 (2 e))\n"

    examples = builder.binary_tree_examples(payload)

    assert [(example.text, example.label) for example in examples] == [
        ("a", 0),
        ("b", 0),
        ("d", 1),
        ("e", 1),
    ]


def test_binary_tree_examples_reject_out_of_range_root_label() -> None:
    with pytest.raises(ValueError, match="0-4"):
        builder.binary_tree_examples("(5 (2 a))\n")


def test_normalisation_key_unescapes_repairs_and_lowercases() -> None:
    assert (
        builder.normalisation_key("  -LRB- AmÃ©lie \\/  Co\\* -RRB- -LSB-x-RSB- ")
        == "( amélie / co* ) [x]"
    )
    assert builder.normalisation_key("naïve CAFÉ") == "naïve café"


def test_normalisation_key_applies_glue_token_rewrites_to_whole_tokens() -> None:
    tree_text = "A favourite with Humour , No. . you wan na"
    glue_text = "a favorite with humor , no . . you wan na"

    assert builder.normalisation_key(tree_text) == builder.normalisation_key(glue_text)
    assert builder.normalisation_key("favours") == "favours"


def test_build_archive_writes_official_partitions(tmp_path: Path) -> None:
    legacy, trees, contract = _write_inputs(tmp_path)

    payload = builder.build_archive(legacy, trees, contract)

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.namelist() == [
            "sst2/train.csv",
            "sst2/validation.csv",
            "sst2/test.csv",
            "sst2/PROVENANCE.json",
        ]
        assert {info.date_time for info in archive.infolist()} == {
            (1980, 1, 1, 0, 0, 0)
        }
        provenance = json.loads(archive.read("sst2/PROVENANCE.json"))
        member_hashes = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
            if name.endswith(".csv")
        }
    assert _read_member_rows(payload, "sst2/train.csv") == [
        ["id", "sentence", "label"],
        ["train:0", "a gorgeous film", "1"],
        ["train:1", "dull", "0"],
        ["train:2", "it 's not bad at all .", "1"],
        ["train:3", "a gorgeous film", "1"],
    ]
    assert _read_member_rows(payload, "sst2/validation.csv")[1:] == [
        ["validation:0", "it 's a charming ( and often affecting ) journey .", "1"],
        ["validation:1", "unflinchingly bleak and desperate", "0"],
        ["validation:2", "as exuberant as she was in amélie .", "1"],
    ]
    # GLUE test order is kept; labels come from the trees by text, not position.
    assert _read_member_rows(payload, "sst2/test.csv")[1:] == [
        ["test:0", "it 's not bad at all .", "1"],
        ["test:1", "a sour little movie / at best .", "0"],
    ]
    assert provenance["protocol_id"] == "sst2-official-partitions-v1"
    assert provenance["row_counts"] == {"train": 4, "validation": 3, "test": 2}
    assert provenance["label_counts"]["test"] == {"0": 1, "1": 1}
    assert provenance["sources"]["glue_sst2"]["sha256"] == contract.legacy_sha256
    assert provenance["sources"]["sst_trees"]["url"] == builder.TREES_URL
    assert provenance["normalisation_rules"] == list(builder.NORMALISATION_RULES)
    assert provenance["audit"] == {
        "train_validation_overlap": [],
        "train_test_overlap": ["it 's not bad at all ."],
        "validation_test_overlap": [],
        "train_duplicate_texts": 1,
    }
    assert provenance["members_sha256"] == member_hashes


def test_build_archive_is_byte_deterministic(tmp_path: Path) -> None:
    legacy, trees, contract = _write_inputs(tmp_path)

    first = builder.build_archive(legacy, trees, contract)
    second = builder.build_archive(legacy, trees, contract)

    assert first == second


def test_main_writes_output_and_prints_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    legacy, trees, contract = _write_inputs(tmp_path)
    monkeypatch.setattr(builder, "GLUE_SST2_CONTRACT", contract)
    output = tmp_path / "sst2.zip"

    exit_code = builder.main(
        [
            "--legacy-archive",
            str(legacy),
            "--trees",
            str(trees),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert capsys.readouterr().out.strip() == f"{output} sha256={digest}"


def test_build_archive_rejects_legacy_hash_mismatch(tmp_path: Path) -> None:
    legacy, trees, contract = _write_inputs(tmp_path)
    wrong = builder.SourceContract(
        legacy_sha256="0" * 64,
        train_rows=contract.train_rows,
        validation_rows=contract.validation_rows,
        test_rows=contract.test_rows,
    )

    with pytest.raises(ValueError, match="sha256 mismatch"):
        builder.build_archive(legacy, trees, wrong)


def test_build_archive_rejects_misplaced_dev_restart(tmp_path: Path) -> None:
    legacy, trees, contract = _write_inputs(tmp_path)
    shifted = builder.SourceContract(
        legacy_sha256=contract.legacy_sha256,
        train_rows=contract.train_rows - 1,
        validation_rows=contract.validation_rows + 1,
        test_rows=contract.test_rows,
    )

    with pytest.raises(ValueError, match="dev restarts at row 3"):
        builder.build_archive(legacy, trees, shifted)


def test_dev_proof_check_fails_on_unmatched_sentence(tmp_path: Path) -> None:
    glue_dev = [*_GLUE_DEV[:2], ("an unrelated sentence .", 1)]
    legacy, trees, contract = _write_inputs(tmp_path, glue_dev=glue_dev)

    with pytest.raises(ValueError, match="dev: GLUE and binary tree") as error:
        builder.build_archive(legacy, trees, contract)
    assert "an unrelated sentence ." in str(error.value)
    assert "as exuberant as she was in amélie ." in str(error.value)


def test_dev_proof_check_fails_on_label_mismatch(tmp_path: Path) -> None:
    glue_dev = [_GLUE_DEV[0], (_GLUE_DEV[1][0], 1), _GLUE_DEV[2]]
    legacy, trees, contract = _write_inputs(tmp_path, glue_dev=glue_dev)

    with pytest.raises(ValueError, match="1 GLUE dev labels differ"):
        builder.build_archive(legacy, trees, contract)


def test_test_bijection_fails_on_missing_tree(tmp_path: Path) -> None:
    test_trees = _TEST_TREES.splitlines()[0] + "\n"
    legacy, trees, contract = _write_inputs(tmp_path, test_trees=test_trees)

    with pytest.raises(ValueError, match="test: GLUE and binary tree"):
        builder.build_archive(legacy, trees, contract)


def test_test_bijection_fails_on_duplicate_tree(tmp_path: Path) -> None:
    first_tree = _TEST_TREES.splitlines()[0]
    legacy, trees, contract = _write_inputs(
        tmp_path, test_trees=f"{_TEST_TREES}{first_tree}\n"
    )

    with pytest.raises(ValueError, match="Duplicate normalised tree test"):
        builder.build_archive(legacy, trees, contract)


def test_build_archive_rejects_train_validation_overlap(tmp_path: Path) -> None:
    glue_train = [*_GLUE_TRAIN, (_GLUE_DEV[1][0], 0)]
    legacy, trees, contract = _write_inputs(tmp_path, glue_train=glue_train)

    with pytest.raises(ValueError, match="Validation must not share exact text"):
        builder.build_archive(legacy, trees, contract)
