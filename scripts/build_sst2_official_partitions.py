"""Build the SST-2 archive with the official train / validation / test partitions.

GLUE SST-2 ships phrase-level ``train`` (67,349 rows), sentence-level ``dev``
(872 rows) and an unlabeled ``test`` split (1,821 sentences). This script
rebuilds ``data/sst2.zip`` from two inputs:

- the legacy repository archive, whose ``sst2/train.csv`` is GLUE train
  followed by GLUE dev (``idx`` restarts at 0 for the dev block) and whose
  ``sst2/test.csv`` holds the GLUE test sentences with label ``-1``;
- the Stanford Sentiment Treebank PTB trees (``trainDevTestTrees_PTB.zip``),
  whose root sentiment labels give the binary test labels.

The binary dev trees must reproduce the 872 GLUE dev sentences and labels
exactly (the proof check that validates the text normalisation); the test
labels are then attached by the same text key, never by position. The output
zip is byte-deterministic for identical inputs.

Usage (from the repository root):

    conda run -n hypergoal python scripts/build_sst2_official_partitions.py \
        --trees /path/to/trainDevTestTrees_PTB.zip
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hypergoal.examples.sst2_data import SST2_PROTOCOL_ID  # noqa: E402

TREES_URL = "https://nlp.stanford.edu/sentiment/trainDevTestTrees_PTB.zip"
GLUE_URL = "https://gluebenchmark.com/tasks"

_LEGACY_COLUMNS = ("idx", "sentence", "label")
_OUTPUT_COLUMNS = ("id", "sentence", "label")
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_UNIX_FILE_MODE = 0o644 << 16

# Treebank root label (0-4) -> binary label; neutral (2) is dropped.
_BINARY_LABELS: dict[int, int | None] = {0: 0, 1: 0, 2: None, 3: 1, 4: 1}

# PTB escapes used in the treebank leaves and their plain-text form in GLUE.
_PTB_ESCAPES: tuple[tuple[str, str], ...] = (
    ("-LRB-", "("),
    ("-RRB-", ")"),
    ("-LSB-", "["),
    ("-RSB-", "]"),
    ("-LCB-", "{"),
    ("-RCB-", "}"),
    ("\\/", "/"),
    ("\\*", "*"),
)
_MOJIBAKE_MARKERS = ("Ã", "Â")

# Lowercased tokens that GLUE rewrote in six SST test sentences (US spelling
# and re-tokenisation), mapped to the GLUE form. Applied to both sides.
_GLUE_TOKEN_REWRITES: dict[str, str] = {
    "favour": "favor",
    "favourite": "favorite",
    "humour": "humor",
    "learnt": "learned",
    "no.": "no .",
    "wanna": "wan na",
}

NORMALISATION_RULES: tuple[str, ...] = (
    "repair latin-1 mojibake (text containing 'Ã' or 'Â' is re-decoded as "
    "latin-1 -> utf-8 when that round trip is valid)",
    *(f"replace {escaped!r} with {plain!r}" for escaped, plain in _PTB_ESCAPES),
    "lowercase",
    *(
        f"replace the token {tree_token!r} with {glue_text!r}"
        for tree_token, glue_text in _GLUE_TOKEN_REWRITES.items()
    ),
    "collapse whitespace runs to one space and strip",
)
LABEL_RULES: tuple[str, ...] = (
    "GLUE labels are kept as-is (0 = negative, 1 = positive)",
    "tree root label 0 or 1 -> 0 (negative)",
    "tree root label 3 or 4 -> 1 (positive)",
    "tree root label 2 (neutral) -> dropped",
)

_PTB_TOKEN = re.compile(r"\(|\)|[^\s()]+")


@dataclass(frozen=True, slots=True)
class SourceContract:
    """Expected shape of the legacy GLUE archive."""

    legacy_sha256: str
    train_rows: int
    validation_rows: int
    test_rows: int


GLUE_SST2_CONTRACT = SourceContract(
    legacy_sha256="11845e6b5b2ce022ea9407c6153126baf3ff042066f6c54baa57d0689c88d509",
    train_rows=67_349,
    validation_rows=872,
    test_rows=1_821,
)


@dataclass(frozen=True, slots=True)
class Example:
    text: str
    label: int


@dataclass(frozen=True, slots=True)
class LegacyRow:
    idx: int
    text: str
    label: int


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def normalisation_key(text: str) -> str:
    """Return the key used to match treebank sentences to GLUE text."""

    if any(marker in text for marker in _MOJIBAKE_MARKERS):
        try:
            text = text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass  # Not mojibake after all; a wrong key fails the proof check.
    for escaped, plain in _PTB_ESCAPES:
        text = text.replace(escaped, plain)
    tokens = text.lower().split()
    return " ".join(_GLUE_TOKEN_REWRITES.get(token, token) for token in tokens)


def parse_ptb_tree(line: str) -> tuple[int, str]:
    """Return the root label and the leaf sentence of one PTB tree line."""

    tokens = _PTB_TOKEN.findall(line)
    if not tokens or tokens[0] != "(":
        raise ValueError(f"PTB tree must start with '(': {line[:80]!r}.")
    root_label: int | None = None
    leaves: list[str] = []
    depth = 0
    expect_label = False
    for token in tokens:
        if token == "(":
            if depth == 0 and root_label is not None:
                raise ValueError(f"PTB line holds more than one tree: {line[:80]!r}.")
            depth += 1
            expect_label = True
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced ')' in PTB tree: {line[:80]!r}.")
        elif expect_label:
            if not token.isdigit():
                raise ValueError(f"PTB node label must be an integer, got {token!r}.")
            if root_label is None:
                root_label = int(token)
            expect_label = False
        else:
            leaves.append(token)
    if depth != 0 or root_label is None or not leaves:
        raise ValueError(f"Malformed PTB tree: {line[:80]!r}.")
    return root_label, " ".join(leaves)


def binary_tree_examples(payload: str) -> list[Example]:
    """Parse one treebank split and keep the non-neutral sentences."""

    examples: list[Example] = []
    for line in payload.splitlines():
        if not line.strip():
            continue
        root_label, sentence = parse_ptb_tree(line)
        if root_label not in _BINARY_LABELS:
            raise ValueError(f"Treebank root label must be 0-4, got {root_label}.")
        label = _BINARY_LABELS[root_label]
        if label is not None:
            examples.append(Example(text=sentence, label=label))
    return examples


def read_legacy_csv(payload: str, *, allowed_labels: set[int]) -> list[LegacyRow]:
    rows = list(csv.reader(io.StringIO(payload, newline="")))
    if not rows or tuple(rows[0]) != _LEGACY_COLUMNS:
        header = tuple(rows[0]) if rows else ()
        raise ValueError(
            f"Legacy CSV must have columns {_LEGACY_COLUMNS}, got {header}."
        )
    parsed: list[LegacyRow] = []
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(_LEGACY_COLUMNS):
            raise ValueError(f"Legacy CSV line {line_number} has {len(row)} fields.")
        idx, sentence, label = int(row[0]), row[1].strip(), int(row[2])
        if not sentence:
            raise ValueError(f"Legacy CSV line {line_number} has an empty sentence.")
        if label not in allowed_labels:
            raise ValueError(f"Legacy CSV line {line_number} has label {label}.")
        parsed.append(LegacyRow(idx=idx, text=sentence, label=label))
    return parsed


def split_glue_train_dev(
    rows: Sequence[LegacyRow], contract: SourceContract
) -> tuple[list[Example], list[Example]]:
    """Split the concatenated legacy train.csv into GLUE train and GLUE dev."""

    expected_rows = contract.train_rows + contract.validation_rows
    if len(rows) != expected_rows:
        raise ValueError(
            f"Legacy train.csv must have {expected_rows} rows, got {len(rows)}."
        )
    train_rows = rows[: contract.train_rows]
    dev_rows = rows[contract.train_rows :]
    for block_name, block in (("train", train_rows), ("dev", dev_rows)):
        if [row.idx for row in block] != list(range(len(block))):
            raise ValueError(
                f"Legacy GLUE {block_name} block must have idx 0..{len(block) - 1} "
                f"(dev restarts at row {contract.train_rows})."
            )
    return (
        [Example(text=row.text, label=row.label) for row in train_rows],
        [Example(text=row.text, label=row.label) for row in dev_rows],
    )


def _keyed(texts: Sequence[str], side: str) -> dict[str, int]:
    positions: dict[str, int] = {}
    for position, text in enumerate(texts):
        key = normalisation_key(text)
        if key in positions:
            raise ValueError(f"Duplicate normalised {side} sentence: {text!r}.")
        positions[key] = position
    return positions


def match_tree_labels(
    glue_texts: Sequence[str], trees: Sequence[Example], split_name: str
) -> list[int]:
    """Return the tree label of every GLUE sentence via a key bijection."""

    glue_keys = _keyed(glue_texts, f"GLUE {split_name}")
    tree_keys = _keyed([tree.text for tree in trees], f"tree {split_name}")
    glue_only = sorted(glue_keys.keys() - tree_keys.keys())
    tree_only = sorted(tree_keys.keys() - glue_keys.keys())
    if glue_only or tree_only:
        raise ValueError(
            f"{split_name}: GLUE and binary tree sentences do not match one-to-one "
            f"({len(glue_texts)} GLUE vs {len(trees)} trees; {len(glue_only)} "
            f"GLUE-only, {len(tree_only)} tree-only). GLUE-only examples: "
            f"{glue_only[:5]}. Tree-only examples: {tree_only[:5]}."
        )
    return [trees[tree_keys[normalisation_key(text)]].label for text in glue_texts]


def verify_dev_labels(dev: Sequence[Example], tree_labels: Sequence[int]) -> None:
    mismatches = [
        example.text
        for example, tree_label in zip(dev, tree_labels, strict=True)
        if example.label != tree_label
    ]
    if mismatches:
        raise ValueError(
            f"{len(mismatches)} GLUE dev labels differ from the tree labels, e.g. "
            f"{mismatches[:5]}."
        )


def audit_partitions(
    train: Sequence[Example], validation: Sequence[Example], test: Sequence[Example]
) -> dict[str, object]:
    """Exact-text overlaps between partitions and duplicates within train."""

    train_texts = {example.text for example in train}
    validation_texts = {example.text for example in validation}
    test_texts = {example.text for example in test}
    train_validation = sorted(train_texts & validation_texts)
    validation_test = sorted(validation_texts & test_texts)
    if train_validation or validation_test:
        raise ValueError(
            "Validation must not share exact text with train or test: "
            f"train∩validation={train_validation[:5]}, "
            f"validation∩test={validation_test[:5]}."
        )
    return {
        "train_validation_overlap": train_validation,
        "train_test_overlap": sorted(train_texts & test_texts),
        "validation_test_overlap": validation_test,
        "train_duplicate_texts": len(train) - len(train_texts),
    }


def render_csv(partition: str, examples: Sequence[Example]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_OUTPUT_COLUMNS)
    for position, example in enumerate(examples):
        writer.writerow((f"{partition}:{position}", example.text, example.label))
    return buffer.getvalue().encode("utf-8")


def deterministic_zip(members: Sequence[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in members:
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = _UNIX_FILE_MODE
            archive.writestr(info, payload, compresslevel=9)
    return buffer.getvalue()


def _label_counts(examples: Sequence[Example]) -> dict[str, int]:
    counts = Counter(example.label for example in examples)
    return {str(label): counts[label] for label in sorted(counts)}


def build_archive(
    legacy_archive: Path, trees_archive: Path, contract: SourceContract
) -> bytes:
    """Return the bytes of the SST-2 official-partitions archive."""

    legacy_bytes = legacy_archive.read_bytes()
    legacy_sha256 = sha256_bytes(legacy_bytes)
    if legacy_sha256 != contract.legacy_sha256:
        raise ValueError(
            f"Legacy archive sha256 mismatch: expected {contract.legacy_sha256}, "
            f"got {legacy_sha256}."
        )
    with zipfile.ZipFile(io.BytesIO(legacy_bytes)) as archive:
        legacy_train = archive.read("sst2/train.csv").decode("utf-8")
        legacy_test = archive.read("sst2/test.csv").decode("utf-8")
    trees_bytes = trees_archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(trees_bytes)) as archive:
        dev_trees = binary_tree_examples(archive.read("trees/dev.txt").decode("utf-8"))
        test_trees = binary_tree_examples(
            archive.read("trees/test.txt").decode("utf-8")
        )

    train, validation = split_glue_train_dev(
        read_legacy_csv(legacy_train, allowed_labels={0, 1}), contract
    )
    verify_dev_labels(
        validation,
        match_tree_labels([example.text for example in validation], dev_trees, "dev"),
    )
    test_rows = read_legacy_csv(legacy_test, allowed_labels={-1})
    if len(test_rows) != contract.test_rows:
        raise ValueError(
            f"Legacy test.csv must have {contract.test_rows} rows, got {len(test_rows)}."
        )
    test_texts = [row.text for row in test_rows]
    test = [
        Example(text=text, label=label)
        for text, label in zip(
            test_texts, match_tree_labels(test_texts, test_trees, "test"), strict=True
        )
    ]
    audit = audit_partitions(train, validation, test)

    partitions = {"train": train, "validation": validation, "test": test}
    members = [
        (f"sst2/{name}.csv", render_csv(name, examples))
        for name, examples in partitions.items()
    ]
    provenance = {
        "protocol_id": SST2_PROTOCOL_ID,
        "sources": {
            "glue_sst2": {
                "description": (
                    "GLUE SST-2 from the legacy repository archive: train.csv is "
                    "GLUE train followed by GLUE dev, test.csv is GLUE test with "
                    "hidden labels (-1)."
                ),
                "url": GLUE_URL,
                "sha256": legacy_sha256,
            },
            "sst_trees": {
                "description": (
                    "Stanford Sentiment Treebank PTB trees; root labels of the "
                    "dev and test trees."
                ),
                "url": TREES_URL,
                "sha256": sha256_bytes(trees_bytes),
            },
        },
        "partitions": {
            "train": {"source": "GLUE SST-2 train (phrases and sentences)"},
            "validation": {"source": "GLUE SST-2 dev (sentences)"},
            "test": {
                "source": (
                    "GLUE SST-2 test sentences labeled from the binary SST test "
                    "trees by normalised-text match"
                )
            },
        },
        "normalisation_rules": list(NORMALISATION_RULES),
        "label_rules": list(LABEL_RULES),
        "row_counts": {name: len(examples) for name, examples in partitions.items()},
        "label_counts": {
            name: _label_counts(examples) for name, examples in partitions.items()
        },
        "audit": audit,
        "members_sha256": {name: sha256_bytes(payload) for name, payload in members},
    }
    provenance_bytes = (
        json.dumps(provenance, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    return deterministic_zip([*members, ("sst2/PROVENANCE.json", provenance_bytes)])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-archive",
        type=Path,
        default=Path("data/sst2-legacy-train-holdout.zip"),
    )
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/sst2.zip"))
    args = parser.parse_args(argv)

    payload = build_archive(args.legacy_archive, args.trees, GLUE_SST2_CONTRACT)
    args.output.write_bytes(payload)
    print(f"{args.output} sha256={sha256_bytes(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
