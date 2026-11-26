"""Utilities for validated access to repo-local dataset archives."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import zipfile

from hypergoal.config.paths import resolve_hypergoal_home


@dataclass(frozen=True, slots=True)
class _LocalArchiveSpec:
    zip_name: str
    sha256: str
    required_members: tuple[str, ...]


_LOCAL_ARCHIVE_SPECS: dict[str, _LocalArchiveSpec] = {
    "ag_news": _LocalArchiveSpec(
        zip_name="ag_news.zip",
        sha256="943617ba53e8f8f57c21267a7873c922157f006b0f56b455cf0eb771a826e101",
        required_members=("train.csv", "test.csv"),
    ),
    "liar": _LocalArchiveSpec(
        zip_name="liar.zip",
        sha256="0157a856988e7b350423a3cb90c5100dc6571426c68b689c31c6a9ece426a7ec",
        required_members=("liar/train.csv", "liar/test.csv"),
    ),
    "sst2": _LocalArchiveSpec(
        zip_name="sst2.zip",
        sha256="4f0e977f4c1d9d7c0407d876aa8c0b10911f2ae135c63d3c13d43356ded62e20",
        required_members=(
            "sst2/train.csv",
            "sst2/validation.csv",
            "sst2/test.csv",
            "sst2/PROVENANCE.json",
        ),
    ),
    "trec6": _LocalArchiveSpec(
        zip_name="trec6.zip",
        sha256="1e5a92c0ae1ed08cd5df055e3c66e74826f5d5c811c39f06dde1fc68c5316be6",
        required_members=("train.csv", "test.csv"),
    ),
    "olid": _LocalArchiveSpec(
        zip_name="olid.zip",
        sha256="6e27ed31bbff137249e6effb60d6ef7ccf5797e4de7a4a947862f66cbe8d59c2",
        required_members=("train.csv", "test.csv"),
    ),
    "twenty_newsgroups": _LocalArchiveSpec(
        zip_name="twenty_newsgroups.zip",
        sha256="34c86f961a8b055285660aca0cb0311d5f2abe3bd421a8ec88959062a76cb755",
        required_members=("train.csv", "test.csv"),
    ),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _hypergoal_home() -> Path:
    return resolve_hypergoal_home(start_path=_repo_root())


def _archive_spec(dataset_name: str) -> _LocalArchiveSpec:
    try:
        return _LOCAL_ARCHIVE_SPECS[dataset_name]
    except KeyError as exc:
        known = ", ".join(sorted(_LOCAL_ARCHIVE_SPECS))
        raise ValueError(
            f"Unsupported local dataset {dataset_name!r}. Known datasets: {known}."
        ) from exc


def _archive_path(dataset_name: str) -> Path:
    spec = _archive_spec(dataset_name)
    return _repo_root() / "data" / spec.zip_name


def _extracted_root(dataset_name: str) -> Path:
    return _hypergoal_home() / "data" / dataset_name / "archive_contents"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_local_dataset_archive(dataset_name: str) -> None:
    """Validate that one checked-in dataset archive exists and matches the pinned contract."""

    spec = _archive_spec(dataset_name)
    archive_path = _archive_path(dataset_name)
    if not archive_path.exists():
        raise FileNotFoundError(
            f"Missing local dataset archive for {dataset_name!r}: {archive_path}."
        )

    digest = _sha256(archive_path)
    if digest != spec.sha256:
        raise RuntimeError(
            f"Local dataset archive hash mismatch for {dataset_name!r}: "
            f"expected {spec.sha256}, got {digest}."
        )

    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = set(archive.namelist())
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"Local dataset archive for {dataset_name!r} is not a valid zip: {archive_path}."
        ) from exc

    missing = [name for name in spec.required_members if name not in members]
    if missing:
        raise RuntimeError(
            f"Local dataset archive for {dataset_name!r} is missing required members: "
            f"{', '.join(missing)}."
        )


def ensure_local_dataset_extracted(dataset_name: str) -> Path:
    """Extract one validated archive into the HyperGOAL workspace and return its root."""

    validate_local_dataset_archive(dataset_name)
    archive_path = _archive_path(dataset_name)
    extracted_root = _extracted_root(dataset_name)
    spec = _archive_spec(dataset_name)

    if all((extracted_root / member).exists() for member in spec.required_members):
        return extracted_root

    if extracted_root.exists():
        shutil.rmtree(extracted_root)
    extracted_root.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(extracted_root)
    except Exception as exc:
        shutil.rmtree(extracted_root, ignore_errors=True)
        raise RuntimeError(
            f"Failed to extract local dataset archive for {dataset_name!r}: {archive_path}."
        ) from exc

    missing = [
        name for name in spec.required_members if not (extracted_root / name).exists()
    ]
    if missing:
        shutil.rmtree(extracted_root, ignore_errors=True)
        raise RuntimeError(
            f"Extracted dataset for {dataset_name!r} is missing expected files: "
            f"{', '.join(missing)}."
        )
    return extracted_root
