"""Tests for run-root replacement rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.api.runtime.run_paths import prepare_run_root


def test_prepare_run_root_replaces_empty_directory(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()

    assert prepare_run_root(run_root=run_root, delete_existing=True) == run_root
    assert run_root.is_dir()


def test_prepare_run_root_replaces_existing_run_directory(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    (run_root / "meta").mkdir(parents=True)
    (run_root / "meta" / "run.json").write_text("{}", encoding="utf-8")

    prepare_run_root(run_root=run_root, delete_existing=True)

    assert run_root.is_dir()
    assert not any(run_root.iterdir())


def test_prepare_run_root_refuses_non_run_directory(tmp_path: Path) -> None:
    run_root = tmp_path / "notes"
    run_root.mkdir()
    keep = run_root / "keep.txt"
    keep.write_text("user data", encoding="utf-8")

    with pytest.raises(ValueError, match="does not look like a HyperGOAL run") as info:
        prepare_run_root(run_root=run_root, delete_existing=True)

    assert str(run_root) in str(info.value)
    assert keep.read_text(encoding="utf-8") == "user data"
