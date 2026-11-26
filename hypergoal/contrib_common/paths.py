"""Path helpers shared by contrib scripts/builders."""

from __future__ import annotations

from pathlib import Path


def repo_root_from_script(script_file: str | Path) -> Path:
    return Path(script_file).resolve().parents[1]


def generated_file_path(
    module_file: str | Path, *, filename: str = "_generated.py"
) -> Path:
    return Path(module_file).resolve().with_name(filename)


def module_directory(module_file: str | Path) -> Path:
    return Path(module_file).resolve().parent
