"""Code-generation helpers for contrib builders/scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

ContribName = Literal["all", "sklearn", "transformers", "nltk"]


def format_with_black(source: str) -> str:
    try:  # pragma: no cover - optional dependency.
        import black
    except Exception:  # pragma: no cover
        return source

    try:
        return black.format_str(source, mode=black.Mode())
    except Exception:  # pragma: no cover
        return source


def check_generated_file(
    target: Path,
    generated: str,
    *,
    stale_message: str,
    up_to_date_message: str,
) -> int:
    if not target.exists():
        print(f"Missing generated file: {target}")
        return 1
    current = target.read_text(encoding="utf-8")
    if current != generated:
        print(stale_message)
        return 1
    print(up_to_date_message)
    return 0


def build_regeneration_commands(
    *,
    contrib: ContribName,
    python_exe: str,
    repo_root: Path,
    check: bool,
    sklearn_discover: bool,
    sklearn_max_wrappers: int | None,
    nltk_discover: bool,
    nltk_max_wrappers: int | None,
) -> list[list[str]]:
    commands: list[list[str]] = []

    if contrib in {"all", "sklearn"}:
        sklearn = [python_exe, str(repo_root / "hypergoal_sklearn" / "build.py")]
        if check:
            sklearn.append("--check")
        if sklearn_discover:
            sklearn.append("--discover")
            if sklearn_max_wrappers is not None:
                sklearn.extend(["--max-wrappers", str(sklearn_max_wrappers)])
        else:
            sklearn.append("--curated-only")
        commands.append(sklearn)

    if contrib in {"all", "transformers"}:
        transformers = [
            python_exe,
            str(repo_root / "hypergoal_transformers" / "build.py"),
        ]
        if check:
            transformers.append("--check")
        commands.append(transformers)

    if contrib in {"all", "nltk"}:
        nltk = [python_exe, str(repo_root / "hypergoal_nltk" / "build.py")]
        if check:
            nltk.append("--check")
        if nltk_discover:
            nltk.append("--discover")
            if nltk_max_wrappers is not None:
                nltk.extend(["--max-wrappers", str(nltk_max_wrappers)])
        else:
            nltk.append("--curated-only")
        commands.append(nltk)

    return commands
