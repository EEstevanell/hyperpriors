"""Run-id validation and run-root lifecycle helpers."""

from __future__ import annotations

import shutil
from pathlib import Path

from hypergoal.config.paths import discover_project_root, resolve_hypergoal_home


def validate_run_id(run_id: str) -> str:
    """Validate run id as a non-empty single path segment."""

    value = run_id.strip()
    if not value:
        raise ValueError("run_id must be a non-empty string.")
    if "/" in value or "\\" in value:
        raise ValueError(
            "run_id must be a single path segment without path separators."
        )
    return value


def validate_safe_delete_target(run_root: Path) -> None:
    """Guard dangerous replacement targets for run directory cleanup."""

    resolved_run_root = run_root.resolve(strict=False)
    hypergoal_home = resolve_hypergoal_home().resolve(strict=False)
    blocked_targets: set[Path] = {
        Path(resolved_run_root.anchor).resolve(strict=False),
        Path.home().resolve(strict=False),
        Path.cwd().resolve(strict=False),
        hypergoal_home,
        (hypergoal_home / "runs").resolve(strict=False),
    }
    project_root = discover_project_root(start_path=Path.cwd())
    if project_root is not None:
        blocked_targets.add(project_root.resolve(strict=False))

    if resolved_run_root in blocked_targets:
        raise ValueError(
            "Refusing to replace dangerous run_root target: "
            f"{resolved_run_root}. Choose a dedicated run directory."
        )


_RUN_ROOT_MARKERS = ("meta", "evidence", "artifacts")


def validate_replaceable_run_root(run_root: Path) -> None:
    """Allow replacing only an empty directory or one that looks like a HyperGOAL run."""

    if not run_root.is_dir():
        raise ValueError(
            f"Refusing to replace run_root that is not a directory: {run_root}."
        )
    if not any(run_root.iterdir()):
        return
    if any((run_root / marker).is_dir() for marker in _RUN_ROOT_MARKERS):
        return
    raise ValueError(
        "Refusing to replace run_root that does not look like a HyperGOAL run "
        f"(no meta/, evidence/ or artifacts/ directory): {run_root}. "
        "Choose a dedicated run directory."
    )


def prepare_run_root(*, run_root: Path, delete_existing: bool) -> Path:
    """Create run root and optionally replace an existing HyperGOAL run directory."""

    resolved_run_root = run_root.resolve(strict=False)
    if resolved_run_root.exists():
        if not delete_existing:
            raise FileExistsError(
                "run_root already exists and delete_existing is disabled: "
                f"{resolved_run_root}"
            )
        validate_safe_delete_target(resolved_run_root)
        validate_replaceable_run_root(resolved_run_root)
        shutil.rmtree(resolved_run_root)
    resolved_run_root.mkdir(parents=True, exist_ok=False)
    return resolved_run_root
