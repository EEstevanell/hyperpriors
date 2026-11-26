"""CLI and filesystem helpers for runnable examples."""

from __future__ import annotations

import argparse
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from hypergoal.config.paths import discover_project_root, resolve_hypergoal_home

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

ENV_RUN_ROOT_OVERRIDE = "HYPERGOAL_EXAMPLES_RUN_ROOT_OVERRIDE"
ENV_OUTPUT_DIR_OVERRIDE = "HYPERGOAL_EXAMPLES_OUTPUT_DIR_OVERRIDE"
ENV_REPLACE_EXISTING = "HYPERGOAL_EXAMPLES_REPLACE_EXISTING"
ENV_ENFORCE_SAFE_DELETE = "HYPERGOAL_EXAMPLES_ENFORCE_SAFE_DELETE"


def _validate_run_id(run_id: str) -> str:
    value = run_id.strip()
    if not value:
        raise ValueError("run_id must be a non-empty string.")
    if "/" in value or "\\" in value:
        raise ValueError(
            "run_id must be a single path segment without path separators."
        )
    return value


def parse_example_run_id(
    *, default_run_id: str, argv: Sequence[str] | None = None
) -> str:
    """Parse a user-provided run identifier for examples."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-id",
        "--run-name",
        dest="run_id",
        default=default_run_id,
        help="Run identifier used for the output folder name.",
    )
    args = parser.parse_args(argv)
    return _validate_run_id(args.run_id)


def resolve_example_run_root(*, run_id: str, output_dir: Path | None = None) -> Path:
    """Resolve deterministic run root honoring CLI override environment.

    If no override is supplied and output_dir is None, defaults to
    `<HYPERGOAL_HOME>/runs` (or a project/cwd scoped fallback).
    """

    normalized_run_id = _validate_run_id(run_id)
    run_root_override = _read_optional_path_env(ENV_RUN_ROOT_OVERRIDE)
    if run_root_override is not None:
        return run_root_override

    output_override = _read_optional_path_env(ENV_OUTPUT_DIR_OVERRIDE)
    selected_output_dir = (
        output_override
        if output_override is not None
        else (output_dir or (resolve_hypergoal_home() / "runs"))
    )
    return (selected_output_dir / normalized_run_id).resolve(strict=False)


def validate_safe_replace_target(run_root: Path) -> None:
    """Reject dangerous deletion targets for overwrite workflows."""

    resolved_run_root = run_root.resolve(strict=False)
    root_path = Path(resolved_run_root.anchor).resolve(strict=False)
    home_path = Path.home().resolve(strict=False)
    cwd_path = Path.cwd().resolve(strict=False)

    blocked_targets: set[Path] = {root_path, home_path, cwd_path}
    project_root = discover_project_root(start_path=cwd_path)
    if project_root is not None:
        blocked_targets.add(project_root.resolve(strict=False))

    if resolved_run_root in blocked_targets:
        raise ValueError(
            "Refusing to replace dangerous run_root target: "
            f"{resolved_run_root}. Choose a dedicated run directory."
        )


def prepare_example_run_root(*, run_id: str, output_dir: Path | None = None) -> Path:
    """Create a clean run directory for examples, replacing any previous run."""

    normalized_run_id = _validate_run_id(run_id)
    run_root = resolve_example_run_root(run_id=normalized_run_id, output_dir=output_dir)
    replace_existing = _read_bool_env(ENV_REPLACE_EXISTING, default=True)
    enforce_safe_delete = _read_bool_env(ENV_ENFORCE_SAFE_DELETE, default=False)

    if run_root.exists():
        if not replace_existing:
            raise FileExistsError(
                f"run_root already exists and replacement is disabled: {run_root}"
            )
        if enforce_safe_delete:
            validate_safe_replace_target(run_root)
            print(f"Replacing existing run_root: {run_root.resolve(strict=False)}")
        shutil.rmtree(run_root)

    run_root.mkdir(parents=True, exist_ok=False)
    return run_root.resolve(strict=False)


def _read_optional_path_env(name: str) -> Path | None:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return None
    candidate = raw_value.strip()
    if not candidate:
        return None
    return Path(candidate).expanduser().resolve(strict=False)


def _read_bool_env(name: str, *, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Environment variable {name} must be one of "
        f"{sorted(_TRUE_VALUES | _FALSE_VALUES)}."
    )


__all__ = [
    "ENV_ENFORCE_SAFE_DELETE",
    "ENV_OUTPUT_DIR_OVERRIDE",
    "ENV_REPLACE_EXISTING",
    "ENV_RUN_ROOT_OVERRIDE",
    "parse_example_run_id",
    "prepare_example_run_root",
    "resolve_example_run_root",
    "validate_safe_replace_target",
]
