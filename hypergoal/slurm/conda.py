"""Conda preflight checks for SLURM submission safety."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from hypergoal.slurm.models import SlurmSettings


class CondaPreflightError(RuntimeError):
    """Raised when conda runtime checks fail before job submission."""


def validate_conda_execution(settings: SlurmSettings) -> None:
    """Verify conda executable/env usability and HyperGOAL importability."""

    raw_executable = settings.conda_executable
    # A bare command name such as "conda" is looked up on PATH.
    found_on_path = None if os.sep in raw_executable else shutil.which(raw_executable)
    conda_executable = Path(found_on_path or raw_executable).expanduser()
    if not conda_executable.exists():
        raise CondaPreflightError(
            f"Conda executable does not exist: {conda_executable}."
        )
    if not conda_executable.is_file():
        raise CondaPreflightError(
            f"Conda executable path is not a file: {conda_executable}."
        )
    if not os.access(conda_executable, os.X_OK):
        raise CondaPreflightError(
            f"Conda executable is not executable: {conda_executable}."
        )

    target_args = _resolve_conda_target(settings=settings)
    tokens = [
        str(conda_executable),
        "run",
        *target_args,
        "python",
        "-c",
        "import hypergoal",
    ]

    try:
        completed = subprocess.run(
            tokens,
            check=False,
            capture_output=True,
            text=True,
            env=dict(os.environ),
        )
    except FileNotFoundError as exc:
        raise CondaPreflightError(
            "Unable to execute conda preflight command. "
            f"Conda executable was not found: {conda_executable}."
        ) from exc

    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        stdout = completed.stdout.strip()
        detail = stderr or stdout or "unknown error"
        raise CondaPreflightError(
            'Conda preflight failed for `conda run ... python -c "import hypergoal"`: '
            f"{detail}"
        )


def _resolve_conda_target(*, settings: SlurmSettings) -> list[str]:
    if settings.conda_env is not None:
        return ["-n", settings.conda_env]

    if settings.conda_prefix is not None:
        prefix = Path(settings.conda_prefix).expanduser().resolve(strict=False)
        if not prefix.exists():
            raise CondaPreflightError(f"Conda prefix does not exist: {prefix}.")
        return ["-p", str(prefix)]

    raise CondaPreflightError(
        "Invalid SLURM profile: exactly one of conda_env or conda_prefix must be set."
    )
