"""CLI helpers shared by contrib scripts."""

from __future__ import annotations

from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Sequence


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(token) for token in command)


def print_command(command: Sequence[str]) -> None:
    print(f"$ {format_command(command)}")


def run_command(
    command: Sequence[str], *, cwd: Path | None = None, dry_run: bool = False
) -> int:
    args = list(command)
    print_command(args)
    if dry_run:
        return 0

    result = subprocess.run(args, cwd=cwd, check=False)
    return int(result.returncode)


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def probe_command_ok(*command: str) -> bool:
    if not command:
        return False
    if not command_exists(command[0]):
        return False

    try:
        result = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return False

    return result.returncode == 0
