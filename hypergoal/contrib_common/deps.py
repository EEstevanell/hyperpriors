"""Dependency and backend helpers for contrib installation workflows."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
import subprocess

from .cli import command_exists, probe_command_ok

Backend = str
PackageManager = str


def pip_command(python_exe: str, *args: str) -> list[str]:
    return [python_exe, "-m", "pip", *args]


def conda_command(*args: str) -> list[str]:
    return ["conda", *args]


def conda_install_command(*packages: str, channels: tuple[str, ...]) -> list[str]:
    command = conda_command("install", "-y")
    for channel in channels:
        command.extend(["-c", channel])
    command.extend(packages)
    return command


def resolve_package_manager(requested: PackageManager) -> PackageManager:
    if requested != "auto":
        return requested

    if os.environ.get("CONDA_PREFIX") and command_exists("conda"):
        return "conda"
    return "pip"


def resolve_backend(requested: Backend) -> Backend:
    if requested != "auto":
        return requested

    system = platform.system()
    if system == "Darwin":
        return "mps"
    if probe_command_ok("nvidia-smi", "-L"):
        return "cuda"
    if system == "Linux" and (
        probe_command_ok("rocminfo") or Path("/opt/rocm").exists()
    ):
        return "rocm"
    return "cpu"


def validate_backend(*, backend: Backend, manager: PackageManager) -> None:
    system = platform.system()
    if backend == "mps" and system != "Darwin":
        raise ValueError("Backend 'mps' is supported only on macOS.")
    if backend == "rocm" and system != "Linux":
        raise ValueError("Backend 'rocm' is supported only on Linux.")
    if backend == "cuda" and system not in {"Linux", "Windows"}:
        raise ValueError("Backend 'cuda' is supported on Linux and Windows.")
    if backend == "rocm" and manager == "conda":
        raise ValueError(
            "ROCm backend is not supported by conda install mode in this helper. "
            "Use `--manager pip --backend rocm`."
        )


def default_torch_index_url(backend: Backend) -> str | None:
    if backend == "cpu":
        return "https://download.pytorch.org/whl/cpu"
    if backend == "cuda":
        return "https://download.pytorch.org/whl/cu124"
    if backend == "rocm":
        return "https://download.pytorch.org/whl/rocm6.2.4"
    return None


def torch_install_command(
    *,
    python_exe: str,
    backend: Backend,
    torch_index_url: str | None,
) -> list[str]:
    command = pip_command(python_exe, "install", "torch")
    index_url = torch_index_url or default_torch_index_url(backend)
    if index_url is not None:
        command.extend(["--index-url", index_url])
    return command


def conda_pypi_packages() -> set[str]:
    """Return packages currently tracked by conda as pip-installed (`pypi`)."""

    if not command_exists("conda"):
        return set()

    result = subprocess.run(
        ["conda", "list", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return set()

    try:
        rows = json.loads(result.stdout)
    except Exception:
        return set()

    pypi_names: set[str] = set()
    for row in rows:
        if isinstance(row, dict) and row.get("channel") == "pypi":
            name = row.get("name")
            if isinstance(name, str):
                pypi_names.add(name)
    return pypi_names


def assert_no_pip_conflicts_for_conda(*, contrib: str) -> None:
    pypi = conda_pypi_packages()
    if not pypi:
        return

    needed: set[str] = set()
    if contrib in {"all", "sklearn"}:
        needed.add("scikit-learn")
    if contrib in {"all", "transformers"}:
        needed.update({"torch", "transformers"})
    if contrib in {"all", "nltk"}:
        needed.add("nltk")

    conflicts = sorted(name for name in needed if name in pypi)
    if not conflicts:
        return

    joined = ", ".join(conflicts)
    raise RuntimeError(
        "Conda-safe install aborted because these runtime deps are pip-managed in "
        f"this environment: {joined}. Recreate the environment or remove them "
        "before using `--manager conda`."
    )


def editable_install_command(
    python_exe: str, package_path: Path, *, no_deps: bool
) -> list[str]:
    command = pip_command(python_exe, "install", "-e", str(package_path))
    if no_deps:
        command.append("--no-deps")
    return command


def conda_runtime_command_for_sklearn() -> list[str]:
    return conda_install_command("scikit-learn>=1.7,<1.8", channels=("conda-forge",))


def conda_runtime_command_for_transformers(backend: Backend) -> list[str]:
    if backend in {"cpu", "mps"}:
        return conda_install_command(
            "pytorch",
            "transformers",
            channels=("conda-forge",),
        )
    if backend == "cuda":
        return conda_install_command(
            "pytorch",
            "pytorch-cuda=12.4",
            "transformers",
            channels=("pytorch", "nvidia", "conda-forge"),
        )
    raise ValueError(f"Unsupported backend for conda runtime install: {backend}")


def conda_runtime_command_for_nltk() -> list[str]:
    return conda_install_command("nltk", channels=("conda-forge",))
