"""Install optional HyperGOAL contrib packages.

This script provides a pip-first installation workflow where contrib packages are
installed explicitly and independently from `hypergoal` core.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

try:  # pragma: no cover - import path depends on execution mode.
    from hypergoal.contrib_common.cli import command_exists, run_command
    from hypergoal.contrib_common.deps import (
        assert_no_pip_conflicts_for_conda,
        conda_install_command,
        conda_runtime_command_for_nltk,
        conda_runtime_command_for_sklearn,
        conda_runtime_command_for_transformers,
        editable_install_command,
        pip_command,
        resolve_backend,
        resolve_package_manager,
        torch_install_command,
        validate_backend,
    )
    from hypergoal.contrib_common.paths import repo_root_from_script
except Exception:  # pragma: no cover
    _repo_root = Path(__file__).resolve().parents[1]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from hypergoal.contrib_common.cli import command_exists, run_command
    from hypergoal.contrib_common.deps import (
        assert_no_pip_conflicts_for_conda,
        conda_install_command,
        conda_runtime_command_for_nltk,
        conda_runtime_command_for_sklearn,
        conda_runtime_command_for_transformers,
        editable_install_command,
        pip_command,
        resolve_backend,
        resolve_package_manager,
        torch_install_command,
        validate_backend,
    )
    from hypergoal.contrib_common.paths import repo_root_from_script


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contrib",
        choices=("all", "sklearn", "transformers", "nltk"),
        default="all",
        help="Contrib package(s) to install.",
    )
    parser.add_argument(
        "--manager",
        choices=("auto", "pip", "conda"),
        default="auto",
        help=(
            "Dependency manager for contrib runtime deps. "
            "`auto` prefers conda inside a conda environment."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "cuda", "rocm", "mps"),
        default="auto",
        help="Torch backend used when installing transformers contrib.",
    )
    parser.add_argument(
        "--torch-index-url",
        default=None,
        help="Override the PyTorch wheel index URL used for torch installation.",
    )
    parser.add_argument(
        "--skip-torch",
        action="store_true",
        help="Skip the explicit torch install step for transformers contrib.",
    )
    parser.add_argument(
        "--with-finetune",
        action="store_true",
        help=(
            "Install extra runtime dependencies for transformers fine-tuning wrappers "
            "(PEFT + accelerate)."
        ),
    )
    parser.add_argument(
        "--with-core",
        action="store_true",
        help="Install core `hypergoal` editable package before contribs.",
    )
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used for pip commands.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    repo_root = repo_root_from_script(__file__)
    manager = resolve_package_manager(args.manager)
    backend = resolve_backend(args.backend)
    validate_backend(backend=backend, manager=manager)

    if manager == "conda" and not args.dry_run and not command_exists("conda"):
        raise RuntimeError(
            "Selected `--manager conda` but `conda` was not found in PATH."
        )
    if manager == "conda" and not args.dry_run:
        assert_no_pip_conflicts_for_conda(contrib=args.contrib)

    commands: list[list[str]] = []
    print(f"Selected dependency manager: {manager}")
    print(f"Selected transformers backend: {backend}")

    if args.with_core:
        commands.append(
            editable_install_command(args.python_exe, repo_root, no_deps=False)
        )

    if args.contrib in {"all", "sklearn"}:
        if manager == "conda":
            commands.append(conda_runtime_command_for_sklearn())
            no_deps = True
        else:
            commands.append(
                pip_command(args.python_exe, "install", "scikit-learn>=1.7,<1.8")
            )
            no_deps = True
        commands.append(
            editable_install_command(
                args.python_exe,
                repo_root / "hypergoal_sklearn",
                no_deps=no_deps,
            )
        )

    if args.contrib in {"all", "transformers"}:
        if manager == "conda":
            commands.append(conda_runtime_command_for_transformers(backend))
            if args.with_finetune:
                commands.append(
                    conda_install_command(
                        "peft",
                        "accelerate",
                        channels=("conda-forge",),
                    )
                )
            commands.append(
                editable_install_command(
                    args.python_exe,
                    repo_root / "hypergoal_transformers",
                    no_deps=True,
                )
            )
        else:
            if not args.skip_torch:
                commands.append(
                    torch_install_command(
                        python_exe=args.python_exe,
                        backend=backend,
                        torch_index_url=args.torch_index_url,
                    )
                )
            commands.append(
                pip_command(
                    args.python_exe,
                    "install",
                    "transformers>=4.39",
                )
            )
            if args.with_finetune:
                commands.append(
                    pip_command(
                        args.python_exe,
                        "install",
                        "peft>=0.11",
                        "accelerate>=0.27",
                    )
                )
            commands.append(
                editable_install_command(
                    args.python_exe,
                    repo_root / "hypergoal_transformers",
                    no_deps=True,
                )
            )

    if args.contrib in {"all", "nltk"}:
        if manager == "conda":
            commands.append(conda_runtime_command_for_nltk())
            no_deps = True
        else:
            commands.append(pip_command(args.python_exe, "install", "nltk>=3.8"))
            no_deps = True
        commands.append(
            editable_install_command(
                args.python_exe,
                repo_root / "hypergoal_nltk",
                no_deps=no_deps,
            )
        )

    for command in commands:
        exit_code = run_command(command, dry_run=args.dry_run)
        if exit_code != 0:
            return exit_code

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
