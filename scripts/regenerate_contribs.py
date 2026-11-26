"""Regenerate or check generated wrappers for HyperGOAL contrib packages."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

try:  # pragma: no cover - import path depends on execution mode.
    from hypergoal.contrib_common.cli import run_command
    from hypergoal.contrib_common.codegen import build_regeneration_commands
    from hypergoal.contrib_common.paths import repo_root_from_script
except Exception:  # pragma: no cover
    _repo_root = Path(__file__).resolve().parents[1]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from hypergoal.contrib_common.cli import run_command
    from hypergoal.contrib_common.codegen import build_regeneration_commands
    from hypergoal.contrib_common.paths import repo_root_from_script


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contrib",
        choices=("all", "sklearn", "transformers", "nltk"),
        default="all",
        help="Contrib package(s) to regenerate/check.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if generated wrappers are stale.",
    )
    parser.add_argument(
        "--discover",
        dest="sklearn_discover",
        action="store_true",
        help="Enable sklearn discovery mode (default).",
    )
    parser.add_argument(
        "--curated-only",
        dest="sklearn_discover",
        action="store_false",
        help="Use curated-only mode for sklearn generation.",
    )
    parser.add_argument(
        "--max-wrappers",
        type=int,
        default=None,
        help="Max discovered sklearn wrappers in discovery mode (default: unlimited).",
    )
    parser.add_argument(
        "--nltk-discover",
        dest="nltk_discover",
        action="store_true",
        help="Enable nltk discovery mode (default).",
    )
    parser.add_argument(
        "--nltk-curated-only",
        dest="nltk_discover",
        action="store_false",
        help="Use curated-only mode for nltk generation.",
    )
    parser.add_argument(
        "--nltk-max-wrappers",
        type=int,
        default=None,
        help="Max discovered nltk wrappers in discovery mode (default: unlimited).",
    )
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used for generation commands.",
    )
    parser.set_defaults(sklearn_discover=True, nltk_discover=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    repo_root = repo_root_from_script(__file__)
    commands = build_regeneration_commands(
        contrib=args.contrib,
        python_exe=args.python_exe,
        repo_root=repo_root,
        check=args.check,
        sklearn_discover=args.sklearn_discover,
        sklearn_max_wrappers=args.max_wrappers,
        nltk_discover=args.nltk_discover,
        nltk_max_wrappers=args.nltk_max_wrappers,
    )

    for command in commands:
        exit_code = run_command(command, cwd=repo_root)
        if exit_code != 0:
            return exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
