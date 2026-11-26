"""Build/check generated wrappers for ``hypergoal_nltk``."""

from __future__ import annotations

from pathlib import Path
import sys


def _load_main():
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from hypergoal_nltk._builder import main

    return main


if __name__ == "__main__":
    raise SystemExit(_load_main()())
