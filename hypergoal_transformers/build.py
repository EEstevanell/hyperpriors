"""Build entrypoint for regenerating transformers contrib wrappers."""

from __future__ import annotations

if __package__ in {None, ""}:  # pragma: no cover - script execution path
    from catalog.builder import main
else:  # pragma: no cover
    from hypergoal_transformers.catalog.builder import main

if __name__ == "__main__":
    raise SystemExit(main())
