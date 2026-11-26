"""Internal contrib autoload helpers for registry-backed AutoML search."""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from collections.abc import Sequence

AUTOLOAD_CONTRIB_MODULES: tuple[str, ...] = (
    "hypergoal_sklearn",
    "hypergoal_nltk",
    "hypergoal_transformers",
)
AUTOLOAD_SKIPPED_ONCE: set[str] = set()
_AUTOLOAD_SKIP_CONTEXT: dict[str, tuple[str, tuple[str, ...]]] = {}


def autoload_known_contrib_modules(
    modules: Sequence[str] | None = None,
) -> None:
    """Best-effort contrib imports used before registry-backed search-space resolution."""

    resolved_modules = AUTOLOAD_CONTRIB_MODULES if modules is None else modules

    for module_name in resolved_modules:
        if module_name in sys.modules:
            continue
        if module_name in AUTOLOAD_SKIPPED_ONCE:
            prev = _AUTOLOAD_SKIP_CONTEXT.get(module_name)
            now = (os.getcwd(), tuple(sys.path))
            if prev == now:
                continue

        try:
            importlib.import_module(module_name)
            AUTOLOAD_SKIPPED_ONCE.discard(module_name)
            _AUTOLOAD_SKIP_CONTEXT.pop(module_name, None)
        except ModuleNotFoundError:
            AUTOLOAD_SKIPPED_ONCE.add(module_name)
            _AUTOLOAD_SKIP_CONTEXT[module_name] = (os.getcwd(), tuple(sys.path))
            continue
        except Exception as exc:
            AUTOLOAD_SKIPPED_ONCE.add(module_name)
            _AUTOLOAD_SKIP_CONTEXT[module_name] = (os.getcwd(), tuple(sys.path))
            warnings.warn(
                "Contrib autoload skipped "
                f"{module_name}: {exc.__class__.__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
