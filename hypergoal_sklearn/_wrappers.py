"""Compatibility exports for legacy imports.

Use `hypergoal_sklearn._generated` and `hypergoal_sklearn._manual` directly for new code.
"""

from __future__ import annotations

# pyright: reportUnsupportedDunderAll=false

from hypergoal_sklearn._generated import *  # noqa: F403
from hypergoal_sklearn._generated import __all__ as _generated_all
from hypergoal_sklearn._manual import *  # noqa: F403
from hypergoal_sklearn._manual import __all__ as _manual_all

__all__ = [*_generated_all, *_manual_all]
