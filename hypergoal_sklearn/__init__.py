"""sklearn contrib algorithms for HyperGOAL.

Importing this package triggers algorithm registration via `@algorithm`.
"""

from __future__ import annotations

# pyright: reportUnsupportedDunderAll=false

try:
    import sklearn as _sklearn  # noqa: F401
except Exception as e:  # pragma: no cover
    raise ImportError(
        "hypergoal_sklearn requires scikit-learn. Install it separately."
    ) from e

from hypergoal_sklearn._generated import *  # noqa: F403,E402
from hypergoal_sklearn._generated import __all__ as _generated_all  # noqa: E402
from hypergoal_sklearn._manual import *  # noqa: F403,E402
from hypergoal_sklearn._manual import __all__ as _manual_all  # noqa: E402

__all__ = [*_generated_all, *_manual_all]
