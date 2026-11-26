"""Search-scoped interactive runtime components.

Keep this package init free of eager submodule imports.
Import concrete runtime symbols from explicit submodules to avoid
renderer/runtime circular import chains.
"""

from __future__ import annotations

__all__: list[str] = []
