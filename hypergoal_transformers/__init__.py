"""transformers contrib algorithms for HyperGOAL.

Importing this package triggers algorithm registration via `@algorithm`.
"""

from __future__ import annotations

# pyright: reportUnsupportedDunderAll=false

import importlib
import sys

from hypergoal.core.registry import get_registry
from hypergoal_transformers._deps import require_dependencies

require_dependencies()

from hypergoal_transformers.catalog.generated.aggregate import *  # noqa: F403,E402
from hypergoal_transformers.catalog.generated.aggregate import (  # noqa: E402
    __all__ as _generated_all,
)
from hypergoal_transformers.inference import *  # noqa: F403,E402
from hypergoal_transformers.inference import __all__ as _manual_all  # noqa: E402
from hypergoal_transformers._deps import require_finetune_dependencies  # noqa: E402

TASK_TO_TAG = {
    "embedding": "embedding",
    "text-generation": "text-generation",
    "text-generation-conditional": "text-generation-conditional",
}


def list_wrappers(
    *,
    include_heavy: bool = False,
    tasks: set[str] | None = None,
) -> list[type]:
    """List registered transformers wrappers with optional heavy/task filtering."""

    allowed_tags: set[str] | None = None
    if tasks is not None:
        allowed_tags = set()
        for task in tasks:
            tag = TASK_TO_TAG.get(task)
            if tag is not None:
                allowed_tags.add(tag)

    if allowed_tags is not None and not allowed_tags:
        return []

    wrappers: list[type] = []
    for entry in get_registry().values():
        tags = set(entry.tags)
        if "transformers" not in tags:
            continue
        if not include_heavy and "heavy" in tags:
            continue
        if allowed_tags is not None and tags.isdisjoint(allowed_tags):
            continue
        wrappers.append(entry.cls)

    return sorted(wrappers, key=lambda cls: cls.__name__)


def register_finetune_wrappers() -> None:
    """Register fine-tuning wrappers (requires extra deps like PEFT).

    By default `import hypergoal_transformers` registers inference-first wrappers only.
    Call this helper (or `import hypergoal_transformers.finetune`) to add trainable algorithms.
    """

    require_finetune_dependencies()
    registry = get_registry()
    required_names = (
        "HFTextClassifierFineTuneFull",
        "HFTextGeneratorFineTuneFull",
        "HFTextGeneratorConditionalFineTuneFull",
    )
    if all(name in registry for name in required_names):
        return

    module_names = (
        "hypergoal_transformers.finetune.classifier",
        "hypergoal_transformers.finetune.causal_lm",
        "hypergoal_transformers.finetune.seq2seq",
        "hypergoal_transformers.finetune",
    )
    for module_name in module_names:
        sys.modules.pop(module_name, None)
    importlib.import_module("hypergoal_transformers.finetune")


__all__ = [*_generated_all, *_manual_all, "list_wrappers", "register_finetune_wrappers"]
