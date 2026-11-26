"""Dependency guards for `hypergoal_transformers`."""

from __future__ import annotations

import importlib
from typing import Callable

DEPENDENCY_IMPORT_TARGETS: tuple[tuple[str, str], ...] = (
    ("einops", "einops"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("sentencepiece", "sentencepiece"),
    ("protobuf", "google.protobuf"),
)

FINETUNE_DEPENDENCY_IMPORT_TARGETS: tuple[tuple[str, str], ...] = (("peft", "peft"),)


def require_dependencies(
    importer: Callable[[str], object] = importlib.import_module,
) -> None:
    """Ensure runtime dependencies are importable.

    Args:
        importer: Injection point for tests.

    Raises:
        ImportError: If one or more required dependencies are missing.
    """

    missing: list[str] = []
    for display_name, import_target in DEPENDENCY_IMPORT_TARGETS:
        try:
            importer(import_target)
        except Exception:
            missing.append(display_name)

    if missing:
        joined = ", ".join(sorted(missing))
        raise ImportError(
            "hypergoal_transformers requires optional dependencies: "
            f"{joined}. Install with `pip install -e ./hypergoal_transformers` "
            "or use "
            "`python scripts/install_contrib.py --contrib transformers --manager "
            "<auto|pip|conda> --backend <cpu|cuda|rocm|mps|auto>`."
        )


def require_finetune_dependencies(
    importer: Callable[[str], object] = importlib.import_module,
) -> None:
    """Ensure fine-tuning dependencies are importable.

    Fine-tuning wrappers live behind an extra dependency surface (e.g. PEFT for LoRA).
    Keeping this separate allows `import hypergoal_transformers` to stay inference-first.
    """

    # Base deps are already required by the package import path, but keep this
    # guard standalone so tests can block deps explicitly.
    require_dependencies(importer=importer)

    missing: list[str] = []
    for display_name, import_target in FINETUNE_DEPENDENCY_IMPORT_TARGETS:
        try:
            importer(import_target)
        except Exception:
            missing.append(display_name)

    if missing:
        joined = ", ".join(sorted(missing))
        raise ImportError(
            "hypergoal_transformers fine-tuning wrappers require optional dependencies: "
            f"{joined}. Install with `pip install -e ./hypergoal_transformers[finetune]`."
        )
