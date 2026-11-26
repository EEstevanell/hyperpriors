"""Internal runtime seeding helpers.

This module centralizes how HyperGOAL derives and applies seeds inside the default runtime.
"""

from __future__ import annotations

from hashlib import blake2b
import os
import random

_SEED_MODULUS = 2**32


def _normalize_seed(seed: int) -> int:
    return int(seed) % _SEED_MODULUS


def derive_seed(root_seed: int | None, *labels: object) -> int | None:
    """Derive a stable 32-bit seed from a root seed plus explicit labels."""

    if root_seed is None:
        return None

    if not labels:
        return _normalize_seed(root_seed)

    digest = blake2b(digest_size=8)
    digest.update(str(root_seed).encode("utf-8"))
    for label in labels:
        digest.update(b"\x1f")
        digest.update(type(label).__name__.encode("utf-8"))
        digest.update(b":")
        digest.update(repr(label).encode("utf-8"))
    return int.from_bytes(digest.digest(), byteorder="big") % _SEED_MODULUS


def seed_process(seed: int | None) -> None:
    """Seed process-global RNGs used by the default runtime.

    The function is idempotent and safe to call repeatedly.
    """

    if seed is None:
        return

    normalized = _normalize_seed(seed)
    seed_text = str(normalized)
    os.environ["HYPERGOAL_SEED"] = seed_text
    os.environ["PYTHONHASHSEED"] = seed_text
    random.seed(normalized)

    try:
        import numpy as np

        np.random.seed(normalized)
    except Exception:
        pass

    try:
        import torch

        torch.manual_seed(normalized)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(normalized)
    except Exception:
        pass
