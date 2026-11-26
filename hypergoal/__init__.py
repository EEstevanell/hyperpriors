"""HyperGOAL - AutoML system main package."""

from __future__ import annotations

import os


def _configure_runtime_environment() -> None:
    """Apply stable runtime defaults for optional third-party integrations.

    Hugging Face Hub can opportunistically route downloads through Xet storage if it
    detects `hf_xet` metadata in the environment. Some environments end up with
    stale metadata but no importable `hf_xet` module, which raises runtime errors
    during dataset/model download. Defaulting this flag to disabled keeps HyperGOAL
    examples and integrations deterministic unless users explicitly opt in.
    """

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


_configure_runtime_environment()
