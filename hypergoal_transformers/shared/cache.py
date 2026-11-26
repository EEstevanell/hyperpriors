"""Shared Hugging Face cache and resilient loading helpers."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile


def cache_dir() -> str:
    """Return the writable cache directory used for Hugging Face downloads."""

    target = Path(tempfile.gettempdir()) / "hypergoal_hf_cache"
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def cache_env() -> dict[str, str]:
    """Return environment variables that force local, writable HF caches."""

    root = Path(cache_dir())
    hub_cache = root / "hub"
    transformers_cache = root / "transformers"
    hub_cache.mkdir(parents=True, exist_ok=True)
    transformers_cache.mkdir(parents=True, exist_ok=True)
    return {
        "HF_HOME": str(root),
        "HF_HUB_CACHE": str(hub_cache),
        "HUGGINGFACE_HUB_CACHE": str(hub_cache),
        "TRANSFORMERS_CACHE": str(transformers_cache),
        "HF_HUB_DISABLE_XET": "1",
    }


def is_recoverable_hf_load_error(exc: Exception) -> bool:
    """Return whether a HF load error is likely fixed by cache controls."""

    if isinstance(exc, PermissionError):
        return True

    message = str(exc).lower()
    tokens = (
        "operation not permitted",
        "permissionerror",
        "check cache directory permissions",
        "to use optimized download using xet storage",
        "hf_xet",
        "read-only file system",
    )
    return any(token in message for token in tokens)


def call_with_cache_controls(factory, *args, **kwargs):
    """Run a loader while forcing writable cache directories."""

    env_patch = cache_env()
    prior_env: dict[str, str | None] = {key: os.environ.get(key) for key in env_patch}
    os.environ.update(env_patch)

    hf_constants = None
    prior_constants: dict[str, object] = {}
    try:
        from huggingface_hub import constants as hf_constants  # type: ignore
    except Exception:
        hf_constants = None

    if hf_constants is not None:
        constant_patch = {
            "HF_HUB_DISABLE_XET": True,
            "HF_HUB_CACHE": env_patch["HF_HUB_CACHE"],
            "HUGGINGFACE_HUB_CACHE": env_patch["HUGGINGFACE_HUB_CACHE"],
        }
        for key, value in constant_patch.items():
            if hasattr(hf_constants, key):
                prior_constants[key] = getattr(hf_constants, key)
                setattr(hf_constants, key, value)

    try:
        return factory(*args, **kwargs)
    finally:
        for key, value in prior_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

        if hf_constants is not None:
            for key, value in prior_constants.items():
                setattr(hf_constants, key, value)


def from_pretrained_with_cache_fallback(factory, *args, **kwargs):
    """Retry HF loaders with local cache controls when permissions fail."""

    initial_kwargs = dict(kwargs)
    initial_kwargs.setdefault("cache_dir", cache_dir())

    try:
        return call_with_cache_controls(factory, *args, **initial_kwargs)
    except Exception as exc:
        if not is_recoverable_hf_load_error(exc):
            raise

        retry_kwargs = dict(kwargs)
        retry_kwargs["cache_dir"] = cache_dir()
        return call_with_cache_controls(factory, *args, **retry_kwargs)
