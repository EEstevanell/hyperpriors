"""Worker-side noise suppression and optional stream capture helpers."""

from __future__ import annotations

import logging
import os
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Iterator

_NOISY_LOGGER_NAMES: tuple[str, ...] = (
    "sklearn",
    "nltk",
    "numpy",
    "scipy",
    "joblib",
    "threadpoolctl",
    "transformers",
    "datasets",
    "huggingface_hub",
    "httpx",
    "httpcore",
    "urllib3",
    "accelerate",
    "peft",
    "torch",
)

_NOISY_WARNING_MODULE_PATTERNS: tuple[str, ...] = (
    r"^sklearn(\.|$)",
    r"^nltk(\.|$)",
    r"^numpy(\.|$)",
    r"^scipy(\.|$)",
    r"^joblib(\.|$)",
    r"^threadpoolctl(\.|$)",
    r"^transformers(\.|$)",
    r"^datasets(\.|$)",
    r"^huggingface_hub(\.|$)",
    r"^httpx(\.|$)",
    r"^httpcore(\.|$)",
    r"^urllib3(\.|$)",
    r"^accelerate(\.|$)",
    r"^peft(\.|$)",
    r"^torch(\.|$)",
)


@contextmanager
def worker_noise_controls() -> Iterator[None]:
    """Reduce third-party warning/log verbosity within a bounded scope."""

    previous_levels: dict[str, int] = {}
    try:
        for name in _NOISY_LOGGER_NAMES:
            logger = logging.getLogger(name)
            previous_levels[name] = logger.level
            logger.setLevel(logging.CRITICAL)

        with warnings.catch_warnings():
            for pattern in _NOISY_WARNING_MODULE_PATTERNS:
                warnings.filterwarnings("ignore", module=pattern)
            yield
    finally:
        for name, level in previous_levels.items():
            logging.getLogger(name).setLevel(level)


@contextmanager
def worker_output_redirect(
    *,
    artifacts_dir: str | None,
    capture: bool,
) -> Iterator[None]:
    """Redirect worker stdout/stderr to opt-in artifact files or /dev/null."""

    out_path: Path | None = None
    err_path: Path | None = None

    if capture and artifacts_dir is not None:
        base = Path(artifacts_dir)
        base.mkdir(parents=True, exist_ok=True)
        out_path = base / "worker.stdout.log"
        err_path = base / "worker.stderr.log"

    stdout_target = out_path or Path(os.devnull)
    stderr_target = err_path or Path(os.devnull)

    with (
        stdout_target.open("a", encoding="utf-8") as out_handle,
        stderr_target.open("a", encoding="utf-8") as err_handle,
        redirect_stdout(out_handle),
        redirect_stderr(err_handle),
    ):
        yield
