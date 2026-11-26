"""NLTK contrib algorithms for HyperGOAL.

Importing this package registers NLTK wrappers via ``@algorithm``.
NLTK resources are resolved lazily on first wrapper use.
"""

from __future__ import annotations

# pyright: reportMissingImports=false, reportUnsupportedDunderAll=false

from collections.abc import Sequence
from pathlib import Path
import os

try:
    import nltk
except Exception as e:  # pragma: no cover
    raise ImportError(
        "hypergoal_nltk requires nltk. Install it separately (e.g. `pip install nltk`)."
    ) from e

from hypergoal_nltk._generated import *  # noqa: F403,E402
from hypergoal_nltk._generated import __all__ as _generated_all  # noqa: E402
from hypergoal_nltk._manual import *  # noqa: F403,E402
from hypergoal_nltk._manual import __all__ as _manual_all  # noqa: E402

CONTRIB_NAME = "nltk"


def _hypergoal_home() -> Path:
    """Resolve HyperGOAL home directory for contrib state.

    Precedence:
    1) `HYPERGOAL_HOME` env var (if set)
    2) `~/.hypergoal` (default)
    3) `./.hypergoal` if the home directory is not writable (common in sandboxes)
    """

    raw = os.environ.get("HYPERGOAL_HOME")
    if raw is not None and raw.strip():
        return Path(raw).expanduser()

    home = Path.home() / ".hypergoal"
    try:
        home.mkdir(parents=True, exist_ok=True)
        return home
    except PermissionError:
        # Fall back to a workspace-local home when the actual HOME is read-only.
        return Path(".hypergoal")


DATA_PATH = _hypergoal_home() / "contrib" / CONTRIB_NAME / "data"

_RESOURCE_LOCATIONS: dict[str, tuple[str, ...]] = {
    # NLTK commonly stores this corpus as `wordnet.zip` (without an extracted dir).
    "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
    "sentiwordnet": ("corpora/sentiwordnet",),
    "punkt": ("tokenizers/punkt",),
    "punkt_tab": ("tokenizers/punkt_tab",),
    "averaged_perceptron_tagger": (
        "taggers/averaged_perceptron_tagger",
        "taggers/averaged_perceptron_tagger_eng",
    ),
    "maxent_ne_chunker": (
        "chunkers/maxent_ne_chunker",
        "chunkers/maxent_ne_chunker_tab",
    ),
    "words": ("corpora/words",),
    "rslp": ("stemmers/rslp",),
    "stopwords": ("corpora/stopwords",),
}

_REQUIRED_RESOURCES: tuple[str, ...] = tuple(_RESOURCE_LOCATIONS)
_READY_RESOURCE_CACHE: set[str] = set()


def _auto_download_enabled() -> bool:
    raw = os.environ.get("HYPERGOAL_NLTK_AUTO_DOWNLOAD", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _add_data_path() -> None:
    if DATA_PATH.exists() and str(DATA_PATH) not in nltk.data.path:
        nltk.data.path.insert(0, str(DATA_PATH))
        return
    if str(DATA_PATH) not in nltk.data.path:
        nltk.data.path.insert(0, str(DATA_PATH))


def _resource_present(name: str) -> bool:
    for locator in _RESOURCE_LOCATIONS.get(name, (name,)):
        try:
            nltk.data.find(locator)
            return True
        except LookupError:
            continue
    return False


def _resolve_resource_names(resource_names: Sequence[str] | None) -> tuple[str, ...]:
    if resource_names is None or len(resource_names) == 0:
        return _REQUIRED_RESOURCES

    unknown = [name for name in resource_names if name not in _RESOURCE_LOCATIONS]
    if unknown:
        joined = ", ".join(sorted(unknown))
        raise ValueError(
            f"Unknown NLTK resource names: {joined}. "
            f"Known names: {', '.join(sorted(_RESOURCE_LOCATIONS))}."
        )
    return tuple(resource_names)


def _missing_resources(resource_names: Sequence[str]) -> list[str]:
    return [name for name in resource_names if not _resource_present(name)]


def download(*resource_names: str) -> dict[str, bool]:
    """Download required NLTK resources to HyperGOAL contrib data path."""

    requested = _resolve_resource_names(resource_names)
    DATA_PATH.mkdir(parents=True, exist_ok=True)
    nltk.download(
        list(requested),
        download_dir=str(DATA_PATH),
        quiet=True,
        raise_on_error=False,
    )
    return status(*requested)


def status(*resource_names: str) -> dict[str, bool]:
    """Return readiness status per required NLTK resource."""

    requested = _resolve_resource_names(resource_names)
    return {name: _resource_present(name) for name in requested}


def ensure_resources(*resource_names: str) -> dict[str, bool]:
    """Ensure NLTK resources exist locally, downloading lazily when allowed."""

    requested = _resolve_resource_names(resource_names)
    pending = [name for name in requested if name not in _READY_RESOURCE_CACHE]
    if not pending:
        return {name: True for name in requested}

    missing = _missing_resources(pending)
    if not missing:
        _READY_RESOURCE_CACHE.update(pending)
        return {name: True for name in requested}

    if not _auto_download_enabled():
        joined = ", ".join(missing)
        raise ImportError(
            "hypergoal_nltk requires NLTK data resources that are missing: "
            f'{joined}. Run `python -c "import hypergoal_nltk; hypergoal_nltk.download()"` '
            "or enable auto-download with HYPERGOAL_NLTK_AUTO_DOWNLOAD=1."
        )

    download(*missing)
    missing = _missing_resources(pending)
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            "hypergoal_nltk requires NLTK data resources that are missing: "
            f'{joined}. Run `python -c "import hypergoal_nltk; hypergoal_nltk.download()"` '
            "or set HYPERGOAL_NLTK_AUTO_DOWNLOAD=1 with network access."
        )

    _READY_RESOURCE_CACHE.update(pending)
    return {name: True for name in requested}


def _ensure_resources_ready() -> None:
    missing = _missing_resources(_REQUIRED_RESOURCES)
    if not missing:
        _READY_RESOURCE_CACHE.update(_REQUIRED_RESOURCES)
        return

    if not _auto_download_enabled():
        return

    download(*missing)
    missing = _missing_resources(_REQUIRED_RESOURCES)

    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            "hypergoal_nltk requires NLTK data resources that are missing: "
            f'{joined}. Run `python -c "import hypergoal_nltk; hypergoal_nltk.download()"` '
            "or set HYPERGOAL_NLTK_AUTO_DOWNLOAD=1 with network access."
        )


_add_data_path()

__all__ = [
    *_generated_all,
    *_manual_all,
    "download",
    "status",
    "ensure_resources",
    "DATA_PATH",
]
