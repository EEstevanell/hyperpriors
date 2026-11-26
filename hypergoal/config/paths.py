"""Filesystem path resolution for user/project HyperGOAL config files."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

ENV_HYPERGOAL_HOME = "HYPERGOAL_HOME"


@dataclass(frozen=True, slots=True)
class ConfigPaths:
    """Resolved filesystem paths for config scopes."""

    user_config_path: Path
    project_root: Path | None
    project_config_path: Path | None


def discover_project_root(*, start_path: Path | None = None) -> Path | None:
    """Discover project root by walking up to nearest `pyproject.toml` or `.hypergoal`."""

    start = (start_path or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").exists() or (
            candidate / ".hypergoal"
        ).exists():
            return candidate
    return None


def resolve_user_config_path(*, home: Path | None = None) -> Path:
    """Resolve user-scope config path across platforms."""

    home_dir = (home or Path.home()).expanduser()

    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "HyperGOAL" / "config.json"
        return home_dir / "AppData" / "Roaming" / "HyperGOAL" / "config.json"

    return home_dir / ".config" / "hypergoal" / "config.json"


def build_config_paths(*, start_path: Path | None = None) -> ConfigPaths:
    """Build scoped config paths from cwd (or explicit start path)."""

    project_root = discover_project_root(start_path=start_path)
    project_path = None
    if project_root is not None:
        project_path = project_root / ".hypergoal" / "config.json"

    return ConfigPaths(
        user_config_path=resolve_user_config_path(),
        project_root=project_root,
        project_config_path=project_path,
    )


def resolve_hypergoal_home(*, start_path: Path | None = None) -> Path:
    """Resolve the HyperGOAL workspace root directory (`.../.hypergoal`).

    Priority:
    1) `HYPERGOAL_HOME` environment variable
    2) parent directory of the importable `hypergoal` package if it looks like a repo root
       (contains `pyproject.toml` and `hypergoal/`)
    3) project root discovered from cwd/start_path (`pyproject.toml` or `.hypergoal`)
    4) fallback to `<start_path or cwd>/.hypergoal`
    """

    env_value = os.environ.get(ENV_HYPERGOAL_HOME)
    if env_value:
        return Path(env_value).expanduser().resolve(strict=False)

    try:
        import hypergoal as hypergoal_pkg

        pkg_file = getattr(hypergoal_pkg, "__file__", None)
        if isinstance(pkg_file, str) and pkg_file:
            pkg_dir = Path(pkg_file).resolve(strict=False).parent
            repo_root = pkg_dir.parent
            if (repo_root / "pyproject.toml").exists() and (
                repo_root / "hypergoal"
            ).is_dir():
                return (repo_root / ".hypergoal").resolve(strict=False)
    except Exception:
        pass

    project_root = discover_project_root(start_path=start_path)
    if project_root is not None:
        return (project_root / ".hypergoal").resolve(strict=False)

    base = (start_path or Path.cwd()).resolve(strict=False)
    return (base / ".hypergoal").resolve(strict=False)


__all__ = [
    "ENV_HYPERGOAL_HOME",
    "ConfigPaths",
    "build_config_paths",
    "discover_project_root",
    "resolve_hypergoal_home",
    "resolve_user_config_path",
]
