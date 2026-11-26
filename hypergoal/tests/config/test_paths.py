from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.config.paths import ENV_HYPERGOAL_HOME, resolve_hypergoal_home


def test_resolve_hypergoal_home_prefers_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(ENV_HYPERGOAL_HOME, str(tmp_path / "workspace"))
    assert resolve_hypergoal_home() == (tmp_path / "workspace").resolve(strict=False)


def test_resolve_hypergoal_home_defaults_to_package_parent_when_repo_layout_present(
    monkeypatch,
) -> None:
    monkeypatch.delenv(ENV_HYPERGOAL_HOME, raising=False)

    import hypergoal as hypergoal_pkg

    pkg_file = getattr(hypergoal_pkg, "__file__", None)
    assert isinstance(pkg_file, str) and pkg_file
    pkg_dir = Path(pkg_file).resolve(strict=False).parent
    repo_root = pkg_dir.parent

    if not (
        (repo_root / "pyproject.toml").exists() and (repo_root / "hypergoal").is_dir()
    ):
        pytest.skip("hypergoal package is not importable from a repo-style checkout.")

    assert resolve_hypergoal_home() == (repo_root / ".hypergoal").resolve(strict=False)
