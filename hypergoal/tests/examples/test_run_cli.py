from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.examples.run_cli import (
    ENV_ENFORCE_SAFE_DELETE,
    ENV_REPLACE_EXISTING,
    ENV_RUN_ROOT_OVERRIDE,
    parse_example_run_id,
    prepare_example_run_root,
    resolve_example_run_root,
    validate_safe_replace_target,
)


def test_parse_example_run_id_uses_default() -> None:
    assert parse_example_run_id(default_run_id="default-run", argv=[]) == "default-run"


def test_parse_example_run_id_accepts_run_id_flag() -> None:
    assert (
        parse_example_run_id(
            default_run_id="default-run",
            argv=["--run-id", "custom-run"],
        )
        == "custom-run"
    )


def test_parse_example_run_id_accepts_run_name_alias() -> None:
    assert (
        parse_example_run_id(
            default_run_id="default-run",
            argv=["--run-name", "named-run"],
        )
        == "named-run"
    )


@pytest.mark.parametrize(
    "invalid_run_id",
    ["", "   ", "nested/run", r"nested\\run"],
)
def test_parse_example_run_id_rejects_invalid_values(invalid_run_id: str) -> None:
    with pytest.raises(ValueError):
        parse_example_run_id(
            default_run_id="default-run",
            argv=["--run-id", invalid_run_id],
        )


def test_prepare_example_run_root_replaces_existing_directory(tmp_path) -> None:
    output_dir = tmp_path / "runs"
    stale_root = output_dir / "custom-run"
    stale_root.mkdir(parents=True)
    stale_file = stale_root / "old.txt"
    stale_file.write_text("stale artifacts", encoding="utf-8")

    run_root = prepare_example_run_root(output_dir=output_dir, run_id="custom-run")

    assert run_root == stale_root.resolve(strict=False)
    assert run_root.exists()
    assert run_root.is_dir()
    assert not stale_file.exists()


def test_prepare_example_run_root_fails_when_replace_disabled(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "runs"
    stale_root = output_dir / "custom-run"
    stale_root.mkdir(parents=True)

    monkeypatch.setenv(ENV_REPLACE_EXISTING, "0")
    with pytest.raises(FileExistsError):
        prepare_example_run_root(output_dir=output_dir, run_id="custom-run")


def test_resolve_example_run_root_uses_env_override(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override_root = tmp_path / "override-root"
    monkeypatch.setenv(ENV_RUN_ROOT_OVERRIDE, str(override_root))

    resolved = resolve_example_run_root(
        output_dir=tmp_path / "runs",
        run_id="custom-run",
    )
    assert resolved == override_root.resolve(strict=False)


def test_resolve_example_run_root_defaults_to_hypergoal_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    resolved = resolve_example_run_root(run_id="default-run")
    assert resolved == (tmp_path / ".hypergoal" / "runs" / "default-run")


def test_prepare_example_run_root_rejects_dangerous_target_when_enforced(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ENV_RUN_ROOT_OVERRIDE, str(tmp_path))
    monkeypatch.setenv(ENV_REPLACE_EXISTING, "1")
    monkeypatch.setenv(ENV_ENFORCE_SAFE_DELETE, "1")

    with pytest.raises(ValueError, match="dangerous run_root target"):
        prepare_example_run_root(output_dir=tmp_path / "runs", run_id="custom-run")


def test_validate_safe_replace_target_accepts_regular_run_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='x'\n", encoding="utf-8"
    )
    run_root = project_root / ".hypergoal" / "runs" / "safe-run"
    run_root.mkdir(parents=True)

    monkeypatch.chdir(project_root)
    validate_safe_replace_target(run_root)


def test_prepare_example_run_root_emits_notice_when_safe_delete_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='x'\n", encoding="utf-8"
    )
    monkeypatch.chdir(project_root)

    override_root = tmp_path / "runs" / "safe-run"
    override_root.mkdir(parents=True)
    stale_file = override_root / "old.txt"
    stale_file.write_text("stale", encoding="utf-8")

    monkeypatch.setenv(ENV_RUN_ROOT_OVERRIDE, str(override_root))
    monkeypatch.setenv(ENV_REPLACE_EXISTING, "1")
    monkeypatch.setenv(ENV_ENFORCE_SAFE_DELETE, "1")

    resolved = prepare_example_run_root(
        output_dir=tmp_path / "runs", run_id="custom-run"
    )
    captured = capsys.readouterr()

    assert "Replacing existing run_root:" in captured.out
    assert resolved == override_root.resolve(strict=False)
    assert resolved.exists()
    assert not stale_file.exists()
