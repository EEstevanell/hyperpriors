from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

import hypergoal.cli.slurm as slurm_cli

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")

    class _Dataset:
        pass

    datasets_stub.Dataset = _Dataset
    sys.modules["datasets"] = datasets_stub

from hypergoal.cli.main import main
from hypergoal.slurm.run_artifacts import create_run_dir, write_submission_manifest


def _prepare_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    project_root = tmp_path / "project"
    (project_root / "nested").mkdir(parents=True)
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='x'\n", encoding="utf-8"
    )
    monkeypatch.chdir(project_root / "nested")
    return project_root


def _write_default_profile(profile_dir: Path, *, name: str = "default") -> None:
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / f"{name}.toml").write_text(
        "\n".join(
            [
                'partition = "debug"',
                'time = "00:10:00"',
                'memory = "8G"',
                "gpus = 0",
                "cpus_per_task = 2",
                "nodes = 1",
                "ntasks_per_node = 1",
                'conda_env = "hypergoal"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_profile(
    profile_dir: Path,
    *,
    name: str,
    lines: list[str],
) -> None:
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / f"{name}.toml").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def test_slurm_render_requires_payload_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    _write_default_profile(project_root / ".hypergoal" / "profiles")

    assert main(["slurm", "render", "--profile", "default"]) == 10
    captured = capsys.readouterr()
    assert "Missing payload command" in captured.err


def test_slurm_submit_runtime_error_maps_to_exit_12(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    _write_default_profile(project_root / ".hypergoal" / "profiles")

    monkeypatch.setattr(
        slurm_cli,
        "validate_conda_execution",
        lambda _settings: (_ for _ in ()).throw(RuntimeError("conda broken")),
    )

    assert (
        main(
            [
                "slurm",
                "submit",
                "--profile",
                "default",
                "--",
                "echo",
                "hello",
            ]
        )
        == 12
    )
    captured = capsys.readouterr()
    assert "conda broken" in captured.err


def test_slurm_submit_event_write_failure_maps_to_exit_12(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    _write_default_profile(project_root / ".hypergoal" / "profiles")

    monkeypatch.setattr(
        slurm_cli,
        "append_event",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    assert (
        main(
            [
                "slurm",
                "submit",
                "--profile",
                "default",
                "--",
                "echo",
                "hello",
            ]
        )
        == 12
    )
    captured = capsys.readouterr()
    assert "Failed to write SLURM run event" in captured.err


def test_slurm_submit_missing_required_env_maps_to_exit_12(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    profile_dir = project_root / ".hypergoal" / "profiles"
    _write_profile(
        profile_dir,
        name="default",
        lines=[
            'partition = "debug"',
            'time = "00:10:00"',
            'memory = "8G"',
            "gpus = 0",
            "cpus_per_task = 2",
            "nodes = 1",
            "ntasks_per_node = 1",
            'conda_env = "hypergoal"',
            'required_env = ["OPENAI_API_KEY", "HF_HOME"]',
        ],
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    assert (
        main(
            [
                "slurm",
                "submit",
                "--profile",
                "default",
                "--",
                "echo",
                "hello",
            ]
        )
        == 12
    )
    captured = capsys.readouterr()
    assert "Missing required environment variable(s)" in captured.err
    assert "OPENAI_API_KEY" in captured.err
    assert "HF_HOME" in captured.err


def test_slurm_validate_uses_config_default_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    custom_profile_dir = project_root / "profileset"
    _write_default_profile(custom_profile_dir, name="mygpu")

    assert main(["config", "init", "--scope", "project"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "config",
                "set",
                "slurm.profile_dir",
                "profileset",
                "--scope",
                "project",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "config",
                "set",
                "slurm.default_profile",
                "mygpu",
                "--scope",
                "project",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert main(["slurm", "validate", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["profile_name"] == "mygpu"
    assert payload["settings"]["partition"] == "debug"


def test_slurm_status_watch_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snapshots = iter(
        [
            {"job_id": "42", "state": "RUNNING", "source": "squeue"},
            {"job_id": "42", "state": "COMPLETED", "source": "sacct"},
        ]
    )
    monkeypatch.setattr(
        slurm_cli, "watch_job_status", lambda *_args, **_kwargs: snapshots
    )

    assert (
        main(
            [
                "slurm",
                "status",
                "--job-id",
                "42",
                "--watch",
                "--interval-s",
                "1",
                "--json",
            ]
        )
        == 0
    )

    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["state"] for row in rows] == ["RUNNING", "COMPLETED"]


@pytest.mark.parametrize("run_id", ["bad/id", "bad\\id", ".", ".."])
def test_slurm_submit_invalid_run_id_maps_to_validation_error(
    run_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    _write_default_profile(project_root / ".hypergoal" / "profiles")

    assert (
        main(
            [
                "slurm",
                "submit",
                "--profile",
                "default",
                "--run-id",
                run_id,
                "--",
                "echo",
                "hello",
            ]
        )
        == 10
    )
    assert "Invalid --run-id" in capsys.readouterr().err


@pytest.mark.parametrize("run_id", ["bad/id", "bad\\id", ".", ".."])
def test_slurm_status_invalid_run_id_maps_to_validation_error(
    run_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["slurm", "status", "--job-id", "42", "--run-id", run_id]) == 10
    assert "Invalid --run-id" in capsys.readouterr().err


@pytest.mark.parametrize("run_id", ["bad/id", "bad\\id", ".", ".."])
def test_slurm_cancel_invalid_run_id_maps_to_validation_error(
    run_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["slurm", "cancel", "--job-id", "42", "--run-id", run_id]) == 10
    assert "Invalid --run-id" in capsys.readouterr().err


@pytest.mark.parametrize("run_id", ["bad/id", "bad\\id", ".", ".."])
def test_slurm_logs_invalid_run_id_maps_to_validation_error(
    run_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["slurm", "logs", "--run-id", run_id]) == 10
    assert "Invalid --run-id" in capsys.readouterr().err


def test_slurm_profiles_list_includes_base_profile_in_text_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    _write_default_profile(project_root / ".hypergoal" / "profiles")

    assert main(["slurm", "profiles", "list"]) == 0
    text_output = capsys.readouterr().out.splitlines()
    assert any(line.strip() == "base" for line in text_output)
    assert any(line.strip() == "default" for line in text_output)

    assert main(["slurm", "profiles", "list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    items = payload["items"]
    names = [item["name"] for item in items]
    assert "base" in names
    assert "default" in names
    base_item = next(item for item in items if item["name"] == "base")
    assert base_item["path"].endswith("hypergoal/slurm/profiles/base.toml")


def test_slurm_render_allows_switching_conda_target_mode_with_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    _write_default_profile(project_root / ".hypergoal" / "profiles")

    assert (
        main(
            [
                "slurm",
                "render",
                "--profile",
                "default",
                "--conda-prefix",
                "/tmp/hypergoal-env",
                "--",
                "echo",
                "hello",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["sbatch_tokens"][0] == "sbatch"


def test_slurm_logs_follow_fails_when_stream_path_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_root = project_root / ".hypergoal" / "runs" / "slurm"
    run_dir = create_run_dir("demo-run", root=run_root)
    write_submission_manifest(
        run_dir,
        {
            "profile_name": "default",
            "settings": {"partition": "debug"},
            "origins": {"partition": "profile:default"},
            "sbatch_tokens": ["sbatch", "--parsable"],
            "payload_command": ["echo", "hello"],
            "cwd": str(project_root),
            "timestamp": "2026-03-05T12:00:00Z",
            "job_id": "12345",
            "stream_paths": {
                "out": str(project_root / "missing.out"),
                "err": str(project_root / "missing.err"),
            },
        },
    )

    monkeypatch.setattr(
        slurm_cli,
        "_follow_log_streams",
        lambda _streams: (_ for _ in ()).throw(
            AssertionError("_follow_log_streams should not run for missing paths")
        ),
    )

    assert (
        main(
            [
                "slurm",
                "logs",
                "--run-id",
                "demo-run",
                "--stream",
                "out",
                "--follow",
            ]
        )
        == 10
    )
    assert "does not exist" in capsys.readouterr().err

    events_path = run_dir / "events.jsonl"
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1]["event_type"] == "logs_failed"


def test_slurm_submit_writes_explicit_stream_paths_and_creates_log_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    profile_dir = project_root / ".hypergoal" / "profiles"
    _write_profile(
        profile_dir,
        name="default",
        lines=[
            'partition = "debug"',
            'time = "00:10:00"',
            'memory = "8G"',
            "gpus = 0",
            "cpus_per_task = 2",
            "nodes = 1",
            "ntasks_per_node = 1",
            'conda_env = "hypergoal"',
            'output = ".hypergoal/runs/slurm/%r/logs/%j.out"',
            'error = ".hypergoal/runs/slurm/%r/logs/%j.err"',
        ],
    )
    monkeypatch.setattr(slurm_cli, "validate_conda_execution", lambda _settings: None)
    monkeypatch.setattr(slurm_cli, "submit_sbatch", lambda _tokens: "12345")

    assert (
        main(
            [
                "slurm",
                "submit",
                "--profile",
                "default",
                "--run-id",
                "demo-log-paths",
                "--",
                "echo",
                "hello",
            ]
        )
        == 0
    )
    capsys.readouterr()

    manifest_path = (
        project_root
        / ".hypergoal"
        / "runs"
        / "slurm"
        / "demo-log-paths"
        / "submission.json"
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["stream_paths"]["out"].endswith(
        ".hypergoal/runs/slurm/demo-log-paths/logs/12345.out"
    )
    assert payload["stream_paths"]["err"].endswith(
        ".hypergoal/runs/slurm/demo-log-paths/logs/12345.err"
    )
    assert (
        project_root / ".hypergoal" / "runs" / "slurm" / "demo-log-paths" / "logs"
    ).is_dir()


def test_slurm_render_expands_run_scoped_stream_templates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    profile_dir = project_root / ".hypergoal" / "profiles"
    _write_profile(
        profile_dir,
        name="default",
        lines=[
            'partition = "debug"',
            'time = "00:10:00"',
            'memory = "8G"',
            "gpus = 0",
            "cpus_per_task = 2",
            "nodes = 1",
            "ntasks_per_node = 1",
            'conda_env = "hypergoal"',
            'output = ".hypergoal/runs/slurm/%r/logs/%j.out"',
            'error = ".hypergoal/runs/slurm/%r/logs/%j.err"',
        ],
    )

    assert main(["slurm", "render", "--profile", "default", "--", "echo", "hello"]) == 0
    payload = json.loads(capsys.readouterr().out)
    tokens = payload["sbatch_tokens"]
    assert ".hypergoal/runs/slurm/slurm-render/logs/%j.out" in tokens
    assert ".hypergoal/runs/slurm/slurm-render/logs/%j.err" in tokens


def test_slurm_submit_preserves_existing_run_scoped_log_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    profile_dir = project_root / ".hypergoal" / "profiles"
    _write_profile(
        profile_dir,
        name="default",
        lines=[
            'partition = "debug"',
            'time = "00:10:00"',
            'memory = "8G"',
            "gpus = 0",
            "cpus_per_task = 2",
            "nodes = 1",
            "ntasks_per_node = 1",
            'conda_env = "hypergoal"',
            'output = ".hypergoal/runs/slurm/%r/logs/%j.out"',
            'error = ".hypergoal/runs/slurm/%r/logs/%j.err"',
        ],
    )
    monkeypatch.setattr(slurm_cli, "validate_conda_execution", lambda _settings: None)
    monkeypatch.setattr(slurm_cli, "submit_sbatch", lambda _tokens: "67890")

    run_root = project_root / ".hypergoal" / "runs" / "slurm"
    run_dir = create_run_dir("demo-log-history", root=run_root)
    old_log_path = run_dir / "logs" / "11111.out"
    old_log_path.parent.mkdir(parents=True, exist_ok=True)
    old_log_path.write_text("historic log\n", encoding="utf-8")

    assert (
        main(
            [
                "slurm",
                "submit",
                "--profile",
                "default",
                "--run-id",
                "demo-log-history",
                "--",
                "echo",
                "hello",
            ]
        )
        == 0
    )
    capsys.readouterr()

    manifest_path = run_dir / "submission.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert old_log_path.exists()
    assert old_log_path.read_text(encoding="utf-8") == "historic log\n"
    assert payload["stream_paths"]["out"].endswith(
        ".hypergoal/runs/slurm/demo-log-history/logs/67890.out"
    )


def test_slurm_logs_reads_selected_streams_from_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_root = project_root / ".hypergoal" / "runs" / "slurm"
    run_dir = create_run_dir("demo-log-read", root=run_root)
    out_path = run_dir / "logs" / "12345.out"
    err_path = run_dir / "logs" / "12345.err"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("hello from out\n", encoding="utf-8")
    err_path.write_text("hello from err\n", encoding="utf-8")
    write_submission_manifest(
        run_dir,
        {
            "profile_name": "default",
            "settings": {"partition": "debug"},
            "origins": {"partition": "profile:default"},
            "sbatch_tokens": ["sbatch", "--parsable"],
            "payload_command": ["echo", "hello"],
            "cwd": str(project_root),
            "timestamp": "2026-03-05T12:00:00Z",
            "job_id": "12345",
            "stream_paths": {"out": str(out_path), "err": str(err_path)},
        },
    )

    assert main(["slurm", "logs", "--run-id", "demo-log-read", "--stream", "both"]) == 0
    output = capsys.readouterr().out
    assert str(out_path) in output
    assert str(err_path) in output
    assert "hello from out" in output
    assert "hello from err" in output


def test_slurm_logs_fails_when_selected_stream_metadata_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_root = project_root / ".hypergoal" / "runs" / "slurm"
    run_dir = create_run_dir("demo-missing-stream-meta", root=run_root)
    write_submission_manifest(
        run_dir,
        {
            "profile_name": "default",
            "settings": {"partition": "debug"},
            "origins": {"partition": "profile:default"},
            "sbatch_tokens": ["sbatch", "--parsable"],
            "payload_command": ["echo", "hello"],
            "cwd": str(project_root),
            "timestamp": "2026-03-05T12:00:00Z",
            "job_id": "12345",
            "stream_paths": {"out": None, "err": None},
        },
    )

    assert (
        main(
            [
                "slurm",
                "logs",
                "--run-id",
                "demo-missing-stream-meta",
                "--stream",
                "out",
            ]
        )
        == 10
    )
    assert "Output stream path is unavailable" in capsys.readouterr().err

    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1]["event_type"] == "logs_failed"


def test_slurm_logs_fails_with_validation_error_for_malformed_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_root = project_root / ".hypergoal" / "runs" / "slurm"
    run_dir = create_run_dir("demo-bad-manifest", root=run_root)
    (run_dir / "submission.json").write_text("{not-json", encoding="utf-8")

    assert main(["slurm", "logs", "--run-id", "demo-bad-manifest"]) == 10
    assert "malformed JSON" in capsys.readouterr().err

    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1]["event_type"] == "logs_failed"
