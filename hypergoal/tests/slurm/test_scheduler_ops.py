from __future__ import annotations

import subprocess

import pytest

from hypergoal.slurm.scheduler import (
    SchedulerRuntimeError,
    cancel_job,
    get_job_status,
    watch_job_status,
)


def test_get_job_status_prefers_squeue(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = check, capture_output, text
        if args[0] == "squeue":
            return subprocess.CompletedProcess(
                args=args,
                returncode=0,
                stdout="123|RUNNING|00:01:00|01:00:00|node001\n",
                stderr="",
            )
        raise AssertionError("sacct should not be called when squeue returns data")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    status = get_job_status("123")
    assert status["job_id"] == "123"
    assert status["state"] == "RUNNING"
    assert status["source"] == "squeue"


def test_get_job_status_falls_back_to_sacct(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = check, capture_output, text
        if args[0] == "squeue":
            return subprocess.CompletedProcess(
                args=args,
                returncode=0,
                stdout="",
                stderr="",
            )
        if args[0] == "sacct":
            return subprocess.CompletedProcess(
                args=args,
                returncode=0,
                stdout="123|COMPLETED|00:03:10|0:0\n",
                stderr="",
            )
        raise AssertionError(f"unexpected command: {args}")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    status = get_job_status("123")
    assert status["source"] == "sacct"
    assert status["state"] == "COMPLETED"


def test_get_job_status_errors_when_both_tools_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = args, check, capture_output, text
        raise FileNotFoundError("missing")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(SchedulerRuntimeError, match="unavailable"):
        get_job_status("123")


def test_cancel_job_uses_scancel_with_optional_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, list[str]] = {}

    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = check, capture_output, text
        captured["args"] = args
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    cancel_job("888", signal="TERM")
    assert captured["args"] == ["scancel", "--signal", "TERM", "888"]


def test_watch_job_status_stops_on_terminal_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = iter(
        [
            {"job_id": "1", "state": "RUNNING", "source": "squeue"},
            {"job_id": "1", "state": "COMPLETED", "source": "sacct"},
        ]
    )

    monkeypatch.setattr(
        "hypergoal.slurm.scheduler.get_job_status", lambda _: next(snapshots)
    )
    monkeypatch.setattr("hypergoal.slurm.scheduler.time.sleep", lambda _: None)

    observed = list(watch_job_status("1", interval_s=1))

    assert [row["state"] for row in observed] == ["RUNNING", "COMPLETED"]
