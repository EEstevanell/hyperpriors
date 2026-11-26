from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess

import pytest

from hypergoal.slurm.conda import CondaPreflightError, validate_conda_execution
from hypergoal.slurm.models import SlurmSettings


def _settings(conda_executable: str) -> SlurmSettings:
    return SlurmSettings(
        partition="debug",
        time="00:10:00",
        memory="4G",
        gpus=0,
        cpus_per_task=1,
        nodes=1,
        ntasks_per_node=1,
        conda_executable=conda_executable,
        conda_env="hypergoal",
        conda_prefix=None,
    )


def test_validate_conda_execution_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conda_bin = tmp_path / "conda"
    conda_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    conda_bin.chmod(
        conda_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    captured: dict[str, object] = {}

    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = check, capture_output, text, env
        captured["args"] = args
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    validate_conda_execution(_settings(str(conda_bin)))

    assert captured["args"] == [
        str(conda_bin),
        "run",
        "-n",
        "hypergoal",
        "python",
        "-c",
        "import hypergoal",
    ]


def test_validate_conda_execution_rejects_missing_executable(tmp_path: Path) -> None:
    missing = tmp_path / "missing-conda"

    with pytest.raises(CondaPreflightError, match="does not exist"):
        validate_conda_execution(_settings(str(missing)))


def test_validate_conda_execution_rejects_failed_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conda_bin = tmp_path / "conda"
    conda_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    conda_bin.chmod(
        conda_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = check, capture_output, text, env
        return subprocess.CompletedProcess(
            args=args,
            returncode=1,
            stdout="",
            stderr="conda env not found",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(CondaPreflightError, match="conda env not found"):
        validate_conda_execution(_settings(str(conda_bin)))


def test_validate_conda_execution_prefix_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conda_bin = tmp_path / "conda"
    conda_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    conda_bin.chmod(
        conda_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    prefix = tmp_path / "envs" / "hypergoal"
    prefix.mkdir(parents=True)

    settings = _settings(str(conda_bin))
    settings = SlurmSettings(
        partition=settings.partition,
        time=settings.time,
        memory=settings.memory,
        gpus=settings.gpus,
        cpus_per_task=settings.cpus_per_task,
        nodes=settings.nodes,
        ntasks_per_node=settings.ntasks_per_node,
        conda_executable=settings.conda_executable,
        conda_env=None,
        conda_prefix=str(prefix),
    )

    captured: dict[str, list[str]] = {}

    def _fake_run(
        args: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = check, capture_output, text, env
        captured["args"] = args
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    validate_conda_execution(settings)

    assert captured["args"][:4] == [str(conda_bin), "run", "-p", str(prefix)]
    assert os.path.isdir(prefix)
