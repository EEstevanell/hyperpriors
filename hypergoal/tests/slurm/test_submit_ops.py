from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.slurm.sbatch import build_sbatch_command
import hypergoal.slurm.submit_ops as submit_ops
from hypergoal.slurm.models import ResolvedSlurmSettings, SlurmSettings


def _resolved_settings(
    *,
    output: str | None = ".hypergoal/runs/slurm/%r/logs/%j.out",
    error: str | None = ".hypergoal/runs/slurm/%r/logs/%j.err",
) -> ResolvedSlurmSettings:
    return ResolvedSlurmSettings(
        profile_name="default",
        settings=SlurmSettings(
            partition="debug",
            time="00:10:00",
            memory="8G",
            gpus=0,
            cpus_per_task=2,
            nodes=1,
            ntasks_per_node=1,
            conda_executable="/usr/bin/conda",
            conda_env="hypergoal",
            conda_prefix=None,
            output=output,
            error=error,
        ),
        origins={"partition": "profile:default"},
    )


def test_prepare_slurm_submit_uses_explicit_stream_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = submit_ops.SlurmSubmitRequest(
        profile_name="default",
        profile_dir=tmp_path / "profiles",
        cli_overrides={},
        payload_command=(
            "hypergoal",
            "examples",
            "run",
            "imdb_experiment_no_hyperpriors",
        ),
        run_id="imdb-heuristic-seed-42",
        job_name="imdb-heuristic-seed-42",
        working_dir=tmp_path,
        manifest_cwd=tmp_path,
        explicit_output_path=tmp_path
        / ".hypergoal"
        / "runs"
        / "slurm"
        / "imdb"
        / "heuristic"
        / "seed-42"
        / "logs"
        / "%j.out",
        explicit_error_path=tmp_path
        / ".hypergoal"
        / "runs"
        / "slurm"
        / "imdb"
        / "heuristic"
        / "seed-42"
        / "logs"
        / "%j.err",
    )
    monkeypatch.setattr(
        submit_ops,
        "resolve_slurm_settings",
        lambda **_kwargs: _resolved_settings(),
    )
    monkeypatch.setattr(
        submit_ops,
        "build_sbatch_command",
        lambda settings, payload_command, job_name: [
            "sbatch",
            f"--output={settings.output}",
            f"--error={settings.error}",
            "--job-name",
            job_name or "",
            *payload_command,
        ],
    )

    prepared = submit_ops.prepare_slurm_submit(
        request,
        validate_conda_execution_fn=lambda _settings: None,
    )

    assert prepared.resolved.settings.output == str(request.explicit_output_path)
    assert prepared.resolved.settings.error == str(request.explicit_error_path)
    assert request.explicit_output_path.parent.is_dir()
    assert request.explicit_error_path.parent.is_dir()
    assert prepared.sbatch_tokens[:3] == [
        "sbatch",
        f"--output={request.explicit_output_path}",
        f"--error={request.explicit_error_path}",
    ]


def test_execute_slurm_submit_reports_resolved_stream_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = submit_ops.SlurmSubmitRequest(
        profile_name="default",
        profile_dir=tmp_path / "profiles",
        cli_overrides={},
        payload_command=("echo", "hello"),
        run_id="imdb-heuristic-seed-42",
        job_name="imdb-heuristic-seed-42",
        working_dir=tmp_path,
        manifest_cwd=tmp_path / "nested",
        explicit_output_path=tmp_path / "logs" / "%j.out",
        explicit_error_path=tmp_path / "logs" / "%j.err",
    )
    prepared = submit_ops.PreparedSlurmSubmit(
        request=request,
        resolved=_resolved_settings(
            output=str(request.explicit_output_path),
            error=str(request.explicit_error_path),
        ),
        sbatch_tokens=["sbatch", "echo", "hello"],
    )
    result = submit_ops.execute_slurm_submit(
        prepared,
        submit_sbatch_fn=lambda _tokens: "12345",
    )

    assert result.job_id == "12345"
    assert result.manifest_payload["job_id"] == "12345"
    assert result.manifest_payload["payload_command"] == ["echo", "hello"]
    assert result.manifest_payload["stream_paths"] == {
        "out": str(tmp_path / "logs" / "12345.out"),
        "err": str(tmp_path / "logs" / "12345.err"),
    }


def test_build_sbatch_command_forwards_hypergoal_execution_policy_env() -> None:
    settings = SlurmSettings(
        partition="debug",
        time="00:10:00",
        memory="8G",
        gpus=1,
        cpus_per_task=2,
        nodes=1,
        ntasks_per_node=1,
        conda_executable="/usr/bin/conda",
        conda_env="hypergoal",
        conda_prefix=None,
        device_policy="cuda",
        visible_devices=(2, 4),
        enforce_visible_devices=True,
    )

    tokens = build_sbatch_command(
        settings,
        ("python", "-c", "print('ok')"),
        job_name="device-policy",
    )

    wrapped = tokens[tokens.index("--wrap") + 1]
    assert "HYPERGOAL_DEVICE_POLICY=cuda" in wrapped
    assert "HYPERGOAL_VISIBLE_DEVICES=2,4" in wrapped
    assert "HYPERGOAL_ENFORCE_VISIBLE_DEVICES=1" in wrapped
    assert "PYTHONNOUSERSITE=1" in wrapped


@pytest.mark.parametrize(
    ("nodelist", "expected"),
    [(None, None), ("node01.example.org", "node01.example.org")],
)
def test_build_sbatch_command_renders_nodelist_only_when_set(
    nodelist: str | None, expected: str | None
) -> None:
    settings = SlurmSettings(
        partition="gpu",
        time="00:10:00",
        memory="8G",
        gpus=1,
        cpus_per_task=2,
        nodes=1,
        ntasks_per_node=1,
        conda_executable="/usr/bin/conda",
        conda_env="hypergoal",
        conda_prefix=None,
        nodelist=nodelist,
    )

    tokens = build_sbatch_command(
        settings, ("python", "-c", "print('ok')"), job_name="nodelist-job"
    )
    head = tokens[: tokens.index("--wrap")]

    if expected is None:
        assert "--nodelist" not in head
    else:
        assert head[head.index("--nodelist") + 1] == expected


def test_build_sbatch_command_defaults_gpu_jobs_to_cuda_policy() -> None:
    settings = SlurmSettings(
        partition="debug",
        time="00:10:00",
        memory="8G",
        gpus=1,
        cpus_per_task=2,
        nodes=1,
        ntasks_per_node=1,
        conda_executable="/usr/bin/conda",
        conda_env="hypergoal",
        conda_prefix=None,
    )

    tokens = build_sbatch_command(
        settings,
        ("python", "-c", "print('ok')"),
        job_name="gpu-job",
    )

    wrapped = tokens[tokens.index("--wrap") + 1]
    assert "HYPERGOAL_DEVICE_POLICY=cuda" in wrapped
    assert "HYPERGOAL_ENFORCE_VISIBLE_DEVICES=0" in wrapped
    assert "PYTHONNOUSERSITE=1" in wrapped


def test_build_sbatch_command_keeps_cpu_jobs_without_device_policy() -> None:
    settings = SlurmSettings(
        partition="debug",
        time="00:10:00",
        memory="8G",
        gpus=0,
        cpus_per_task=2,
        nodes=1,
        ntasks_per_node=1,
        conda_executable="/usr/bin/conda",
        conda_env="hypergoal",
        conda_prefix=None,
    )

    tokens = build_sbatch_command(
        settings,
        ("python", "-c", "print('ok')"),
        job_name="cpu-job",
    )

    wrapped = tokens[tokens.index("--wrap") + 1]
    assert "HYPERGOAL_DEVICE_POLICY" not in wrapped
    assert "HYPERGOAL_ENFORCE_VISIBLE_DEVICES" not in wrapped
    assert "PYTHONNOUSERSITE=1" in wrapped
