from __future__ import annotations

from pathlib import Path

from hypergoal.slurm.resolver import resolve_slurm_settings


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def test_resolution_order_base_profile_cli(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"

    _write(
        base_path,
        """
        conda_executable = "/opt/conda/bin/conda"
        status_interval_s = 12
        """,
    )
    _write(
        profile_dir / "default.toml",
        """
        partition = "debug"
        time = "00:30:00"
        memory = "16G"
        gpus = 0
        cpus_per_task = 4
        nodes = 1
        ntasks_per_node = 1
        conda_env = "hypergoal"
        required_env = ["HF_HOME", "TOKENIZERS_PARALLELISM"]
        """,
    )

    resolved = resolve_slurm_settings(
        profile_name="default",
        profile_dir=profile_dir,
        cli_overrides={
            "memory": "24G",
            "cpus_per_task": 8,
            "status_interval_s": 5,
        },
        base_profile_path=base_path,
    )

    assert resolved.settings.conda_executable == "/opt/conda/bin/conda"
    assert resolved.settings.memory == "24G"
    assert resolved.settings.cpus_per_task == 8
    assert resolved.settings.status_interval_s == 5
    assert resolved.settings.required_env == ("HF_HOME", "TOKENIZERS_PARALLELISM")

    assert resolved.origins["conda_executable"] == "base"
    assert resolved.origins["required_env"] == "profile:default"
    assert resolved.origins["memory"] == "cli"
    assert resolved.origins["cpus_per_task"] == "cli"
    assert resolved.origins["status_interval_s"] == "cli"
