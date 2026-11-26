from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.slurm.resolver import SlurmResolutionError, resolve_slurm_settings


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def _base_profile(path: Path) -> None:
    _write(
        path,
        """
        conda_executable = "/opt/conda/bin/conda"
        """,
    )


def test_profile_inheritance_and_origin_precedence(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"
    _base_profile(base_path)

    _write(
        profile_dir / "default.toml",
        """
        partition = "debug"
        time = "00:10:00"
        memory = "8G"
        gpus = 0
        cpus_per_task = 2
        nodes = 1
        ntasks_per_node = 1
        conda_env = "hypergoal"
        """,
    )
    _write(
        profile_dir / "gpu.toml",
        """
        extends = "default"
        partition = "gpu"
        gpus = 2
        qos = "express"
        """,
    )

    resolved = resolve_slurm_settings(
        profile_name="gpu",
        profile_dir=profile_dir,
        cli_overrides={"nodes": 3},
        base_profile_path=base_path,
    )

    assert resolved.profile_name == "gpu"
    assert resolved.settings.conda_executable == "/opt/conda/bin/conda"
    assert resolved.settings.partition == "gpu"
    assert resolved.settings.gpus == 2
    assert resolved.settings.nodes == 3
    assert resolved.settings.cpus_per_task == 2
    assert resolved.settings.conda_env == "hypergoal"
    assert resolved.origins["conda_executable"] == "base"
    assert resolved.origins["cpus_per_task"] == "profile:default"
    assert resolved.origins["gpus"] == "profile:gpu"
    assert resolved.origins["nodes"] == "cli"


def test_nodelist_is_inherited_and_cli_overridable(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"
    _base_profile(base_path)
    _write(
        profile_dir / "gpu.toml",
        """
        partition = "gpu"
        time = "00:10:00"
        memory = "8G"
        gpus = 1
        cpus_per_task = 2
        nodes = 1
        ntasks_per_node = 1
        conda_env = "hypergoal"
        nodelist = "node01.example.org"
        """,
    )
    _write(profile_dir / "gpu-llm.toml", 'extends = "gpu"')

    inherited = resolve_slurm_settings(
        profile_name="gpu-llm",
        profile_dir=profile_dir,
        cli_overrides={},
        base_profile_path=base_path,
    )
    overridden = resolve_slurm_settings(
        profile_name="gpu-llm",
        profile_dir=profile_dir,
        cli_overrides={"nodelist": "other.node"},
        base_profile_path=base_path,
    )

    assert inherited.settings.nodelist == "node01.example.org"
    assert inherited.origins["nodelist"] == "profile:gpu"
    assert overridden.settings.nodelist == "other.node"
    assert overridden.origins["nodelist"] == "cli"


def test_profile_inheritance_cycle_is_rejected(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"
    _base_profile(base_path)

    _write(profile_dir / "a.toml", 'extends = "b"\npartition = "x"')
    _write(profile_dir / "b.toml", 'extends = "a"\npartition = "y"')

    with pytest.raises(SlurmResolutionError, match="cycle"):
        resolve_slurm_settings(
            profile_name="a",
            profile_dir=profile_dir,
            cli_overrides={},
            base_profile_path=base_path,
        )


def test_profile_inheritance_depth_limit_is_enforced(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"
    _base_profile(base_path)

    _write(profile_dir / "p5.toml", 'partition = "d"')
    _write(profile_dir / "p4.toml", 'extends = "p5"\npartition = "d"')
    _write(profile_dir / "p3.toml", 'extends = "p4"\npartition = "d"')
    _write(profile_dir / "p2.toml", 'extends = "p3"\npartition = "d"')
    _write(
        profile_dir / "p1.toml",
        """
        extends = "p2"
        partition = "debug"
        time = "00:05:00"
        memory = "4G"
        gpus = 0
        cpus_per_task = 1
        nodes = 1
        ntasks_per_node = 1
        conda_env = "hypergoal"
        """,
    )

    with pytest.raises(SlurmResolutionError, match="depth"):
        resolve_slurm_settings(
            profile_name="p1",
            profile_dir=profile_dir,
            cli_overrides={},
            base_profile_path=base_path,
        )


def test_profile_unknown_key_is_rejected(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"
    _base_profile(base_path)

    _write(
        profile_dir / "default.toml",
        """
        partition = "debug"
        time = "00:10:00"
        memory = "8G"
        gpus = 0
        cpus_per_task = 2
        nodes = 1
        ntasks_per_node = 1
        conda_env = "hypergoal"
        mystery_key = "nope"
        """,
    )

    with pytest.raises(SlurmResolutionError, match="unknown key"):
        resolve_slurm_settings(
            profile_name="default",
            profile_dir=profile_dir,
            cli_overrides={},
            base_profile_path=base_path,
        )


def test_profile_can_switch_conda_target_mode_via_child_profile(tmp_path: Path) -> None:
    base_path = tmp_path / "base.toml"
    profile_dir = tmp_path / "profiles"
    _base_profile(base_path)

    _write(
        profile_dir / "default.toml",
        """
        partition = "debug"
        time = "00:10:00"
        memory = "8G"
        gpus = 0
        cpus_per_task = 2
        nodes = 1
        ntasks_per_node = 1
        conda_env = "hypergoal"
        """,
    )
    _write(
        profile_dir / "prefix.toml",
        """
        extends = "default"
        conda_prefix = "/tmp/hypergoal-env"
        """,
    )

    resolved = resolve_slurm_settings(
        profile_name="prefix",
        profile_dir=profile_dir,
        cli_overrides={},
        base_profile_path=base_path,
    )

    assert resolved.settings.conda_env is None
    assert resolved.settings.conda_prefix == "/tmp/hypergoal-env"
    assert resolved.origins["conda_prefix"] == "profile:prefix"
