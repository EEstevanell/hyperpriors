"""Audit helpers for the hierarchical strategy."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import cast

from hypergoal.optimization.hyperpriors.artifacts.io import write_artifact_json


def stage_dir_for(
    gen_dir: Path | None,
    *,
    stage_name: str,
    cluster_id: str | None = None,
) -> Path | None:
    """Return the audit directory for one stage and create it when auditing is enabled."""

    if gen_dir is None:
        return None
    if cluster_id is None:
        stage_dir = gen_dir / stage_name
    else:
        stage_dir = gen_dir / f"cluster_{cluster_id}" / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    return stage_dir


def write_stage_artifact(path: Path, payload: object) -> None:
    """Write a deterministic JSON artifact for one hierarchical stage payload."""

    if is_dataclass(payload):
        write_artifact_json(path, cast(dict[str, object], asdict(payload)))
        return
    if isinstance(payload, dict):
        write_artifact_json(path, payload)
        return
    raise TypeError(f"Unsupported hierarchical audit payload type: {type(payload)!r}.")


def write_input_artifact(
    *,
    stage_dir: Path | None,
    payload: dict[str, object],
) -> None:
    """Persist the stage input payload when audit output is enabled."""

    if stage_dir is None:
        return
    write_artifact_json(stage_dir / "input.json", payload)


def write_failure_artifact(
    *,
    stage_dir: Path | None,
    payload: dict[str, object],
) -> None:
    """Persist a stage failure payload when audit output is enabled."""

    if stage_dir is None:
        return
    write_artifact_json(stage_dir / "failure.json", payload)
