from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergoal.slurm.run_artifacts import (
    append_event,
    create_run_dir,
    write_submission_manifest,
)


def test_create_run_dir_and_manifest(tmp_path: Path) -> None:
    run_dir = create_run_dir("run-001", root=tmp_path)

    manifest_path = write_submission_manifest(
        run_dir,
        {
            "profile_name": "default",
            "settings": {"partition": "debug"},
            "origins": {"partition": "profile:default"},
            "sbatch_tokens": ["sbatch", "--parsable"],
            "payload_command": ["echo", "hello"],
            "cwd": "/tmp/demo",
            "timestamp": "2026-03-05T12:00:00Z",
            "job_id": "12345",
            "stream_paths": {"out": "/tmp/slurm.out", "err": "/tmp/slurm.err"},
        },
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["profile_name"] == "default"
    assert payload["job_id"] == "12345"


def test_append_event_writes_schema_version(tmp_path: Path) -> None:
    run_dir = create_run_dir("run-002", root=tmp_path)

    append_event(run_dir, {"event_type": "submit_requested", "job_id": None})
    append_event(
        run_dir,
        {
            "schema_version": "slurm_event.v1",
            "event_type": "submit_succeeded",
            "job_id": "123",
        },
    )

    events_path = run_dir / "events.jsonl"
    lines = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(lines) == 2
    assert lines[0]["schema_version"] == "slurm_event.v1"
    assert lines[0]["event_type"] == "submit_requested"
    assert lines[1]["job_id"] == "123"


@pytest.mark.parametrize(
    "run_id",
    ["", " ", ".", "..", "bad/id", "bad\\id", "bad.id", "_leading"],
)
def test_create_run_dir_rejects_invalid_run_id(run_id: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_id"):
        create_run_dir(run_id, root=tmp_path)
