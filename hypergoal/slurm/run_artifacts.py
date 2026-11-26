"""Run-scoped persistence helpers for SLURM command operations."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import re

_SLURM_EVENT_SCHEMA_VERSION = "slurm_event.v1"
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def create_run_dir(run_id: str, *, root: Path | None = None) -> Path:
    """Create (or reuse) one run directory under the SLURM runs root."""

    normalized_run_id = validate_run_id(run_id)

    target_root = root or (Path(".hypergoal") / "runs" / "slurm")
    run_dir = (target_root / normalized_run_id).resolve(strict=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def validate_run_id(run_id: str) -> str:
    """Validate one SLURM run id token and return its normalized form."""

    normalized_run_id = run_id.strip()
    if not normalized_run_id:
        raise ValueError("run_id must be a non-empty string.")
    if normalized_run_id in {".", ".."}:
        raise ValueError("run_id must not be '.' or '..'.")
    if "/" in normalized_run_id or "\\" in normalized_run_id:
        raise ValueError("run_id must be one path segment without separators.")
    if not _RUN_ID_PATTERN.fullmatch(normalized_run_id):
        raise ValueError(
            "run_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$ "
            "(letters, digits, '_' and '-', up to 128 chars)."
        )

    return normalized_run_id


def write_submission_manifest(run_dir: Path, payload: Mapping[str, object]) -> Path:
    """Write deterministic `submission.json` payload for one run."""

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "submission.json"
    path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def append_event(run_dir: Path, event: Mapping[str, object]) -> None:
    """Append one JSONL event row with required schema metadata."""

    run_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(event)
    payload.setdefault("schema_version", _SLURM_EVENT_SCHEMA_VERSION)
    payload.setdefault("timestamp", _utc_now_iso())

    events_path = run_dir / "events.jsonl"
    with events_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload, sort_keys=True) + "\n")


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
