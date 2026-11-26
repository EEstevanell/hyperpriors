"""Run metadata persistence helpers for AutoML runtime."""

from __future__ import annotations

import json
from pathlib import Path


def persist_search_space_metadata(
    *, run_root: Path, run_id: str, metadata: dict[str, object]
) -> Path:
    meta_dir = run_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "search_space.json"
    payload = {"run_id": run_id, **metadata}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def persist_run_config_metadata(
    *, run_root: Path, run_id: str, metadata: dict[str, object]
) -> Path:
    meta_dir = run_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "run_config.json"
    payload = {"run_id": run_id, **metadata}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def persist_search_registry_manifest(
    *, run_root: Path, run_id: str, metadata: dict[str, object]
) -> Path:
    meta_dir = run_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "search_registry_manifest.json"
    payload = {"run_id": run_id, **metadata}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
