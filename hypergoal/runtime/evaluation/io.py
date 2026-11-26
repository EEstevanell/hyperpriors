"""Evaluation I/O configuration and workspace utilities.

This module provides:
- `EvaluationIOConfig`: a small, serializable config that controls where evaluation outputs go.
- Workspace allocation helpers for per-evaluation scratch/artifacts directories.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class EvaluationIOConfig:
    """Configure evaluation output locations and retention policies."""

    run_root: Path | None = None
    evidence_root: Path | None = None
    artifacts_root: Path | None = None
    scratch_root: Path | None = None

    keep_artifacts: bool = True
    keep_evidence: bool = True
    clean_scratch: bool = True
    scratch_ttl_seconds: int | None = 86_400

    def resolved(self) -> "ResolvedEvaluationIOConfig":
        """Resolve default roots based on `run_root` and OS temp."""

        if self.run_root is not None:
            evidence_root = self.evidence_root or (self.run_root / "evidence")
            artifacts_root = self.artifacts_root or (self.run_root / "artifacts")
            scratch_root = self.scratch_root or (self.run_root / "scratch")
        else:
            evidence_root = self.evidence_root
            artifacts_root = self.artifacts_root
            scratch_root = self.scratch_root or _default_scratch_root()

        return ResolvedEvaluationIOConfig(
            evidence_root=evidence_root,
            artifacts_root=artifacts_root,
            scratch_root=scratch_root,
            keep_artifacts=self.keep_artifacts,
            keep_evidence=self.keep_evidence,
            clean_scratch=self.clean_scratch,
            scratch_ttl_seconds=self.scratch_ttl_seconds,
        )


@dataclass(frozen=True, slots=True)
class ResolvedEvaluationIOConfig:
    evidence_root: Path | None
    artifacts_root: Path | None
    scratch_root: Path

    keep_artifacts: bool
    keep_evidence: bool
    clean_scratch: bool
    scratch_ttl_seconds: int | None


@dataclass(frozen=True, slots=True)
class EvaluationWorkspace:
    """Concrete evaluation-scoped directories."""

    evaluation_id: str
    scratch_dir: Path
    artifacts_dir: Path | None


def _resolve_artifact_dir_name(
    *, evaluation_id: str, evaluation_seq: int | None
) -> str:
    if evaluation_seq is not None and evaluation_seq > 0:
        return f"eval-{evaluation_seq}"
    return f"eval-{evaluation_id}"


def _default_scratch_root() -> Path:
    # Dedicated root under OS temp for HyperGOAL scratch, safe to reap.
    return Path(tempfile.gettempdir()) / "hypergoal" / "scratch"


def reap_stale_scratch(*, scratch_root: Path, ttl_seconds: int) -> int:
    """Best-effort deletion of stale scratch directories.

    Safety:
    - deletes only direct children of `scratch_root` with prefix `eval-`
    - does not follow symlinks for directory checks
    """

    if ttl_seconds <= 0:
        return 0

    try:
        scratch_root.mkdir(parents=True, exist_ok=True)
    except Exception:
        return 0

    now = time.time()
    removed = 0
    try:
        with os.scandir(scratch_root) as it:
            for entry in it:
                if not entry.name.startswith("eval-"):
                    continue
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    mtime = entry.stat(follow_symlinks=False).st_mtime
                except FileNotFoundError:
                    continue
                if (now - mtime) <= ttl_seconds:
                    continue
                try:
                    shutil.rmtree(entry.path)
                    removed += 1
                except Exception:
                    # Best-effort: never fail the run because reaping failed.
                    continue
    except FileNotFoundError:
        return 0

    return removed


@contextmanager
def evaluation_workspace(
    io: EvaluationIOConfig,
    *,
    evaluation_seq: int | None = None,
) -> Iterator[EvaluationWorkspace]:
    """Allocate evaluation-scoped directories and clean scratch on exit."""

    resolved = io.resolved()
    scratch_root = resolved.scratch_root
    scratch_root.mkdir(parents=True, exist_ok=True)

    if resolved.scratch_ttl_seconds is not None:
        reap_stale_scratch(
            scratch_root=scratch_root, ttl_seconds=resolved.scratch_ttl_seconds
        )

    if resolved.evidence_root is not None:
        resolved.evidence_root.mkdir(parents=True, exist_ok=True)
    if resolved.artifacts_root is not None:
        resolved.artifacts_root.mkdir(parents=True, exist_ok=True)

    evaluation_id = uuid.uuid4().hex
    scratch_dir = scratch_root / f"eval-{evaluation_id}"
    scratch_dir.mkdir(parents=True, exist_ok=False)

    artifacts_dir: Path | None = None
    if resolved.artifacts_root is not None:
        artifacts_dir = resolved.artifacts_root / _resolve_artifact_dir_name(
            evaluation_id=evaluation_id,
            evaluation_seq=evaluation_seq,
        )
        artifacts_dir.mkdir(parents=True, exist_ok=False)

    ws = EvaluationWorkspace(
        evaluation_id=evaluation_id,
        scratch_dir=scratch_dir,
        artifacts_dir=artifacts_dir,
    )

    try:
        yield ws
    finally:
        if resolved.clean_scratch:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        if not resolved.keep_artifacts and artifacts_dir is not None:
            shutil.rmtree(artifacts_dir, ignore_errors=True)
        elif artifacts_dir is not None and artifacts_dir.exists():
            try:
                next(artifacts_dir.iterdir())
            except StopIteration:
                artifacts_dir.rmdir()
            except FileNotFoundError:
                pass
            except OSError:
                pass
