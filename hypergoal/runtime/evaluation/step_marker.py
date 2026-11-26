"""Running-step marker for failures detected outside the worker.

A TIMEOUT, CRASH or process-kill OOM is detected by the parent process after the worker stopped,
so no exception (and no `RaisingStep`) reaches it. The worker therefore records the step it is
about to run in a small file inside the evaluation's scratch directory; the parent reads it while
the scratch directory still exists.

The marker is diagnostic metadata only. Writing it never fails an evaluation: on the first write
error the marker disables itself and removes its file, so later readings report "unknown" instead
of a stale step.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.pipeline import Pipeline, RaisingStep

_MARKER_FILENAME = "running_step.json"
_TMP_SUFFIX = ".tmp"


class RunningStepMarker:
    """Record the pipeline step currently running in `scratch_dir`."""

    def __init__(self, scratch_dir: str | Path) -> None:
        self._path = Path(scratch_dir) / _MARKER_FILENAME
        self._enabled = True

    def enter(self, index: int, step: Algorithm) -> None:
        """Mark `step` (at `index` in `Pipeline.steps`) as running."""

        self._write({"index": index, "step": type(step).__name__})

    def clear(self) -> None:
        """Mark that no step is running."""

        self._write({"index": None, "step": None})

    def _write(self, payload: Mapping[str, int | str | None]) -> None:
        if not self._enabled:
            return
        tmp_path = self._path.with_name(self._path.name + _TMP_SUFFIX)
        try:
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            # Atomic on POSIX and Windows: a reader sees the previous or the new marker, never a
            # partial one, even when the worker is killed mid-write.
            os.replace(tmp_path, self._path)
        except Exception:
            # A stale marker would misattribute a later limit failure, so stop recording and
            # remove it: later readings become "unknown" and the evaluation is unaffected.
            self._enabled = False
            for path in (tmp_path, self._path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


def run_with_step_marker(
    pipeline: Pipeline,
    *,
    root_values: Mapping[type, object],
    marker: RunningStepMarker | None,
) -> dict[type, object]:
    """Run `pipeline`, recording each step in `marker` before it runs.

    The marker is cleared only after a successful run: when a step raises, the exception carries
    its own `RaisingStep`, which is authoritative.
    """

    if marker is None:
        return pipeline.run(root_values=root_values)
    values = pipeline.run(root_values=root_values, on_step_start=marker.enter)
    marker.clear()
    return values


def read_running_step(scratch_dir: str | Path) -> RaisingStep | None:
    """Return the step marked as running in `scratch_dir`, or None when none is.

    Raises:
        OSError: If an existing marker cannot be read.
        ValueError: If the marker content is malformed. Writes are atomic, so malformed content
            indicates a bug rather than a worker killed mid-write.
    """

    path = Path(scratch_dir) / _MARKER_FILENAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        payload: object = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed running-step marker {path}: {text!r}") from e
    if not isinstance(payload, dict) or set(payload) != {"index", "step"}:
        raise ValueError(f"Malformed running-step marker {path}: {payload!r}")
    index = payload["index"]
    step = payload["step"]
    if index is None and step is None:
        return None
    if (
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or not isinstance(step, str)
        or not step
    ):
        raise ValueError(f"Malformed running-step marker {path}: {payload!r}")
    return RaisingStep(index=index, step=step, algorithm=step)
