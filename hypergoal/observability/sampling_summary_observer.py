"""Opt-in observer writing sampling summary artifacts per generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Sequence

from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.optimization.search.sampling_summary_artifact import (
    build_sampling_summary_payload,
)

SearchState = object
SearchResult = object


@dataclass(slots=True)
class SamplingSummaryArtifactObserver:
    """Write one sampling summary artifact per generation.

    The artifact is derived from canonical Generation evidence and is intended purely for operator
    debugging/inspection (not as a replacement for evidence persistence).
    """

    output_dir: Path | None = None
    dir_name: str = "sampling"
    _resolved_output_dir: Path | None = field(default=None, init=False)
    _active_run_id: str | None = field(default=None, init=False)
    _run_initialized: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.output_dir is not None:
            if not isinstance(self.output_dir, Path):
                raise TypeError("output_dir must be a pathlib.Path instance.")
            if self.output_dir.exists() and not self.output_dir.is_dir():
                raise ValueError("output_dir must be a directory path.")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._resolved_output_dir = self.output_dir
            return

        self.dir_name = _validate_dir_name(self.dir_name)

    def on_run_start(self, state: SearchState) -> None:
        run_id = getattr(state, "run_id", None)
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("SamplingSummaryArtifactObserver requires state.run_id.")
        resolved_output_dir = self._resolve_output_dir(state=state)
        self._initialize_run(
            run_id=run_id,
            output_dir=resolved_output_dir,
            force_reset=True,
        )

    def on_generation_start(self, state: SearchState, generation: int) -> None:
        _ = state, generation

    def on_pipeline_sampled(
        self,
        state: SearchState,
        pipeline_repr: str,
        source: str,
        pipeline_hash: str | None = None,
        pipeline_json: dict[str, JsonValue] | None = None,
    ) -> None:
        _ = state, pipeline_repr, source, pipeline_hash, pipeline_json

    def on_evaluation_start(
        self,
        state: SearchState,
        generation: int,
        pipeline_hash: str,
        source: str,
        index: int,
        total: int,
        evaluation_seq: int,
    ) -> None:
        _ = state, generation, pipeline_hash, source, index, total, evaluation_seq

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        _ = evidence

    def on_generation_end(self, generation: Generation) -> None:
        run_id = self._active_run_id
        if not isinstance(run_id, str) or not run_id:
            # Defensive: observers should always see on_run_start first, but keep behavior explicit.
            raise RuntimeError(
                "SamplingSummaryArtifactObserver received on_generation_end before on_run_start."
            )
        output_dir = self._resolved_output_dir
        if output_dir is None:
            raise RuntimeError(
                "SamplingSummaryArtifactObserver requires a resolved output directory "
                "before on_generation_end."
            )

        payload = build_sampling_summary_payload(run_id=run_id, generation=generation)
        gen_dir = output_dir / f"gen_{int(generation.number):04d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        target = gen_dir / "sampling_summary.json"
        target.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

    def on_run_end(self, results: Sequence[SearchResult]) -> None:
        _ = results

    @property
    def should_stop(self) -> bool:
        return False

    def _initialize_run(
        self, *, run_id: str, output_dir: Path, force_reset: bool
    ) -> None:
        should_reset = (
            force_reset or not self._run_initialized or self._active_run_id != run_id
        )
        should_reset = should_reset or self._resolved_output_dir != output_dir
        if not should_reset:
            return
        self._clear_output_dir(output_dir=output_dir)
        self._active_run_id = run_id
        self._resolved_output_dir = output_dir
        self._run_initialized = True

    def _resolve_output_dir(self, *, state: SearchState) -> Path:
        if self.output_dir is not None:
            return self.output_dir

        artifacts_root = getattr(state, "artifacts_root", None)
        if not isinstance(artifacts_root, Path):
            raise ValueError(
                "SamplingSummaryArtifactObserver requires state.artifacts_root when "
                "output_dir is not provided; missing artifacts_root violates the "
                "run-scoped artifact contract."
            )
        resolved = (artifacts_root / self.dir_name).resolve(strict=False)
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def _clear_output_dir(self, *, output_dir: Path) -> None:
        if output_dir.exists():
            if not output_dir.is_dir():
                raise ValueError("output_dir must be a directory path.")
            for child in output_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            return
        output_dir.mkdir(parents=True, exist_ok=True)


def _validate_dir_name(dir_name: str) -> str:
    resolved = str(dir_name).strip()
    if not resolved:
        raise ValueError("dir_name must be a non-empty string.")
    if "/" in resolved or "\\" in resolved:
        raise ValueError("dir_name must be a single path segment.")
    return resolved
