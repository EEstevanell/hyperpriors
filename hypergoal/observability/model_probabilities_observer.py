"""Opt-in observer writing raw probability-model artifacts per generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Sequence

from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.optimization.search.model_probabilities_artifact import (
    build_model_probabilities_raw_payload,
)
from hypergoal.optimization.search.model_updates import (
    ModelDriftSummary,
    ModelUpdateRecord,
)
from hypergoal.optimization.sampling.model import ProbabilityModel

SearchState = object
SearchResult = object


@dataclass(slots=True)
class ModelProbabilitiesArtifactObserver:
    """Write one raw probability artifact per generation update batch.

    Usage:
        Pass this observer through `observers=[...]` when calling `AutoML.fit/search`.
    """

    output_dir: Path | None = None
    dir_name: str = "model_probabilities_raw"
    _resolved_output_dir: Path | None = field(default=None, init=False)
    _written_generations: set[int] = field(default_factory=set, init=False)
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
        resolved_output_dir = self._resolve_output_dir(state=state)
        run_id = self._resolve_run_id(state=state, updates=None)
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
        _ = generation

    def on_model_update_batch(
        self,
        state: SearchState,
        generation: int,
        updates: list[ModelUpdateRecord],
        summary: ModelDriftSummary,
    ) -> None:
        _ = summary
        if not updates:
            return

        resolved_output_dir = self._resolve_output_dir(state=state)
        run_id = self._resolve_run_id(state=state, updates=updates)
        self._initialize_run(
            run_id=run_id,
            output_dir=resolved_output_dir,
            force_reset=False,
        )

        generation_index = int(generation)
        if generation_index in self._written_generations:
            return

        base_model = getattr(state, "base_model", None)
        if not isinstance(base_model, ProbabilityModel):
            raise TypeError(
                "ModelProbabilitiesArtifactObserver requires state.base_model "
                "to be a ProbabilityModel."
            )

        payload = build_model_probabilities_raw_payload(
            run_id=run_id,
            generation=generation_index,
            model=base_model,
            updates=updates,
        )

        target = (
            resolved_output_dir / f"model_probabilities.raw.g{generation_index}.json"
        )
        target.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        self._written_generations.add(generation_index)

    def on_run_end(self, results: Sequence[SearchResult]) -> None:
        _ = results

    @property
    def should_stop(self) -> bool:
        return False

    def _resolve_run_id(
        self,
        *,
        state: SearchState,
        updates: list[ModelUpdateRecord] | None,
    ) -> str:
        state_run_id = getattr(state, "run_id", None)
        if isinstance(state_run_id, str) and state_run_id:
            return state_run_id

        if updates is not None:
            update_run_ids = sorted({str(row.run_id) for row in updates if row.run_id})
            if len(update_run_ids) == 1:
                return update_run_ids[0]

        raise ValueError("Unable to resolve run_id for model probabilities artifact.")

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
        self._written_generations.clear()
        self._active_run_id = run_id
        self._resolved_output_dir = output_dir
        self._run_initialized = True

    def _resolve_output_dir(self, *, state: SearchState) -> Path:
        if self.output_dir is not None:
            return self.output_dir

        artifacts_root = getattr(state, "artifacts_root", None)
        if not isinstance(artifacts_root, Path):
            raise ValueError(
                "ModelProbabilitiesArtifactObserver requires state.artifacts_root when "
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
