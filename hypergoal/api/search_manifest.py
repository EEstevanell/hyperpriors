"""Manifest loading helpers for post-search inference APIs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hypergoal.api.pipeline_codec import PipelineCodec, PipelineSpec
from hypergoal.optimization.evidence.store import EvidenceStore


@dataclass(frozen=True, slots=True)
class ManifestCandidateRecord:
    """Successful persisted candidate recovered from run evidence."""

    evaluation_id: str
    generation: int
    fitness: tuple[float, ...]
    pipeline_hash: str
    pipeline_repr: str
    source: str
    spec: PipelineSpec


def load_manifest_candidates(*, evidence_root: Path) -> list[ManifestCandidateRecord]:
    """Load successful persisted candidate records from run evidence."""

    store = EvidenceStore(evidence_root)
    generations = store.load_all()
    records: list[ManifestCandidateRecord] = []

    for generation in generations:
        for evidence in generation.successful:
            if evidence.fitness is None or len(evidence.fitness) == 0:
                continue
            spec = PipelineCodec.spec_from_pipeline_json(evidence.pipeline_json)
            records.append(
                ManifestCandidateRecord(
                    evaluation_id=evidence.evaluation_id,
                    generation=int(evidence.generation),
                    fitness=tuple(float(value) for value in evidence.fitness),
                    pipeline_hash=evidence.pipeline_hash,
                    pipeline_repr=evidence.pipeline_repr,
                    source=evidence.source,
                    spec=spec,
                )
            )

    if not records:
        raise ValueError(
            "No successful evidence records found in run manifest under "
            f"{evidence_root}."
        )
    return records


def load_objective_metadata(
    *, run_config_metadata_path: Path
) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Load objective names/directions from persisted run metadata."""

    payload = json.loads(run_config_metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("run-config metadata payload must be a JSON object.")

    objective_names_raw = payload.get("objective_names")
    maximize_raw = payload.get("maximize")
    if not isinstance(objective_names_raw, list) or not objective_names_raw:
        raise ValueError(
            "run-config metadata must include non-empty objective_names list."
        )
    if not isinstance(maximize_raw, list) or not maximize_raw:
        raise ValueError("run-config metadata must include non-empty maximize list.")
    if len(objective_names_raw) != len(maximize_raw):
        raise ValueError(
            "run-config metadata objective_names/maximize lengths must match."
        )

    objective_names: list[str] = []
    maximize: list[bool] = []
    for index, name in enumerate(objective_names_raw):
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"run-config objective_names[{index}] must be a non-empty string."
            )
        objective_names.append(name)

    for index, direction in enumerate(maximize_raw):
        if not isinstance(direction, bool):
            raise ValueError(f"run-config maximize[{index}] must be boolean.")
        maximize.append(direction)

    return tuple(objective_names), tuple(maximize)
