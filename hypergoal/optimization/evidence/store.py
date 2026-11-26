"""JSONL persistence for Evidence generations."""

from __future__ import annotations

import json
import re
from pathlib import Path

from hypergoal.optimization.evidence.serialization import (
    pipeline_evidence_from_dict,
    pipeline_evidence_to_dict,
)
from hypergoal.optimization.evidence.types import Generation

_GEN_FILE_RE = re.compile(r"gen_(\d+)\.jsonl$")


class EvidenceStore:
    """Simple disk persistence for Generation objects."""

    def __init__(self, evidence_root: Path):
        if evidence_root is None:
            raise ValueError("evidence_root must be provided.")
        self.evidence_root = Path(evidence_root)
        self.evidence_root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def open(
        cls,
        run_id: str,
        *,
        base_path: Path | None = None,
        run_root: Path | None = None,
    ) -> "EvidenceStore":
        """Open a run-scoped EvidenceStore for analysis."""

        if run_root is not None:
            evidence_root = Path(run_root) / "evidence"
            return cls(evidence_root)
        if base_path is not None:
            evidence_root = Path(base_path) / run_id / "evidence"
            return cls(evidence_root)
        raise ValueError("EvidenceStore.open requires run_root or base_path.")

    def persist(self, generation: Generation) -> None:
        """Write a generation to disk as JSONL."""

        gen_file = self._generation_file(generation.number)
        with gen_file.open("w", encoding="utf-8") as handle:
            for evidence in generation.evidence:
                payload = pipeline_evidence_to_dict(evidence)
                handle.write(json.dumps(payload, sort_keys=True, allow_nan=True))
                handle.write("\n")

    def load(self, gen_num: int) -> Generation | None:
        """Load a single generation by number."""

        gen_file = self._generation_file(gen_num)
        if not gen_file.exists():
            return None

        evidence_list = []
        with gen_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                evidence_list.append(pipeline_evidence_from_dict(payload))
        return Generation(number=gen_num, evidence=tuple(evidence_list))

    def load_all(self) -> list[Generation]:
        """Load all generations from disk (sorted by generation number)."""

        gen_files = [
            path
            for path in self.evidence_root.glob("gen_*.jsonl")
            if _GEN_FILE_RE.match(path.name)
        ]
        gen_files = sorted(gen_files, key=self._generation_number_from_path)
        generations: list[Generation] = []
        for gen_file in gen_files:
            gen_num = self._generation_number_from_path(gen_file)
            generation = self.load(gen_num)
            if generation is not None:
                generations.append(generation)
        return generations

    def generation_count(self) -> int:
        """Return the number of generation files persisted."""

        return len(list(self.evidence_root.glob("gen_*.jsonl")))

    def _generation_file(self, gen_num: int) -> Path:
        if isinstance(gen_num, bool) or not isinstance(gen_num, int):
            raise ValueError("gen_num must be an int.")
        if gen_num < 0:
            raise ValueError("gen_num must be >= 0.")
        return self.evidence_root / f"gen_{gen_num:04d}.jsonl"

    def _generation_number_from_path(self, path: Path) -> int:
        match = _GEN_FILE_RE.match(path.name)
        if match is None:
            raise ValueError(f"Invalid generation filename: {path.name}")
        return int(match.group(1))
