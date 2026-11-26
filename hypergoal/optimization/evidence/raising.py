"""Raising-step encoding on failure evidence.

Failure evidence records the pipeline step that raised (or was running when a limit stopped the
worker) in three `PipelineEvidence.custom` keys. The writer always emits all three; the reader
distinguishes three states:

- all keys absent: the run predates the record (`"not_recorded"`);
- all values None: recorded, but the step is unknown (`"unknown"`);
- all values set: the `RaisingStep`.
"""

from __future__ import annotations

from typing import Literal, Mapping, TypeAlias

from hypergoal.core.pipeline import RaisingStep
from hypergoal.optimization.evidence.types import JsonScalar, PipelineEvidence

RAISING_STEP_INDEX_KEY = "raising_step_index"
RAISING_STEP_KEY = "raising_step"
RAISING_ALGORITHM_KEY = "raising_algorithm"

_RAISING_KEYS = (RAISING_STEP_INDEX_KEY, RAISING_STEP_KEY, RAISING_ALGORITHM_KEY)

RaisingAttribution: TypeAlias = RaisingStep | Literal["unknown", "not_recorded"]


def raising_step_custom_fields(step: RaisingStep | None) -> dict[str, JsonScalar]:
    """Return the `custom` fields encoding `step` (all None when the step is unknown)."""

    if step is None:
        return {key: None for key in _RAISING_KEYS}
    return {
        RAISING_STEP_INDEX_KEY: step.index,
        RAISING_STEP_KEY: step.step,
        RAISING_ALGORITHM_KEY: step.algorithm,
    }


def raising_attribution(evidence: PipelineEvidence) -> RaisingAttribution:
    """Decode the raising step recorded on `evidence`.

    Raises:
        ValueError: If only some keys are present, values have the wrong type or are only
            partially None, or the step does not match `pipeline_json["algorithms"]`.
    """

    custom = evidence.custom
    present = [key for key in _RAISING_KEYS if key in custom]
    if not present:
        return "not_recorded"
    if len(present) != len(_RAISING_KEYS):
        raise ValueError(
            f"Evidence {evidence.evaluation_id} records only {present} of the raising-step "
            f"keys {list(_RAISING_KEYS)}."
        )

    index = custom[RAISING_STEP_INDEX_KEY]
    step = custom[RAISING_STEP_KEY]
    algorithm = custom[RAISING_ALGORITHM_KEY]
    if index is None and step is None and algorithm is None:
        return "unknown"
    if (
        not isinstance(index, int)
        or isinstance(index, bool)
        or not isinstance(step, str)
        or not isinstance(algorithm, str)
    ):
        raise ValueError(
            f"Evidence {evidence.evaluation_id} has a malformed raising step: "
            f"index={index!r}, step={step!r}, algorithm={algorithm!r}."
        )
    record = RaisingStep(index=index, step=step, algorithm=algorithm)
    _check_against_pipeline(record, evidence)
    return record


def _check_against_pipeline(record: RaisingStep, evidence: PipelineEvidence) -> None:
    algorithms = evidence.pipeline_json.get("algorithms")
    if not isinstance(algorithms, list) or record.index >= len(algorithms):
        raise ValueError(
            f"Evidence {evidence.evaluation_id} raising step index {record.index} is outside "
            "its pipeline_json algorithms."
        )
    entry = algorithms[record.index]
    name = entry.get("name") if isinstance(entry, Mapping) else None
    if not isinstance(name, str) or name.split(".")[-1] != record.step:
        raise ValueError(
            f"Evidence {evidence.evaluation_id} raising step {record.step!r} does not match "
            f"pipeline_json algorithm {record.index} ({name!r})."
        )
