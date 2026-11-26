"""Evidence types and persistence (optimization layer)."""

from hypergoal.optimization.evidence.raising import (
    RAISING_ALGORITHM_KEY,
    RAISING_STEP_INDEX_KEY,
    RAISING_STEP_KEY,
    RaisingAttribution,
    raising_attribution,
    raising_step_custom_fields,
)
from hypergoal.optimization.evidence.serialization import (
    generation_from_dict,
    generation_to_dict,
    pipeline_evidence_from_dict,
    pipeline_evidence_to_dict,
)
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.evidence.types import (
    ExecutionStatusStr,
    Generation,
    JsonScalar,
    JsonValue,
    PipelineJson,
    PipelineEvidence,
)

__all__ = [
    "RAISING_ALGORITHM_KEY",
    "RAISING_STEP_INDEX_KEY",
    "RAISING_STEP_KEY",
    "EvidenceStore",
    "ExecutionStatusStr",
    "Generation",
    "JsonScalar",
    "JsonValue",
    "PipelineJson",
    "PipelineEvidence",
    "RaisingAttribution",
    "generation_from_dict",
    "generation_to_dict",
    "pipeline_evidence_from_dict",
    "pipeline_evidence_to_dict",
    "raising_attribution",
    "raising_step_custom_fields",
]
