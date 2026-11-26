"""Typed contracts for the hierarchical Hyperpriors strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from hypergoal.optimization.hyperpriors.actions.types import SemanticStrength


@dataclass(frozen=True, slots=True)
class SemanticTypeSignature:
    kind: Literal["alias", "leaf", "seq", "target", "tensor"]
    name: str
    args: tuple["SemanticTypeSignature", ...] = ()
    tensor_dimension: int | None = None
    tensor_data: str | None = None
    tensor_structure: str | None = None


@dataclass(frozen=True, slots=True)
class NestedSelectorRef:
    """One host selector through which a nested cluster's algorithms are sampled."""

    host_algorithm_id: str
    selector: str
    gate: str | None


@dataclass(frozen=True, slots=True)
class ClusterDescriptor:
    cluster_id: str
    normalized_input_types: tuple[str, ...]
    normalized_output_type: str
    algorithm_ids: tuple[str, ...]
    reachable_from_root: bool
    can_reach_end: bool
    min_depth_from_root: int | None
    min_depth_to_end: int | None
    nested_selectors: tuple[NestedSelectorRef, ...] = ()


@dataclass(frozen=True, slots=True)
class ClusterInventorySurface:
    run_id: str
    generation: int
    clusters: tuple[ClusterDescriptor, ...]
    max_focused_clusters: int


@dataclass(frozen=True, slots=True)
class FocusedCluster:
    cluster_id: str
    priority_ratio: float
    rationale: str
    algorithm_quota: int
    parameter_quota: int


@dataclass(frozen=True, slots=True)
class ExploratoryCluster:
    cluster_id: str
    rationale: str
    algorithm_quota: int
    parameter_quota: int


@dataclass(frozen=True, slots=True)
class ExcludedCluster:
    cluster_id: str
    rationale: str


@dataclass(frozen=True, slots=True)
class ClusterAssessmentDecision:
    reasoning: str
    focused_clusters: tuple[FocusedCluster, ...]
    exploratory_clusters: tuple[ExploratoryCluster, ...]
    excluded_clusters: tuple[ExcludedCluster, ...]
    cluster_assessment_summary: str
    confidence: float


AlgorithmVerdict: TypeAlias = Literal[
    "exploit",
    "explore",
    "rescue",
    "avoid",
    "neutral",
]


@dataclass(frozen=True, slots=True)
class AlgorithmAssessment:
    algorithm_id: str
    verdict: AlgorithmVerdict
    strength: SemanticStrength | None
    confidence: float
    rationale: str | None


@dataclass(frozen=True, slots=True)
class AlgorithmAssessmentDecision:
    reasoning: str
    cluster_id: str
    algorithm_assessments: tuple[AlgorithmAssessment, ...]
    algorithm_assessment_summary: str
    confidence: float
    rejected_assessments: tuple["RejectedAlgorithmAssessment", ...] = field(
        default_factory=tuple
    )

    @property
    def eligible_algorithm_ids(self) -> tuple[str, ...]:
        return tuple(
            assessment.algorithm_id
            for assessment in self.algorithm_assessments
            if assessment.verdict in {"exploit", "explore", "rescue"}
        )


AlgorithmAssessmentRejectionReason: TypeAlias = Literal[
    "malformed_assessment",
    "unknown_algorithm",
    "duplicate_algorithm_id",
    "invalid_verdict",
    "missing_strength",
    "invalid_confidence",
    "missing_rationale",
    "invalid_field",
]


@dataclass(frozen=True, slots=True)
class RejectedAlgorithmAssessment:
    assessment: dict[str, object]
    reason: AlgorithmAssessmentRejectionReason
    details: dict[str, object]


@dataclass(frozen=True, slots=True)
class CategoricalParameterActionProposal:
    action_type: Literal["PreferCategorical", "AvoidCategorical"]
    target: str
    option_label: str
    strength: SemanticStrength
    confidence: float
    rationale: str


@dataclass(frozen=True, slots=True)
class NumericPriorActionProposal:
    action_type: Literal["SetNumericPrior"]
    target: str
    mean: float
    dev: float
    strength: SemanticStrength
    confidence: float
    rationale: str


@dataclass(frozen=True, slots=True)
class ClampNumericActionProposal:
    action_type: Literal["ClampNumeric"]
    target: str
    lo: float
    hi: float
    confidence: float
    rationale: str


@dataclass(frozen=True, slots=True)
class NumericDiversifyActionProposal:
    action_type: Literal["DiversifyNumericPrior"]
    target: str
    lo: float
    hi: float
    strength: SemanticStrength
    confidence: float
    rationale: str


@dataclass(frozen=True, slots=True)
class BooleanPriorActionProposal:
    action_type: Literal["SetBooleanPrior"]
    target: str
    p_true: float
    strength: SemanticStrength
    confidence: float
    rationale: str


ParameterActionProposal: TypeAlias = (
    CategoricalParameterActionProposal
    | NumericPriorActionProposal
    | ClampNumericActionProposal
    | NumericDiversifyActionProposal
    | BooleanPriorActionProposal
)

ParameterActionRejectionReason: TypeAlias = Literal[
    "malformed_action",
    "unknown_target",
    "forbidden_target",
    "missing_rationale",
    "missing_confidence",
    "invalid_confidence",
    "missing_strength",
    "missing_option_label",
    "unknown_option_label",
    "invalid_field",
    "kind_mismatch",
    "mean_oob",
    "dev_oob",
    "invalid_clamp",
    "diversify_range_oob",
    "p_true_oob",
    "unsupported_action_type",
]

ParameterActionCoercionReason: TypeAlias = Literal["categorical_boolean_intent"]

CategoricalParameterProposal = CategoricalParameterActionProposal
NumericPriorProposal = NumericPriorActionProposal
NumericClampProposal = ClampNumericActionProposal
NumericDiversifyProposal = NumericDiversifyActionProposal
BooleanParameterActionProposal = BooleanPriorActionProposal


@dataclass(frozen=True, slots=True)
class RejectedParameterAction:
    action: dict[str, object]
    reason: ParameterActionRejectionReason
    details: dict[str, object]


@dataclass(frozen=True, slots=True)
class CoercedParameterAction:
    original_action: dict[str, object]
    coerced_action: ParameterActionProposal
    reason: ParameterActionCoercionReason
    details: dict[str, object]


@dataclass(frozen=True, slots=True)
class ParameterRefinementDecision:
    reasoning: str
    cluster_id: str
    actions: tuple[ParameterActionProposal, ...]
    rejected_actions: tuple[RejectedParameterAction, ...]
    coerced_actions: tuple[CoercedParameterAction, ...]
    parameter_refinement_summary: str
    confidence: float


@dataclass(frozen=True, slots=True)
class PriorMemoryEntry:
    """One prior generation memory entry with metadata for temporal grounding."""

    generation: int
    summary: str
    observed_generation: int | None = None
    generation_best_fitness: float | None = None
    best_so_far_fitness: float | None = None


@dataclass(frozen=True, slots=True)
class GenerationMemoryRecord:
    reasoning: str
    cluster_assessment_summary: str
    algorithm_assessment_summary: str
    parameter_refinement_summary: str
    continuity_summary: str
    observed_generation: int | None = None
    generation_best_fitness: float | None = None
    best_so_far_fitness: float | None = None
