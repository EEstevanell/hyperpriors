"""Typed Action DSL models for Hyperpriors (production v1).

These dataclasses are the internal IR for:
- ActionEnvelope payloads (structured output / strategy-produced),
- ActionSurfaceIndex payloads (strategy-produced audit artifact),
- actions and constraints that operate on the Effective model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from hypergoal.optimization.hyperpriors.actions.predicates import PredicateAst

SemanticStrength: TypeAlias = Literal["weak", "moderate", "strong"]

# ---- ActionEnvelope (structured output) ----


@dataclass(frozen=True, slots=True)
class PreferCategorical:
    type: Literal["PreferCategorical"]
    chunk_id: str
    target: str
    option_idx: int
    strength: SemanticStrength
    confidence: float
    rationale: str | None


@dataclass(frozen=True, slots=True)
class AvoidCategorical:
    type: Literal["AvoidCategorical"]
    chunk_id: str
    target: str
    option_idx: int
    strength: SemanticStrength
    confidence: float
    rationale: str | None


@dataclass(frozen=True, slots=True)
class SetNumericPrior:
    type: Literal["SetNumericPrior"]
    chunk_id: str
    target: str
    mean: float
    dev: float
    strength: SemanticStrength
    confidence: float
    rationale: str | None


@dataclass(frozen=True, slots=True)
class ClampNumeric:
    type: Literal["ClampNumeric"]
    chunk_id: str
    target: str
    min: float
    max: float
    confidence: float
    rationale: str | None


@dataclass(frozen=True, slots=True)
class DiversifyNumericPrior:
    type: Literal["DiversifyNumericPrior"]
    chunk_id: str
    target: str
    min: float
    max: float
    strength: SemanticStrength
    confidence: float
    rationale: str | None


@dataclass(frozen=True, slots=True)
class SetBooleanPrior:
    type: Literal["SetBooleanPrior"]
    chunk_id: str
    target: str
    p_true: float
    strength: SemanticStrength
    confidence: float
    rationale: str | None


Action: TypeAlias = (
    PreferCategorical
    | AvoidCategorical
    | SetNumericPrior
    | ClampNumeric
    | DiversifyNumericPrior
    | SetBooleanPrior
)


@dataclass(frozen=True, slots=True)
class Resample:
    type: Literal["Resample"]
    predicate_ast: PredicateAst
    max_retries: int


@dataclass(frozen=True, slots=True)
class Reject:
    type: Literal["Reject"]
    predicate_ast: PredicateAst


Constraint: TypeAlias = Resample | Reject


@dataclass(frozen=True, slots=True)
class ActionEnvelope:
    schema_version: str
    run_id: str
    generation: int
    actions: tuple[Action, ...]
    constraints: tuple[Constraint, ...]
    notes: str | None


# ---- ActionSurfaceIndex (audit artifact) ----


@dataclass(frozen=True, slots=True)
class ActionSurfaceBudgets:
    max_actions: int
    strength_levels: tuple[SemanticStrength, ...]
    max_constraints: int
    max_resample_retries: int


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    chunk_id: str
    label: str
    token_budget_hint: int
    complexity_weight: float


@dataclass(frozen=True, slots=True)
class OptionCatalogEntry:
    option_idx: int
    label: str | None


@dataclass(frozen=True, slots=True)
class TargetOrdering:
    catalog_ordering: str
    notes: str


@dataclass(frozen=True, slots=True)
class CategoricalBounds:
    pass


@dataclass(frozen=True, slots=True)
class NumericBounds:
    mean_min: float
    mean_max: float
    dev_min: float
    dev_max: float
    clamp_min: float
    clamp_max: float


@dataclass(frozen=True, slots=True)
class BooleanBounds:
    p_true_min: float
    p_true_max: float


@dataclass(frozen=True, slots=True)
class CategoricalTarget:
    chunk_id: str
    target: str
    target_family: Literal["parameter", "algorithm_global", "algorithm_edge"]
    kind: Literal["categorical"]
    n_options: int
    option_catalog: tuple[OptionCatalogEntry, ...]
    ordering: TargetOrdering
    bounds: CategoricalBounds


@dataclass(frozen=True, slots=True)
class NumericTarget:
    chunk_id: str
    target: str
    kind: Literal["numeric"]
    bounds: NumericBounds


@dataclass(frozen=True, slots=True)
class BooleanTarget:
    chunk_id: str
    target: str
    kind: Literal["boolean"]
    bounds: BooleanBounds


ActionTarget: TypeAlias = CategoricalTarget | NumericTarget | BooleanTarget


@dataclass(frozen=True, slots=True)
class ActionSurfaceIndex:
    schema_version: str
    run_id: str
    generation: int
    created_at_utc: str
    strategy: str
    chunks: tuple[ChunkSpec, ...]
    targets: tuple[ActionTarget, ...]
    budgets: ActionSurfaceBudgets

    def target_lookup(self) -> dict[tuple[str, str], ActionTarget]:
        """Build a lookup map keyed by (chunk_id, target)."""

        return {(t.chunk_id, t.target): t for t in self.targets}
