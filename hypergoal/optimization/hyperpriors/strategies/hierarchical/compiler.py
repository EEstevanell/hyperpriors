"""Deterministic compilation for the hierarchical strategy."""

from __future__ import annotations

from dataclasses import dataclass

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
    SemanticStrength,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.budgeting import (
    verdict_priority,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessmentDecision,
    BooleanPriorActionProposal,
    CategoricalParameterActionProposal,
    ClampNumericActionProposal,
    ExploratoryCluster,
    FocusedCluster,
    NumericDiversifyActionProposal,
    NumericPriorActionProposal,
    ParameterRefinementDecision,
)

_GLOBAL_ALGORITHM_TARGET = "__ALGORITHM_GLOBAL__"


@dataclass(frozen=True, slots=True)
class CompiledClusterArtifacts:
    cluster_id: str
    algorithm_actions: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class CompiledHierarchicalEnvelope:
    envelope_payload: dict[str, object]
    cluster_artifacts: tuple[CompiledClusterArtifacts, ...]


def compile_hierarchical_action_envelope_payload(
    *,
    run_id: str,
    generation: int,
    final_surface: ActionSurfaceIndex,
    algorithm_routed_clusters: tuple[FocusedCluster | ExploratoryCluster, ...],
    focused_clusters: tuple[FocusedCluster, ...],
    algorithm_decisions: tuple[AlgorithmAssessmentDecision, ...],
    parameter_decisions: tuple[ParameterRefinementDecision, ...],
) -> CompiledHierarchicalEnvelope:
    """Compile Stage-2 verdicts and Stage-3 parameter actions into one envelope payload."""

    routed_by_id = {cluster.cluster_id: cluster for cluster in algorithm_routed_clusters}
    focused_by_id = {cluster.cluster_id: cluster for cluster in focused_clusters}
    algorithm_actions: list[dict[str, object]] = []
    cluster_artifacts: list[CompiledClusterArtifacts] = []
    for decision in algorithm_decisions:
        cluster = routed_by_id[decision.cluster_id]
        cluster_algorithm_actions = _compile_algorithm_actions_for_cluster(
            decision=decision,
            final_surface=final_surface,
            quota=cluster.algorithm_quota,
        )
        algorithm_actions.extend(cluster_algorithm_actions)
        cluster_artifacts.append(
            CompiledClusterArtifacts(
                cluster_id=cluster.cluster_id,
                algorithm_actions=tuple(cluster_algorithm_actions),
            )
        )

    parameter_actions: list[dict[str, object]] = []
    for decision in parameter_decisions:
        cluster = focused_by_id[decision.cluster_id]
        parameter_actions.extend(
            _compile_parameter_actions_for_cluster(
                decision=decision,
                final_surface=final_surface,
                quota=cluster.parameter_quota,
            )
        )

    return CompiledHierarchicalEnvelope(
        envelope_payload={
            "schema_version": "hyperpriors.action_envelope",
            "run_id": run_id,
            "generation": generation,
            "actions": [*algorithm_actions, *parameter_actions],
            "constraints": [],
            "notes": None,
        },
        cluster_artifacts=tuple(cluster_artifacts),
    )


def _compile_algorithm_actions_for_cluster(
    *,
    decision: AlgorithmAssessmentDecision,
    final_surface: ActionSurfaceIndex,
    quota: int,
) -> list[dict[str, object]]:
    global_target = _require_global_algorithm_target(final_surface)
    option_by_algorithm = {
        option.label: option.option_idx
        for option in global_target.option_catalog
        if option.label is not None
    }
    compiled: list[tuple[int, float, str, dict[str, object]]] = []
    for assessment in decision.algorithm_assessments:
        if assessment.verdict == "neutral":
            continue
        option_idx = option_by_algorithm.get(assessment.algorithm_id)
        if option_idx is None:
            raise HierarchicalStageValidationError(
                "Stage-2 assessment referenced an algorithm outside the final surface.",
                details={
                    "cluster_id": decision.cluster_id,
                    "algorithm_id": assessment.algorithm_id,
                },
            )
        action_type, strength = _compile_verdict_to_action(
            verdict=assessment.verdict,
            strength=assessment.strength,
        )
        compiled.append(
            (
                verdict_priority(assessment.verdict),
                -assessment.confidence,
                assessment.algorithm_id,
                {
                    "type": action_type,
                    "chunk_id": global_target.chunk_id,
                    "target": _GLOBAL_ALGORITHM_TARGET,
                    "option_idx": option_idx,
                    "strength": strength,
                    "confidence": float(assessment.confidence),
                    "rationale": _algorithm_rationale(assessment),
                },
            )
        )
    compiled.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in compiled[:quota]]


def _compile_parameter_actions_for_cluster(
    *,
    decision: ParameterRefinementDecision,
    final_surface: ActionSurfaceIndex,
    quota: int,
) -> list[dict[str, object]]:
    target_lookup = {target.target: target for target in final_surface.targets}
    compiled: list[tuple[float, str, dict[str, object]]] = []
    for action in decision.actions:
        target = target_lookup.get(action.target)
        if target is None:
            raise HierarchicalStageValidationError(
                "Stage-3 action referenced a target outside the final surface.",
                details={"cluster_id": decision.cluster_id, "target": action.target},
            )
        if isinstance(action, CategoricalParameterActionProposal):
            if not isinstance(target, CategoricalTarget):
                raise HierarchicalStageValidationError(
                    "Categorical parameter action referenced a non-categorical target.",
                    details={"target": action.target},
                )
            option_idx = _resolve_option_label(
                target=target,
                option_label=action.option_label,
            )
            compiled.append(
                (
                    action.confidence,
                    action.target,
                    {
                        "type": action.action_type,
                        "chunk_id": target.chunk_id,
                        "target": target.target,
                        "option_idx": option_idx,
                        "strength": action.strength,
                        "confidence": float(action.confidence),
                        "rationale": action.rationale,
                    },
                )
            )
        elif isinstance(action, NumericPriorActionProposal):
            if not isinstance(target, NumericTarget):
                raise HierarchicalStageValidationError(
                    "SetNumericPrior referenced a non-numeric target.",
                    details={"target": action.target},
                )
            compiled.append(
                (
                    action.confidence,
                    action.target,
                    {
                        "type": "SetNumericPrior",
                        "chunk_id": target.chunk_id,
                        "target": target.target,
                        "mean": action.mean,
                        "dev": action.dev,
                        "strength": action.strength,
                        "confidence": float(action.confidence),
                        "rationale": action.rationale,
                    },
                )
            )
        elif isinstance(action, ClampNumericActionProposal):
            if not isinstance(target, NumericTarget):
                raise HierarchicalStageValidationError(
                    "ClampNumeric referenced a non-numeric target.",
                    details={"target": action.target},
                )
            compiled.append(
                (
                    action.confidence,
                    action.target,
                    {
                        "type": "ClampNumeric",
                        "chunk_id": target.chunk_id,
                        "target": target.target,
                        "min": action.lo,
                        "max": action.hi,
                        "confidence": float(action.confidence),
                        "rationale": action.rationale,
                    },
                )
            )
        elif isinstance(action, NumericDiversifyActionProposal):
            if not isinstance(target, NumericTarget):
                raise HierarchicalStageValidationError(
                    "DiversifyNumericPrior referenced a non-numeric target.",
                    details={"target": action.target},
                )
            compiled.append(
                (
                    action.confidence,
                    action.target,
                    {
                        "type": "DiversifyNumericPrior",
                        "chunk_id": target.chunk_id,
                        "target": target.target,
                        "min": action.lo,
                        "max": action.hi,
                        "strength": action.strength,
                        "confidence": float(action.confidence),
                        "rationale": action.rationale,
                    },
                )
            )
        elif isinstance(action, BooleanPriorActionProposal):
            if not isinstance(target, BooleanTarget):
                raise HierarchicalStageValidationError(
                    "SetBooleanPrior referenced a non-boolean target.",
                    details={"target": action.target},
                )
            compiled.append(
                (
                    action.confidence,
                    action.target,
                    {
                        "type": "SetBooleanPrior",
                        "chunk_id": target.chunk_id,
                        "target": target.target,
                        "p_true": action.p_true,
                        "strength": action.strength,
                        "confidence": float(action.confidence),
                        "rationale": action.rationale,
                    },
                )
            )
    compiled.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in compiled[:quota]]


def _compile_verdict_to_action(
    *, verdict: str, strength: SemanticStrength | None
) -> tuple[str, SemanticStrength]:
    if strength is None:
        raise HierarchicalStageValidationError(
            "Stage-2 compiler requires model-emitted semantic strength for non-neutral verdicts.",
            details={"verdict": verdict},
        )
    if verdict == "avoid":
        return "AvoidCategorical", strength
    if verdict == "exploit":
        return "PreferCategorical", strength
    if verdict == "explore":
        return "PreferCategorical", strength
    if verdict == "rescue":
        return "PreferCategorical", strength
    raise HierarchicalStageValidationError(
        "Unsupported Stage-2 verdict during compilation.",
        details={"verdict": verdict},
    )


def _algorithm_rationale(assessment: object) -> str:
    rationale = getattr(assessment, "rationale", None)
    if isinstance(rationale, str) and rationale.strip():
        return rationale.strip()
    verdict = getattr(assessment, "verdict", "neutral")
    algorithm_id = getattr(assessment, "algorithm_id", "unknown")
    return f"Stage-2 {verdict} verdict for {algorithm_id}."


def _require_global_algorithm_target(surface: ActionSurfaceIndex) -> CategoricalTarget:
    for target in surface.targets:
        if (
            isinstance(target, CategoricalTarget)
            and target.target == _GLOBAL_ALGORITHM_TARGET
        ):
            return target
    raise HierarchicalStageValidationError(
        "Final action surface is missing __ALGORITHM_GLOBAL__.",
    )


def _resolve_option_label(*, target: CategoricalTarget, option_label: str) -> int:
    normalized = option_label.strip().lower()
    for option in target.option_catalog:
        label = "none" if option.label is None else str(option.label).strip().lower()
        if label == normalized:
            return option.option_idx
    raise HierarchicalStageValidationError(
        "Stage-3 categorical action referenced an unknown option_label.",
        details={"target": target.target, "option_label": option_label},
    )
