"""Deterministic Tier-1 action compilation from resolved analysis claims.

This is the "acting" half of the Tier-1 `backend=llm` flow:
- LLM produces analysis claims (hypotheses).
- Runtime resolves/annotates them deterministically against the active action surface.
- This module compiles a model-facing Tier-1 action-candidate portfolio deterministically.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

_SupportClass = Literal["supported", "contradicted", "inconclusive"]
_Bucket = Literal["exploit", "explore"]
_Strength = Literal["weak", "moderate", "strong"]
_TargetFamily = Literal["algorithm_global", "algorithm_edge"]
_AdviceType = Literal["PreferCategorical", "AvoidCategorical"]


@dataclass(frozen=True, slots=True)
class _ResolvedClaim:
    claim_kind: Literal["categorical"]
    bucket: _Bucket
    target: str
    claim_ref: str
    confidence: float
    rationale: str
    support_class: _SupportClass = "inconclusive"
    positive_hits: int = 0
    negative_hits: int = 0
    strength: _Strength | None = None
    option_idx: int | None = None
    advice_type: _AdviceType | None = None

    @property
    def claim_key(self) -> tuple[str, str, object]:
        return (self.claim_kind, self.target, self.option_idx)


@dataclass(frozen=True, slots=True)
class _SurfaceBudgets:
    max_actions: int


@dataclass(frozen=True, slots=True)
class _TargetSpec:
    label_by_option_idx: dict[int, str | None]
    target_family: _TargetFamily | None


def compile_tier1_action_candidates_from_resolved_claims(
    *,
    run_id: str,
    generation: int,
    surface_payload: Mapping[str, object],
    resolved_exploit_claims: Sequence[Mapping[str, object]],
    resolved_explore_claims: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Compile a Tier-1 action-candidates payload deterministically."""

    _ = run_id, generation

    budgets = _parse_budgets(surface_payload)
    if budgets.max_actions <= 0:
        return {"actions": [], "constraints": [], "notes": None}

    targets_by_handle = _parse_surface_targets(surface_payload)
    claims = _parse_all_resolved_claims(
        resolved_exploit_claims=resolved_exploit_claims,
        resolved_explore_claims=resolved_explore_claims,
    )
    claims = [
        claim
        for claim in claims
        if _claim_is_eligible(claim) and claim.target in targets_by_handle
    ]
    if not claims:
        return {"actions": [], "constraints": [], "notes": None}

    explore_claims = [claim for claim in claims if claim.bucket == "explore"]
    reserve_explore = budgets.max_actions >= 2 and len(explore_claims) > 0

    selected: list[_ResolvedClaim] = []
    used_keys: set[tuple[str, str, object]] = set()
    used_targets: set[str] = set()

    def _select_one(claim: _ResolvedClaim) -> None:
        if claim.claim_key in used_keys:
            return
        selected.append(claim)
        used_keys.add(claim.claim_key)
        used_targets.add(claim.target)

    if reserve_explore:
        _select_one(sorted(explore_claims, key=_claim_sort_key)[0])

    ordered = sorted(claims, key=_claim_sort_key)
    for claim in ordered:
        if len(selected) >= budgets.max_actions:
            break
        if claim.target in used_targets:
            continue
        _select_one(claim)
    for claim in ordered:
        if len(selected) >= budgets.max_actions:
            break
        _select_one(claim)

    actions: list[dict[str, object]] = []
    for claim in selected:
        action = _compile_one_action_candidate(
            claim=claim, targets_by_handle=targets_by_handle
        )
        if action is not None:
            actions.append(action)

    return {"actions": actions, "constraints": [], "notes": None}


def _parse_all_resolved_claims(
    *,
    resolved_exploit_claims: Sequence[Mapping[str, object]],
    resolved_explore_claims: Sequence[Mapping[str, object]],
) -> list[_ResolvedClaim]:
    claims: list[_ResolvedClaim] = []
    claims.extend(
        _parse_resolved_categorical_claims(resolved_exploit_claims, bucket="exploit")
    )
    claims.extend(
        _parse_resolved_categorical_claims(resolved_explore_claims, bucket="explore")
    )
    return claims


def _claim_sort_key(claim: _ResolvedClaim) -> tuple[int, float, str]:
    return (
        _exploit_support_rank(claim),
        -float(claim.confidence),
        claim.target,
    )


def _claim_is_eligible(claim: _ResolvedClaim) -> bool:
    if claim.bucket != "exploit" or claim.claim_kind != "categorical":
        return True
    return claim.support_class != "contradicted"


def _exploit_support_rank(claim: _ResolvedClaim) -> int:
    if claim.bucket != "exploit" or claim.claim_kind != "categorical":
        return 0
    if claim.support_class == "supported":
        return 0
    if claim.support_class == "inconclusive":
        return 1
    return 2


def _parse_budgets(surface_payload: Mapping[str, object]) -> _SurfaceBudgets:
    budgets_value = surface_payload.get("budgets")
    if not isinstance(budgets_value, Mapping):
        return _SurfaceBudgets(max_actions=0)
    max_actions_raw = budgets_value.get("max_actions")
    max_actions = int(max_actions_raw) if isinstance(max_actions_raw, int) else 0
    return _SurfaceBudgets(max_actions=max_actions)


def _parse_surface_targets(
    surface_payload: Mapping[str, object],
) -> dict[str, _TargetSpec]:
    targets_value = surface_payload.get("targets")
    if not isinstance(targets_value, Sequence):
        return {}

    targets_by_handle: dict[str, _TargetSpec] = {}
    for item in targets_value:
        if not isinstance(item, Mapping):
            continue
        target = item.get("target")
        kind = item.get("kind")
        if not isinstance(target, str) or kind != "categorical":
            continue
        label_by_idx: dict[int, str | None] = {}
        catalog_value = item.get("option_catalog")
        if isinstance(catalog_value, Sequence):
            for entry in catalog_value:
                if not isinstance(entry, Mapping):
                    continue
                idx_raw = entry.get("option_idx")
                label_raw = entry.get("label")
                if isinstance(idx_raw, int):
                    label_by_idx[int(idx_raw)] = (
                        label_raw if isinstance(label_raw, str) else None
                    )
        family_raw = item.get("target_family")
        family = (
            family_raw
            if family_raw in {"algorithm_global", "algorithm_edge"}
            else None
        )
        targets_by_handle[target] = _TargetSpec(
            label_by_option_idx=label_by_idx,
            target_family=family,
        )
        if target == "__ALGORITHM_GLOBAL__" and family == "algorithm_global":
            for option_idx, label in label_by_idx.items():
                if isinstance(label, str) and label:
                    targets_by_handle.setdefault(
                        label,
                        _TargetSpec(
                            label_by_option_idx={int(option_idx): label},
                            target_family="algorithm_global",
                        ),
                    )
    return targets_by_handle


def _parse_resolved_categorical_claims(
    claims: Sequence[Mapping[str, object]], *, bucket: _Bucket
) -> list[_ResolvedClaim]:
    out: list[_ResolvedClaim] = []
    for claim in claims:
        target = claim.get("target")
        option_idx = claim.get("option_idx")
        advice_value = claim.get("advice")
        claim_ref = claim.get("claim_ref")
        support_class = claim.get("support_class")
        strength = claim.get("strength")
        confidence_raw = claim.get("confidence")
        rationale_raw = claim.get("rationale")
        positive_hits_raw = claim.get("positive_hits")
        negative_hits_raw = claim.get("negative_hits")
        if (
            not isinstance(target, str)
            or not isinstance(option_idx, int)
            or not isinstance(claim_ref, str)
            or support_class not in {"supported", "contradicted", "inconclusive"}
            or strength not in {"weak", "moderate", "strong"}
        ):
            continue
        advice_type = _parse_claim_advice_type(advice_value)
        if advice_type is None:
            continue
        confidence = (
            float(confidence_raw) if isinstance(confidence_raw, (int, float)) else 0.5
        )
        rationale = (
            rationale_raw.strip()
            if isinstance(rationale_raw, str) and rationale_raw.strip()
            else ""
        )
        out.append(
            _ResolvedClaim(
                claim_kind="categorical",
                bucket=bucket,
                target=target,
                option_idx=int(option_idx),
                advice_type=advice_type,
                strength=strength,
                claim_ref=claim_ref,
                support_class=support_class,
                confidence=confidence,
                rationale=rationale,
                positive_hits=(
                    int(positive_hits_raw) if isinstance(positive_hits_raw, int) else 0
                ),
                negative_hits=(
                    int(negative_hits_raw) if isinstance(negative_hits_raw, int) else 0
                ),
            )
        )
    return out


def _parse_claim_advice_type(advice_value: object) -> _AdviceType | None:
    if not isinstance(advice_value, Mapping):
        return None
    advice_type = advice_value.get("type")
    if advice_type == "PreferCategorical":
        return "PreferCategorical"
    if advice_type == "AvoidCategorical":
        return "AvoidCategorical"
    return None


def _compile_one_action_candidate(
    *,
    claim: _ResolvedClaim,
    targets_by_handle: Mapping[str, _TargetSpec],
) -> dict[str, object] | None:
    spec = targets_by_handle.get(claim.target)
    if spec is None:
        return None
    if claim.option_idx is None or claim.advice_type is None:
        return None
    option_label: str | None
    if spec.target_family == "algorithm_global":
        option_label = None
    else:
        option_label = spec.label_by_option_idx.get(claim.option_idx)
        if not isinstance(option_label, str) or not option_label:
            return None
    return {
        "type": claim.advice_type,
        "target": claim.target,
        "option_label": option_label,
        "strength": claim.strength,
        "confidence": _clamp(float(claim.confidence), 0.0, 1.0),
        "rationale": (
            f"{claim.rationale} "
            f"[{claim.bucket} {claim.claim_ref}: {claim.support_class}, "
            f"+{claim.positive_hits}/-{claim.negative_hits}]"
        ),
        "source_claim_ref": claim.claim_ref,
    }


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value
