"""Telemetry: the per-generation ``rules_summary.json`` artifact builder.

Reshapes the proposer's audited payloads into the
``hyperpriors.rules_summary.v1`` artifact and enforces the ledger
reconciliation equations at build time — a summary whose counts do not
reconcile raises :class:`RulesSummaryReconciliationError` instead of being
written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

RULES_SUMMARY_ARTIFACT_SCHEMA_VERSION = "hyperpriors.rules_summary.v1"

_ARTIFACT_KIND_BY_TYPE: dict[str, str] = {
    "AvoidCategorical": "categorical",
    "SetBooleanPrior": "boolean",
    "ClampNumeric": "numeric",
}


class RulesSummaryReconciliationError(RuntimeError):
    """Raised when the rules summary artifact fails to reconcile exactly."""


def _identity_str_from_action_payload(payload: Mapping[str, object]) -> str:
    action_type = payload.get("type")
    kind = _ARTIFACT_KIND_BY_TYPE.get(str(action_type))
    if kind is None:
        raise RulesSummaryReconciliationError(
            f"Unknown rules action type {action_type!r} in summary payload."
        )
    parts: list[object] = [kind, payload.get("chunk_id"), payload.get("target")]
    if kind == "categorical":
        parts.append(payload.get("option_idx"))
    return "|".join(str(part) for part in parts)


def _summary_mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise RulesSummaryReconciliationError(
            f"Proposal summary field {field!r} must be an object "
            f"(got {type(value).__name__})."
        )
    return value


def _summary_list(value: object, field: str) -> list[Mapping[str, object]]:
    if not isinstance(value, list) or not all(
        isinstance(item, Mapping) for item in value
    ):
        raise RulesSummaryReconciliationError(
            f"Proposal summary field {field!r} must be a list of objects."
        )
    return list(value)


def _summary_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RulesSummaryReconciliationError(
            f"Proposal summary field {field!r} must be an integer " f"(got {value!r})."
        )
    return value


def build_rules_summary_artifact_payload(
    *,
    proposal_summary: Mapping[str, object],
    accepted_action_payloads: Sequence[Mapping[str, object]],
    rejected_action_payloads: Sequence[Mapping[str, object]],
    effective_effect_count: int,
) -> dict[str, object]:
    """Build the audited ``rules_summary.json`` payload for one generation.

    Reshapes the proposer's reconciled summary into the frozen
    ``hyperpriors.rules_summary.v1`` artifact shape and augments it with the
    validation outcome and the realized effective-effect count. Every count
    equation of the processing ledger is checked; a mismatch raises
    ``RulesSummaryReconciliationError`` rather than writing an inconsistent
    audit record. ``violations_verified`` equals ``grounding_successes`` by
    construction: the parser abstains (with an audited reason) instead of
    emitting an unverified violation, so every grounded decision that
    compiles has passed violation verification.
    """

    backend = proposal_summary.get("backend")
    if backend not in ("rules", "rules_online"):
        raise RulesSummaryReconciliationError(
            f"Unknown backend {backend!r} in proposal summary."
        )

    static_table = _summary_mapping(
        proposal_summary.get("static_table"), "static_table"
    )
    evidence = _summary_mapping(proposal_summary.get("evidence"), "evidence")
    parser = _summary_mapping(proposal_summary.get("parser"), "parser")
    reconciliation = _summary_mapping(
        parser.get("reconciliation"), "parser.reconciliation"
    )
    clause_records = _summary_list(
        parser.get("clause_decisions"), "parser.clause_decisions"
    )
    composition = _summary_mapping(proposal_summary.get("composition"), "composition")
    duplicates = _summary_list(
        composition.get("duplicates_collapsed"), "composition.duplicates_collapsed"
    )
    conflicts = _summary_list(composition.get("conflicts"), "composition.conflicts")
    merges = _summary_list(composition.get("merged"), "composition.merged")
    budget = _summary_mapping(proposal_summary.get("budget"), "budget")
    parser_dropped = _summary_list(
        budget.get("parser_dropped"), "budget.parser_dropped"
    )
    candidates = _summary_mapping(proposal_summary.get("candidates"), "candidates")
    actions_by_layer = _summary_mapping(
        proposal_summary.get("actions_by_layer"), "actions_by_layer"
    )

    raw_candidate_count = sum(
        _summary_int(count, f"candidates[{layer!r}]")
        for layer, count in candidates.items()
    )
    duplicate_dropped_count = sum(
        len(_summary_list(record.get("dropped"), "duplicates.dropped"))
        for record in duplicates
    )
    conflict_dropped_count = sum(
        len(_summary_list(record.get("contributors"), "conflicts.contributors"))
        for record in conflicts
    )
    composition_merged_count = sum(
        len(_summary_list(record.get("merged_away"), "merged.merged_away"))
        for record in merges
    )
    after_deduplication_count = raw_candidate_count - duplicate_dropped_count
    after_conflict_count = after_deduplication_count - conflict_dropped_count
    after_composition_count = after_conflict_count - composition_merged_count
    composed_action_count = _summary_int(
        proposal_summary.get("composed_action_count"), "composed_action_count"
    )
    if after_composition_count != composed_action_count:
        raise RulesSummaryReconciliationError(
            "Composition ledger does not reconcile: "
            f"raw={raw_candidate_count} - duplicates={duplicate_dropped_count} "
            f"- conflicts={conflict_dropped_count} "
            f"- merged={composition_merged_count} = {after_composition_count}, "
            f"but composed_action_count={composed_action_count}."
        )
    budget_dropped_count = len(parser_dropped)
    submitted_count = _summary_int(
        proposal_summary.get("submitted_action_count"), "submitted_action_count"
    )
    if after_composition_count != budget_dropped_count + submitted_count:
        raise RulesSummaryReconciliationError(
            "Budget ledger does not reconcile: "
            f"after_composition={after_composition_count} != "
            f"budget_dropped={budget_dropped_count} + submitted={submitted_count}."
        )
    accepted_count = len(accepted_action_payloads)
    validation_rejected_count = len(rejected_action_payloads)
    if submitted_count != validation_rejected_count + accepted_count:
        raise RulesSummaryReconciliationError(
            "Validation ledger does not reconcile: "
            f"submitted={submitted_count} != "
            f"rejected={validation_rejected_count} + accepted={accepted_count}."
        )

    rejected_identities: dict[str, int] = {}
    for payload in rejected_action_payloads:
        identity = _identity_str_from_action_payload(payload)
        rejected_identities[identity] = rejected_identities.get(identity, 0) + 1

    decision_rows: list[dict[str, object]] = []
    for record in duplicates:
        identity = str(record.get("identity"))
        for dropped in _summary_list(record.get("dropped"), "duplicates.dropped"):
            decision_rows.append(
                {
                    "identity": identity,
                    "layer": dropped.get("layer"),
                    "decision_id": dropped.get("decision_id"),
                    "evidence_ids": (
                        [dropped.get("evaluation_id")]
                        if dropped.get("evaluation_id") is not None
                        else []
                    ),
                    "merged_into_decision_id": None,
                    "disposition": "duplicate",
                }
            )
    for record in conflicts:
        identity = str(record.get("identity"))
        for contributor in _summary_list(
            record.get("contributors"), "conflicts.contributors"
        ):
            decision_rows.append(
                {
                    "identity": identity,
                    "layer": contributor.get("layer"),
                    "decision_id": contributor.get("decision_id"),
                    "evidence_ids": (
                        [contributor.get("evaluation_id")]
                        if contributor.get("evaluation_id") is not None
                        else []
                    ),
                    "merged_into_decision_id": None,
                    "disposition": "conflict",
                }
            )
    for record in merges:
        identity = str(record.get("identity"))
        for merged_away in _summary_list(
            record.get("merged_away"), "merged.merged_away"
        ):
            decision_rows.append(
                {
                    "identity": identity,
                    "layer": merged_away.get("layer"),
                    "decision_id": merged_away.get("decision_id"),
                    "evidence_ids": [],
                    "merged_into_decision_id": record.get("surviving_decision_id"),
                    "disposition": "composition_merged",
                }
            )
    for record in parser_dropped:
        decision_rows.append(
            {
                "identity": record.get("identity"),
                "layer": "parser",
                "decision_id": None,
                "evidence_ids": list(record.get("support_evaluation_ids") or []),
                "merged_into_decision_id": None,
                "disposition": "budget_dropped",
            }
        )

    accepted_row_count = 0
    for layer in (
        "static",
        "online_components",
        "online_options",
        "parser",
    ):
        for payload in _summary_list(
            actions_by_layer.get(layer), f"actions_by_layer[{layer!r}]"
        ):
            identity = _identity_str_from_action_payload(payload)
            if rejected_identities.get(identity, 0) > 0:
                rejected_identities[identity] -= 1
                disposition = "validation_rejected"
            else:
                disposition = "accepted"
                accepted_row_count += 1
            decision_rows.append(
                {
                    "identity": identity,
                    "layer": layer,
                    "decision_id": None,
                    "decision_ids": list(payload.get("decision_ids") or []),
                    "evidence_ids": list(payload.get("support_evaluation_ids") or []),
                    "merged_into_decision_id": None,
                    "disposition": disposition,
                }
            )
    if accepted_row_count != accepted_count:
        raise RulesSummaryReconciliationError(
            "Per-decision dispositions do not reconcile with validation: "
            f"{accepted_row_count} rows marked accepted but validation "
            f"accepted {accepted_count} actions."
        )
    decision_rows.sort(
        key=lambda row: (
            str(row.get("identity")),
            str(row.get("layer")),
            str(row.get("decision_id")),
            str(row.get("disposition")),
        )
    )

    parser_rows: list[dict[str, object]] = []
    messages_matched = 0
    for clause in clause_records:
        matched_ids = list(clause.get("matched_pattern_ids") or [])
        suppressed_ids = list(clause.get("suppressed_pattern_ids") or [])
        if matched_ids:
            messages_matched += 1
        for abstention in _summary_list(
            clause.get("parse_abstentions"), "clause.parse_abstentions"
        ):
            parser_rows.append(
                {
                    "evidence_id": clause.get("evaluation_id"),
                    "decision_id": abstention.get("decision_id"),
                    "stage": "parse",
                    "matched_pattern_ids": list(
                        abstention.get("matched_pattern_ids") or []
                    ),
                    "suppressed_pattern_ids": suppressed_ids,
                    "source_spans": list(abstention.get("source_spans") or []),
                    "target": None,
                    "disposition": abstention.get("reason_code"),
                }
            )
        for decision in _summary_list(clause.get("decisions"), "clause.decisions"):
            outcome = decision.get("outcome")
            parser_rows.append(
                {
                    "evidence_id": clause.get("evaluation_id"),
                    "decision_id": decision.get("decision_id"),
                    "stage": "ground_and_compile",
                    "matched_pattern_ids": matched_ids,
                    "suppressed_pattern_ids": suppressed_ids,
                    "source_spans": list(decision.get("source_spans") or []),
                    "target": decision.get("target"),
                    "disposition": (
                        "emitted"
                        if outcome == "action"
                        else decision.get("reason_code")
                    ),
                }
            )
    parser_rows.sort(
        key=lambda row: (str(row.get("evidence_id")), str(row.get("decision_id")))
    )

    grounding_successes = _summary_int(
        reconciliation.get("grounded_actions"), "reconciliation.grounded_actions"
    )
    abstentions_raw = _summary_mapping(
        reconciliation.get("abstentions_by_reason"),
        "reconciliation.abstentions_by_reason",
    )

    return {
        "schema_version": RULES_SUMMARY_ARTIFACT_SCHEMA_VERSION,
        "run_id": proposal_summary.get("run_id"),
        "generation": proposal_summary.get("generation"),
        "backend": backend,
        "static": {
            "enabled": bool(static_table.get("present")),
            "corpus_fingerprint": static_table.get("corpus_fingerprint"),
            "selected": _summary_list(
                proposal_summary.get("static_selection"), "static_selection"
            ),
        },
        "evidence": {
            "generation_ids": list(evidence.get("generations") or []),
            "total": _summary_int(evidence.get("evaluations"), "evidence.evaluations"),
            "failed": _summary_int(evidence.get("failures"), "evidence.failures"),
            "successful": _summary_int(evidence.get("successes"), "evidence.successes"),
        },
        "parser": {
            "messages_seen": _summary_int(
                parser.get("messages_parsed"), "parser.messages_parsed"
            ),
            "messages_matched": messages_matched,
            "constraints_parsed": _summary_int(
                reconciliation.get("matched_constraints"),
                "reconciliation.matched_constraints",
            ),
            "grounding_successes": grounding_successes,
            "violations_verified": grounding_successes,
            "actionable_decisions": _summary_int(
                reconciliation.get("actions_compiled"),
                "reconciliation.actions_compiled",
            ),
            "abstentions_by_reason": {
                str(reason): _summary_int(count, f"abstentions_by_reason[{reason!r}]")
                for reason, count in sorted(abstentions_raw.items())
            },
            "decisions": parser_rows,
        },
        "online_components": {
            "eligible": _summary_list(
                proposal_summary.get("online_component_eligible"),
                "online_component_eligible",
            ),
            "selected": _summary_list(
                proposal_summary.get("online_component_selection"),
                "online_component_selection",
            ),
        },
        "online_options": {
            "eligible": _summary_list(
                proposal_summary.get("online_option_eligible"),
                "online_option_eligible",
            ),
            "selected": _summary_list(
                proposal_summary.get("online_option_selection"),
                "online_option_selection",
            ),
        },
        "actions": {
            "raw_candidate_count": raw_candidate_count,
            "duplicate_dropped_count": duplicate_dropped_count,
            "after_deduplication_count": after_deduplication_count,
            "conflict_dropped_count": conflict_dropped_count,
            "after_conflict_count": after_conflict_count,
            "composition_merged_count": composition_merged_count,
            "after_composition_count": after_composition_count,
            "budget_dropped_count": budget_dropped_count,
            "submitted_count": submitted_count,
            "validation_rejected_count": validation_rejected_count,
            "accepted_count": accepted_count,
            "effective_effect_count": int(effective_effect_count),
            "decisions": decision_rows,
        },
        "envelope_sha256": proposal_summary.get("envelope_sha256"),
    }
