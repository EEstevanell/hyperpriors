"""Tests for the deterministic rules backend proposer."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    ActionTarget,
    BooleanBounds,
    BooleanTarget,
    CategoricalBounds,
    CategoricalTarget,
    ChunkSpec,
    NumericBounds,
    NumericTarget,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    load_action_envelope_payload,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.rules import (
    ALGORITHM_GLOBAL_TARGET,
    RulesProposalError,
    RulesProposer,
    RulesTableError,
    boolean_prior_for_strength,
    load_rules_table_from_path,
    odds_matched_strength,
    parse_rules_table_payload,
)

_CHUNK = "tier1.global"

# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------

_GLOBAL_LABELS = (
    "HashingVectorizer",
    "OrdinalEncoder",
    "DictionaryLearning",
    "VarianceThreshold",
    "NMF",
    "CountVectorizer",
    "LogisticRegression",
    "TfidfVectorizer",
    "LinearSVC",
    "RandomForestClassifier",
    "SGDClassifier",
    "ExtraComponentA",
    "ExtraComponentB",
)


def _global_target(
    labels: tuple[str, ...] = _GLOBAL_LABELS,
) -> CategoricalTarget:
    return CategoricalTarget(
        chunk_id=_CHUNK,
        target=ALGORITHM_GLOBAL_TARGET,
        target_family="algorithm_global",
        kind="categorical",
        n_options=len(labels),
        option_catalog=tuple(
            OptionCatalogEntry(option_idx=idx, label=label)
            for idx, label in enumerate(labels)
        ),
        ordering=TargetOrdering(catalog_ordering="fixed", notes="test"),
        bounds=CategoricalBounds(),
    )


def _categorical(target: str, labels: tuple[str, ...]) -> CategoricalTarget:
    return CategoricalTarget(
        chunk_id=_CHUNK,
        target=target,
        target_family="parameter",
        kind="categorical",
        n_options=len(labels),
        option_catalog=tuple(
            OptionCatalogEntry(option_idx=idx, label=label)
            for idx, label in enumerate(labels)
        ),
        ordering=TargetOrdering(catalog_ordering="fixed", notes="test"),
        bounds=CategoricalBounds(),
    )


def _boolean(target: str) -> BooleanTarget:
    return BooleanTarget(
        chunk_id=_CHUNK,
        target=target,
        kind="boolean",
        bounds=BooleanBounds(p_true_min=0.0, p_true_max=1.0),
    )


def _numeric(target: str, low: float, high: float) -> NumericTarget:
    return NumericTarget(
        chunk_id=_CHUNK,
        target=target,
        kind="numeric",
        bounds=NumericBounds(
            mean_min=low,
            mean_max=high,
            dev_min=0.0,
            dev_max=high - low,
            clamp_min=low,
            clamp_max=high,
        ),
    )


def _surface(
    *extra: ActionTarget,
    max_actions: int = 48,
    include_global: bool = True,
) -> ActionSurfaceIndex:
    targets: tuple[ActionTarget, ...] = (
        _categorical("LogisticRegression_penalty", ("l1", "l2", "none")),
        _categorical(
            "SGDClassifier_learning_rate",
            ("constant", "optimal", "invscaling", "adaptive"),
        ),
        _boolean("CountVectorizer_lowercase"),
        _boolean("LinearSVC_dual"),
        _numeric("AdaBoostClassifier_learning_rate", 0.1, 10.0),
    )
    if include_global:
        targets = (_global_target(),) + targets
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-rules-backend",
        generation=1,
        created_at_utc="2026-07-27T00:00:00Z",
        strategy="single_chunk",
        chunks=(
            ChunkSpec(
                chunk_id=_CHUNK,
                label="Global",
                token_budget_hint=64,
                complexity_weight=1.0,
            ),
        ),
        targets=targets + tuple(extra),
        budgets=ActionSurfaceBudgets(
            max_actions=max_actions,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


_EVAL_COUNTER = 0


def _evidence(
    *,
    components: list[str],
    success: bool,
    generation: int = 0,
    message: str | None = "component exploded",
    trace: dict[str, str | int | float | bool] | None = None,
    evaluation_id: str | None = None,
) -> PipelineEvidence:
    global _EVAL_COUNTER
    _EVAL_COUNTER += 1
    return PipelineEvidence(
        run_id="run-rules-backend",
        evaluation_id=evaluation_id or f"eval-{_EVAL_COUNTER:04d}",
        generation=generation,
        pipeline_repr="test-pipeline",
        pipeline_json={
            "algorithms": [
                {"module": "test", "name": name, "params": {}} for name in components
            ]
        },
        pipeline_hash="hash",
        source="model",
        sampler_trace=trace or {},
        status="SUCCESS" if success else "ERROR",
        fitness=(0.5,) if success else None,
        error_message=None if success else message,
    )


def _failures(
    components: list[str], count: int, **kwargs: object
) -> list[PipelineEvidence]:
    return [
        _evidence(components=components, success=False, **kwargs)  # type: ignore[arg-type]
        for _ in range(count)
    ]


def _successes(
    components: list[str], count: int, **kwargs: object
) -> list[PipelineEvidence]:
    return [
        _evidence(components=components, success=True, **kwargs)  # type: ignore[arg-type]
        for _ in range(count)
    ]


def _table_payload(
    entries: list[tuple[str, int, int]],
) -> dict[str, object]:
    return {
        "schema_version": "hyperpriors.rules_static_components.v1",
        "corpus_fingerprint": "f" * 64,
        "included_run_ids": ["run-a", "run-b"],
        "included_run_count": 2,
        "included_evaluation_count": 100,
        "selection": {
            "suite_names": [
                "ag-news",
                "imdb",
                "liar",
                "olid",
                "sst2",
                "trec-6",
                "twenty-newsgroups",
            ],
            "approach": "no-hyperpriors",
            "completed_runs_only": True,
            "failure_definition": "status != SUCCESS",
            "component_counting": "once_per_evaluation",
            "minimum_failures": 5,
            "top_n": 5,
            "rate_formula": "f/(f+s)",
            "strength_rule": "odds_matched.v1",
        },
        "entries": [
            {
                "component": component,
                "failure_count": f,
                "success_count": s,
                "failure_rate": f / (f + s),
                "strength": odds_matched_strength(f, s),
            }
            for component, f, s in entries
        ],
    }


_DEFAULT_TABLE_ENTRIES: list[tuple[str, int, int]] = [
    ("HashingVectorizer", 12, 0),  # strong, rate 1.0
    ("OrdinalEncoder", 12, 1),  # strong, rate 12/13
    ("DictionaryLearning", 6, 1),  # strong, rate 6/7
    ("VarianceThreshold", 5, 1),  # moderate, rate 5/6
    ("NMF", 5, 2),  # weak, rate 5/7
]


def _table(entries: list[tuple[str, int, int]] | None = None):
    return parse_rules_table_payload(
        _table_payload(entries or _DEFAULT_TABLE_ENTRIES), source="test"
    )


def _propose(
    proposer: RulesProposer,
    evidence: list[PipelineEvidence],
    *,
    surface: ActionSurfaceIndex | None = None,
    generation: int = 1,
):
    return proposer.propose(
        surface_index=surface or _surface(),
        evidence=evidence,
        run_id="run-rules-backend",
        generation=generation,
    )


def _actions(result) -> list[dict[str, object]]:
    return list(result.envelope_payload["actions"])


def _avoided_labels(
    result, surface: ActionSurfaceIndex | None = None
) -> dict[str, str]:
    surface = surface or _surface()
    catalog = {
        entry.option_idx: entry.label
        for target in surface.targets
        if isinstance(target, CategoricalTarget)
        and target.target == ALGORITHM_GLOBAL_TARGET
        for entry in target.option_catalog
    }
    out: dict[str, str] = {}
    for action in _actions(result):
        if (
            action["type"] == "AvoidCategorical"
            and action["target"] == ALGORITHM_GLOBAL_TARGET
        ):
            label = catalog[int(action["option_idx"])]  # type: ignore[arg-type]
            assert label is not None
            out[label] = str(action["strength"])
    return out


# ---------------------------------------------------------------------------
# Odds-matched strength rule boundaries.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("f", "s", "expected"),
    [
        (1, 0, "strong"),  # s == 0 grants strong
        (100, 0, "strong"),
        (6, 1, "strong"),  # f == 6s boundary
        (5, 1, "moderate"),  # f == 6s - 1
        (12, 2, "strong"),
        (11, 2, "moderate"),
        (3, 1, "moderate"),  # f == 3s boundary
        (2, 1, "weak"),  # f == 3s - 1
        (6, 2, "moderate"),
        (5, 2, "weak"),
        (0, 5, "weak"),
        (10, 90, "weak"),
    ],
)
def test_odds_matched_strength_boundaries(f: int, s: int, expected: str) -> None:
    assert odds_matched_strength(f, s) == expected


def test_odds_matched_strength_rejects_negative_counts() -> None:
    with pytest.raises(RulesTableError):
        odds_matched_strength(-1, 0)
    with pytest.raises(RulesTableError):
        odds_matched_strength(0, -1)


@pytest.mark.parametrize(
    ("strength", "toward_true", "expected"),
    [
        ("weak", True, 1.5 / 2.5),
        ("moderate", True, 0.75),
        ("strong", True, 6.0 / 7.0),
        ("weak", False, 1.0 - 1.5 / 2.5),
        ("moderate", False, 0.25),
        ("strong", False, 1.0 - 6.0 / 7.0),
    ],
)
def test_boolean_prior_for_strength(
    strength: str, toward_true: bool, expected: float
) -> None:
    assert boolean_prior_for_strength(
        strength, toward_true=toward_true  # type: ignore[arg-type]
    ) == pytest.approx(expected)
    value = boolean_prior_for_strength(
        strength, toward_true=toward_true  # type: ignore[arg-type]
    )
    assert 0.0 < value < 1.0


# ---------------------------------------------------------------------------
# Static layer (L1).
# ---------------------------------------------------------------------------


def test_static_empty_evidence_generation_zero() -> None:
    proposer = RulesProposer(static_table=_table())
    result = _propose(proposer, [], generation=0)
    labels = _avoided_labels(result)
    assert labels == {
        "HashingVectorizer": "strong",
        "OrdinalEncoder": "strong",
        "DictionaryLearning": "strong",
        "VarianceThreshold": "moderate",
        "NMF": "weak",
    }
    assert len(_actions(result)) == 5
    # Envelope validates against the production tier1 loader.
    envelope = load_action_envelope_payload(result.envelope_payload)
    assert len(envelope.actions) == 5
    assert not envelope.constraints


_FROZEN_TABLE_ASSET = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "experiments"
    / "assets"
    / "negative_guidance"
    / "rules_static_components.json"
)
_FROZEN_TABLE_SHA256 = (
    "cb78b9a4d38aed7cb4d4da58557639198334c538830eddd89cdb2735d078ec3a"
)


def test_frozen_table_asset_static_tiers() -> None:
    """The experiment-supplied table asset loads and yields the frozen tiers."""

    digest = hashlib.sha256(_FROZEN_TABLE_ASSET.read_bytes()).hexdigest()
    assert digest == _FROZEN_TABLE_SHA256
    table = load_rules_table_from_path(_FROZEN_TABLE_ASSET)
    proposer = RulesProposer(static_table=table)
    result = _propose(proposer, [], generation=0)
    labels = _avoided_labels(result)
    assert labels == {
        "HashingVectorizer": "strong",
        "OrdinalEncoder": "strong",
        "DictionaryLearning": "strong",
        "VarianceThreshold": "moderate",
        "NMF": "moderate",
    }


def test_rules_online_empty_evidence_no_actions() -> None:
    proposer = RulesProposer(static_table=None)
    result = _propose(proposer, [], generation=0)
    assert _actions(result) == []
    envelope = load_action_envelope_payload(result.envelope_payload)
    assert not envelope.actions


def test_static_present_every_generation() -> None:
    proposer = RulesProposer(static_table=_table())
    first = _propose(proposer, [], generation=0)
    later = _propose(proposer, [], generation=7)
    assert [(a["target"], a["option_idx"], a["strength"]) for a in _actions(first)] == [
        (a["target"], a["option_idx"], a["strength"]) for a in _actions(later)
    ]


def test_static_rationales_are_deterministic() -> None:
    proposer = RulesProposer(static_table=_table())
    result = _propose(proposer, [], generation=0)
    rationales = [a["rationale"] for a in _actions(result)]
    assert rationales[0] == "rules static component HashingVectorizer"
    assert all(str(r).startswith("rules static component ") for r in rationales)


def test_missing_global_target_raises_for_static_arm() -> None:
    proposer = RulesProposer(static_table=_table())
    with pytest.raises(RulesProposalError, match="ALGORITHM_GLOBAL"):
        _propose(proposer, [], surface=_surface(include_global=False))


def test_static_component_absent_from_surface_is_skipped_and_audited() -> None:
    # The backend is dataset-agnostic: a table component that does not exist
    # in the current run's search space produces no action and a typed audit
    # record, never an error and never an assumed presence.
    entries = [
        ("NotInCatalog", 12, 0),
        ("OrdinalEncoder", 12, 1),
        ("DictionaryLearning", 6, 1),
        ("VarianceThreshold", 5, 1),
        ("NMF", 5, 2),
    ]
    proposer = RulesProposer(static_table=_table(entries))
    result = _propose(proposer, [], generation=0)
    labels = _avoided_labels(result)
    assert "NotInCatalog" not in json.dumps(result.envelope_payload)
    assert labels == {
        "OrdinalEncoder": "strong",
        "DictionaryLearning": "strong",
        "VarianceThreshold": "moderate",
        "NMF": "weak",
    }
    skips = result.summary_payload["audits"]["static_component_skips"]
    assert skips == [
        {"component": "NotInCatalog", "reason": "component_not_in_catalog"}
    ]
    # The skipped entry still appears in the selection record for provenance.
    selection = result.summary_payload["static_selection"]
    assert [s["component"] for s in selection][0] == "NotInCatalog"
    assert len(selection) == 5
    # Reconciliation: only four static candidates entered composition.
    assert result.summary_payload["candidates"]["static"] == 4


def test_suite_names_validation_is_structural_only() -> None:
    # Any strictly-sorted unique list of non-empty strings is provenance,
    # not policy: the backend is dataset-agnostic.
    payload = _table_payload(_DEFAULT_TABLE_ENTRIES)
    selection = payload["selection"]
    assert isinstance(selection, dict)
    selection["suite_names"] = ["dataset-a", "dataset-b"]
    table = parse_rules_table_payload(payload, source="test")
    assert table.selection.suite_names == ("dataset-a", "dataset-b")

    for bad in ([], ["dup", "dup"], ["z", "a"], ["ok", ""], ["b", "a", "c"]):
        payload = _table_payload(_DEFAULT_TABLE_ENTRIES)
        selection = payload["selection"]
        assert isinstance(selection, dict)
        selection["suite_names"] = bad
        with pytest.raises(RulesTableError, match="suite_names"):
            parse_rules_table_payload(payload, source="test")


def test_constructor_rejects_wrong_entry_count() -> None:
    table = _table()
    truncated = dataclasses.replace(table, entries=table.entries[:4])
    with pytest.raises(RulesProposalError, match="exactly"):
        RulesProposer(static_table=truncated)


def test_malformed_table_payloads_rejected() -> None:
    payload = _table_payload(_DEFAULT_TABLE_ENTRIES)
    entries = payload["entries"]
    assert isinstance(entries, list)
    entries[0]["strength"] = "weak"  # type: ignore[index]
    with pytest.raises(RulesTableError, match="odds-matched"):
        parse_rules_table_payload(payload, source="test")

    duplicate = _table_payload(
        [
            ("HashingVectorizer", 12, 0),
            ("HashingVectorizer", 12, 1),
            ("DictionaryLearning", 6, 1),
            ("VarianceThreshold", 5, 1),
            ("NMF", 5, 2),
        ]
    )
    with pytest.raises(RulesTableError, match="unique"):
        parse_rules_table_payload(duplicate, source="test")


# ---------------------------------------------------------------------------
# Online component layer (L2).
# ---------------------------------------------------------------------------


def test_online_component_requires_two_failures() -> None:
    proposer = RulesProposer(static_table=None)
    result = _propose(proposer, _failures(["CountVectorizer"], 1))
    assert _avoided_labels(result) == {}

    result = _propose(proposer, _failures(["CountVectorizer"], 2))
    assert _avoided_labels(result) == {"CountVectorizer": "strong"}


def test_online_component_success_denominators() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = _failures(["CountVectorizer"], 2) + _successes(["CountVectorizer"], 2)
    result = _propose(proposer, evidence)
    # f=2, s=2 -> rate 0.5, odds 1.0 -> weak.
    assert _avoided_labels(result) == {"CountVectorizer": "weak"}
    selection = result.summary_payload["online_component_selection"]
    assert selection == [
        {
            "component": "CountVectorizer",
            "failure_count": 2,
            "success_count": 2,
            "failure_rate": 0.5,
            "rank": 1,
            "strength": "weak",
            "option_idx": 5,
            "provenance": "online_evidence",
        }
    ]


def test_online_component_counts_once_per_evaluation() -> None:
    proposer = RulesProposer(static_table=None)
    # Duplicate top-level entries in one pipeline still count once.
    evidence = _failures(["CountVectorizer", "CountVectorizer"], 2)
    result = _propose(proposer, evidence)
    selection = result.summary_payload["online_component_selection"]
    assert selection[0]["failure_count"] == 2


def test_online_component_cumulative_counts_across_generations() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = (
        _failures(["CountVectorizer"], 1, generation=0)
        + _failures(["CountVectorizer"], 1, generation=1)
        + _successes(["CountVectorizer"], 1, generation=2)
    )
    result = _propose(proposer, evidence, generation=3)
    selection = result.summary_payload["online_component_selection"]
    assert selection[0]["failure_count"] == 2
    assert selection[0]["success_count"] == 1
    assert result.summary_payload["evidence"]["generations"] == [0, 1, 2]


def test_online_component_top_five_and_deterministic_ties() -> None:
    proposer = RulesProposer(static_table=None)
    evidence: list[PipelineEvidence] = []
    # Six components with all-failure records; ties broken by name.
    for name in (
        "CountVectorizer",
        "LogisticRegression",
        "TfidfVectorizer",
        "LinearSVC",
        "RandomForestClassifier",
        "SGDClassifier",
    ):
        evidence.extend(_failures([name], 2))
    result = _propose(proposer, evidence)
    labels = _avoided_labels(result)
    assert len(labels) == 5
    # All have rate 1.0 and f=2; ascending-name tie-break drops the largest.
    assert "TfidfVectorizer" not in labels
    assert set(labels.values()) == {"strong"}


def test_online_component_raw_count_protection() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = (
        _failures(["CountVectorizer"], 10)
        + _successes(["CountVectorizer"], 90)
        + _failures(["LinearSVC"], 2)
    )
    result = _propose(proposer, evidence)
    selection = result.summary_payload["online_component_selection"]
    assert [s["component"] for s in selection] == [
        "LinearSVC",
        "CountVectorizer",
    ]
    by_name = {s["component"]: s for s in selection}
    assert by_name["CountVectorizer"]["strength"] == "weak"
    assert by_name["LinearSVC"]["strength"] == "strong"


def test_online_component_label_missing_from_catalog_is_audited() -> None:
    proposer = RulesProposer(static_table=None)
    result = _propose(proposer, _failures(["GhostComponent"], 3))
    assert _avoided_labels(result) == {}
    skips = result.summary_payload["audits"]["online_component_skips"]
    assert skips == [
        {"component": "GhostComponent", "reason": "component_not_in_catalog"}
    ]


def test_static_online_overlap_collapses_to_strongest() -> None:
    # VarianceThreshold is moderate in the table; online evidence with s=0
    # grants strong, so the merged action must be strong with one identity.
    proposer = RulesProposer(static_table=_table())
    evidence = _failures(["VarianceThreshold"], 3)
    result = _propose(proposer, evidence)
    labels = _avoided_labels(result)
    assert labels["VarianceThreshold"] == "strong"
    actions = _actions(result)
    variance_actions = [
        a
        for a in actions
        if a["type"] == "AvoidCategorical"
        and a["target"] == ALGORITHM_GLOBAL_TARGET
        and a["option_idx"] == 3
    ]
    assert len(variance_actions) == 1
    duplicates = result.summary_payload["composition"]["duplicates_collapsed"]
    assert any("VarianceThreshold" in json.dumps(record) for record in duplicates)


# ---------------------------------------------------------------------------
# Online parameter-option layer (L3).
# ---------------------------------------------------------------------------


def _cat_trace(handle: str, option_idx: int) -> dict[str, str | int | float | bool]:
    return {
        "0000.method": "categorical",
        "0000.handle": handle,
        "0000.value": option_idx,
    }


def _bool_trace(handle: str, value: bool) -> dict[str, str | int | float | bool]:
    return {
        "0000.method": "boolean",
        "0000.handle": handle,
        "0000.value": value,
    }


def test_l3_requires_two_failures() -> None:
    proposer = RulesProposer(static_table=None)
    trace = _cat_trace("LogisticRegression_penalty", 0)
    result = _propose(proposer, _failures(["LogisticRegression"], 1, trace=trace))
    assert _actions(result) == []

    result = _propose(proposer, _failures(["LogisticRegression"], 2, trace=trace))
    option_actions = [
        a for a in _actions(result) if a["target"] == "LogisticRegression_penalty"
    ]
    assert len(option_actions) == 1
    assert option_actions[0]["type"] == "AvoidCategorical"
    assert option_actions[0]["option_idx"] == 0
    assert option_actions[0]["strength"] == "strong"
    assert (
        option_actions[0]["rationale"]
        == "rules online option LogisticRegression_penalty[0]"
    )


def test_l3_exposure_counting_and_ties() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = (
        _failures(
            ["LogisticRegression"],
            2,
            trace=_cat_trace("LogisticRegression_penalty", 0),
        )
        + _successes(
            ["LogisticRegression"],
            2,
            trace=_cat_trace("LogisticRegression_penalty", 0),
        )
        + _failures(
            ["SGDClassifier"],
            2,
            trace=_cat_trace("SGDClassifier_learning_rate", 1),
        )
    )
    result = _propose(proposer, evidence)
    selection = result.summary_payload["online_option_selection"]
    # Equal f, but penalty option has successes: lower rate ranks second.
    assert [(s["handle"], s["option_key"], s["rank"]) for s in selection] == [
        ("SGDClassifier_learning_rate", 1, 1),
        ("LogisticRegression_penalty", 0, 2),
    ]
    by_handle = {s["handle"]: s for s in selection}
    assert by_handle["LogisticRegression_penalty"]["failure_rate"] == 0.5
    assert by_handle["LogisticRegression_penalty"]["strength"] == "weak"
    assert by_handle["SGDClassifier_learning_rate"]["strength"] == "strong"


def test_l3_counts_option_once_per_evaluation() -> None:
    proposer = RulesProposer(static_table=None)
    trace = {
        "0000.method": "categorical",
        "0000.handle": "LogisticRegression_penalty",
        "0000.value": 0,
        "0001.method": "categorical",
        "0001.handle": "LogisticRegression_penalty",
        "0001.value": 0,
    }
    result = _propose(proposer, _failures(["LogisticRegression"], 2, trace=trace))
    selection = result.summary_payload["online_option_selection"]
    assert selection[0]["failure_count"] == 2


def test_l3_trace_structure_entries_excluded() -> None:
    proposer = RulesProposer(static_table=None)
    trace: dict[str, str | int | float | bool] = {
        "0000.method": "weighted_choice",
        "0000.handle": "STRUCT.NEXT|__START__",
        "0000.value": 3,
        "0001.method": "categorical",
        "0001.handle": "STRUCT.NEXT|CountVectorizer",
        "0001.value": 1,
        "0002.method": "continuous",
        "0002.handle": "LogisticRegression_C",
        "0002.value": 0.5,
    }
    result = _propose(proposer, _failures(["CountVectorizer"], 3, trace=trace))
    assert result.summary_payload["online_option_selection"] == []


def test_l3_boolean_emits_opposite_prior() -> None:
    proposer = RulesProposer(static_table=None)
    trace = _bool_trace("CountVectorizer_lowercase", True)
    result = _propose(proposer, _failures(["CountVectorizer"], 2, trace=trace))
    bool_actions = [
        a for a in _actions(result) if a["target"] == "CountVectorizer_lowercase"
    ]
    assert len(bool_actions) == 1
    action = bool_actions[0]
    assert action["type"] == "SetBooleanPrior"
    # Observed True fails with s=0 -> strong avoid of True: p_true = 1/7.
    assert action["strength"] == "strong"
    assert action["p_true"] == pytest.approx(1.0 - 6.0 / 7.0)


def test_l3_surface_absent_handle_skipped_and_audited() -> None:
    proposer = RulesProposer(static_table=None)
    trace = _cat_trace("GhostAlgorithm_param", 0)
    result = _propose(proposer, _failures(["GhostComponent"], 2, trace=trace))
    assert _actions(result) == []
    skips = result.summary_payload["audits"]["online_option_skips"]
    assert skips == [
        {
            "handle": "GhostAlgorithm_param",
            "option_key": 0,
            "reason": "handle_not_on_surface",
        }
    ]


def test_l3_option_out_of_range_skipped_and_audited() -> None:
    proposer = RulesProposer(static_table=None)
    trace = _cat_trace("LogisticRegression_penalty", 9)
    result = _propose(proposer, _failures(["GhostComponent"], 2, trace=trace))
    assert _actions(result) == []
    skips = result.summary_payload["audits"]["online_option_skips"]
    assert skips == [
        {
            "handle": "LogisticRegression_penalty",
            "option_key": 9,
            "reason": "option_out_of_range",
        }
    ]


def test_l3_kind_mismatch_skipped_and_audited() -> None:
    proposer = RulesProposer(static_table=None)
    # Boolean trace decision recorded for a categorical surface target.
    trace = _bool_trace("LogisticRegression_penalty", True)
    result = _propose(proposer, _failures(["GhostComponent"], 2, trace=trace))
    assert _actions(result) == []
    skips = result.summary_payload["audits"]["online_option_skips"]
    assert skips == [
        {
            "handle": "LogisticRegression_penalty",
            "option_key": 1,
            "reason": "target_kind_mismatch",
        }
    ]


def test_l3_top_ten_cap() -> None:
    proposer = RulesProposer(static_table=None)
    evidence: list[PipelineEvidence] = []
    surface_extras: list[ActionTarget] = []
    for idx in range(12):
        handle = f"Comp{idx:02d}_param"
        surface_extras.append(_categorical(handle, ("a", "b")))
        evidence.extend(_failures(["CountVectorizer"], 2, trace=_cat_trace(handle, 0)))
    surface = _surface(*surface_extras)
    result = _propose(proposer, evidence, surface=surface)
    selection = result.summary_payload["online_option_selection"]
    assert len(selection) == 10
    # Ties broken by handle name: Comp10, Comp11 dropped.
    handles = {s["handle"] for s in selection}
    assert "Comp10_param" not in handles and "Comp11_param" not in handles


def test_l3_opposing_boolean_selections_conflict() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = _failures(
        ["CountVectorizer"], 2, trace=_bool_trace("CountVectorizer_lowercase", True)
    ) + _failures(
        ["CountVectorizer"],
        2,
        trace=_bool_trace("CountVectorizer_lowercase", False),
    )
    result = _propose(proposer, evidence)
    bool_actions = [
        a for a in _actions(result) if a["target"] == "CountVectorizer_lowercase"
    ]
    assert bool_actions == []
    conflicts = result.summary_payload["composition"]["conflicts"]
    assert len(conflicts) == 1
    assert conflicts[0]["reason"] == "conflicting_constraints"


# ---------------------------------------------------------------------------
# Parser layer (L4) integration and cross-layer composition.
# ---------------------------------------------------------------------------


def test_parser_action_from_failure_message() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = [
        _evidence(
            components=["LogisticRegression"],
            success=False,
            message="penalty='l1' is invalid",
        )
    ]
    evidence[0].pipeline_json["algorithms"][0]["params"] = {"penalty": "l1"}  # type: ignore[index]
    result = _propose(proposer, evidence)
    actions = _actions(result)
    assert len(actions) == 1
    assert actions[0]["type"] == "AvoidCategorical"
    assert actions[0]["target"] == "LogisticRegression_penalty"
    assert actions[0]["option_idx"] == 0
    assert actions[0]["strength"] == "moderate"


def test_parser_decisions_counted_without_actions() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = _failures(["CountVectorizer"], 1, message="something inscrutable")
    result = _propose(proposer, evidence)
    assert _actions(result) == []
    parser = result.summary_payload["parser"]
    assert parser["messages_parsed"] == 1
    assert parser["reconciliation"]["abstentions_by_reason"] == {
        "no_supported_pattern": 1
    }


def test_missing_error_message_recorded() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = [_evidence(components=["CountVectorizer"], success=False, message=None)]
    result = _propose(proposer, evidence)
    parser = result.summary_payload["parser"]
    assert parser["reconciliation"]["abstentions_by_reason"] == {
        "missing_error_message": 1
    }


def _penalty_failure(evaluation_id: str) -> PipelineEvidence:
    ev = _evidence(
        components=["LogisticRegression"],
        success=False,
        message="penalty='l1' is invalid",
        evaluation_id=evaluation_id,
    )
    ev.pipeline_json["algorithms"][0]["params"] = {"penalty": "l1"}  # type: ignore[index]
    return ev


def test_identical_parser_actions_collapse_with_support() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = [_penalty_failure("eval-a"), _penalty_failure("eval-b")]
    result = _propose(proposer, evidence)
    penalty_actions = [
        a for a in _actions(result) if a["target"] == "LogisticRegression_penalty"
    ]
    assert len(penalty_actions) == 1
    parser_actions = result.summary_payload["actions_by_layer"]["parser"]
    assert parser_actions[0]["support"] == 2


def test_l3_versus_parser_identity_collision_merges() -> None:
    proposer = RulesProposer(static_table=None)
    trace = _cat_trace("LogisticRegression_penalty", 0)
    evidence = [
        _penalty_failure("eval-a"),
    ] + _failures(["LogisticRegression"], 2, trace=trace)
    result = _propose(proposer, evidence)
    penalty_actions = [
        a for a in _actions(result) if a["target"] == "LogisticRegression_penalty"
    ]
    assert len(penalty_actions) == 1
    # L3 grants strong (f=2, s=0); parser is moderate; strongest wins.
    assert penalty_actions[0]["strength"] == "strong"
    duplicates = result.summary_payload["composition"]["duplicates_collapsed"]
    assert any(
        record["identity"].startswith("categorical|")
        and "LogisticRegression_penalty" in record["identity"]
        for record in duplicates
    )
    # The merged action reserves an online-option slot, not a parser slot.
    layer_actions = result.summary_payload["actions_by_layer"]
    assert len(layer_actions["online_options"]) == 1
    assert layer_actions["parser"] == []


def test_boolean_cross_layer_conflict_abstains() -> None:
    proposer = RulesProposer(static_table=None)
    # L3: observed True fails -> avoid True (p toward False).
    l3_evidence = _failures(
        ["CountVectorizer"], 2, trace=_bool_trace("CountVectorizer_lowercase", True)
    )
    # Parser: message requires lowercase to be True (p toward True).
    parser_ev = _evidence(
        components=["CountVectorizer"],
        success=False,
        message="lowercase must be True",
    )
    parser_ev.pipeline_json["algorithms"][0]["params"] = {"lowercase": False}  # type: ignore[index]
    result = _propose(proposer, l3_evidence + [parser_ev])
    bool_actions = [
        a for a in _actions(result) if a["target"] == "CountVectorizer_lowercase"
    ]
    assert bool_actions == []
    conflicts = result.summary_payload["composition"]["conflicts"]
    assert len(conflicts) == 1


def _clamp_failure(message: str, evaluation_id: str) -> PipelineEvidence:
    ev = _evidence(
        components=["AdaBoostClassifier"],
        success=False,
        message=message,
        evaluation_id=evaluation_id,
    )
    ev.pipeline_json["algorithms"][0]["params"] = {"learning_rate": 0.05}  # type: ignore[index]
    return ev


def test_compatible_clamps_merge() -> None:
    proposer = RulesProposer(static_table=None)
    evidence = [
        _clamp_failure("learning_rate must be at least 0.5", "eval-a"),
        _clamp_failure("learning_rate must be at least 0.7", "eval-b"),
    ]
    result = _propose(proposer, evidence)
    clamp_actions = [
        a for a in _actions(result) if a["target"] == "AdaBoostClassifier_learning_rate"
    ]
    assert len(clamp_actions) == 1
    assert clamp_actions[0]["min"] == pytest.approx(0.7)
    assert clamp_actions[0]["max"] == pytest.approx(10.0)
    merges = result.summary_payload["composition"]["merged"]
    assert len(merges) == 1


def test_conflicting_clamps_abstain() -> None:
    proposer = RulesProposer(static_table=None)
    lower = _clamp_failure("learning_rate must be at least 5.0", "eval-a")
    upper = _evidence(
        components=["AdaBoostClassifier"],
        success=False,
        message="learning_rate must be at most 1.0",
        evaluation_id="eval-b",
    )
    upper.pipeline_json["algorithms"][0]["params"] = {"learning_rate": 8.0}  # type: ignore[index]
    result = _propose(proposer, [lower, upper])
    clamp_actions = [
        a for a in _actions(result) if a["target"] == "AdaBoostClassifier_learning_rate"
    ]
    assert clamp_actions == []
    conflicts = result.summary_payload["composition"]["conflicts"]
    assert len(conflicts) == 1


# ---------------------------------------------------------------------------
# Budgeting.
# ---------------------------------------------------------------------------


def test_budget_reservation_prefers_defining_layers() -> None:
    proposer = RulesProposer(static_table=_table())
    # Reserved: five static avoids plus one online-component avoid
    # (LogisticRegression fails twice). Budget 7 leaves one parser slot for
    # two parser candidates -> the better-supported one survives.
    evidence = [
        _penalty_failure("eval-a"),
        _penalty_failure("eval-b"),
        _clamp_failure("learning_rate must be at least 0.5", "eval-c"),
    ]
    surface = _surface(max_actions=7)
    result = _propose(proposer, evidence, surface=surface)
    actions = _actions(result)
    assert len(actions) == 7
    global_avoids = [a for a in actions if a["target"] == ALGORITHM_GLOBAL_TARGET]
    assert len(global_avoids) == 6
    parser_survivors = [a for a in actions if a["target"] != ALGORITHM_GLOBAL_TARGET]
    assert len(parser_survivors) == 1
    assert parser_survivors[0]["target"] == "LogisticRegression_penalty"
    drops = result.summary_payload["budget"]["parser_dropped"]
    assert len(drops) == 1
    assert drops[0]["target"] == "AdaBoostClassifier_learning_rate"


def test_budget_smaller_than_reserved_layers_raises() -> None:
    proposer = RulesProposer(static_table=_table())
    surface = _surface(max_actions=4)
    with pytest.raises(RulesProposalError, match="budget"):
        _propose(proposer, [], surface=surface)


def test_default_budget_leaves_at_least_28_parser_slots() -> None:
    proposer = RulesProposer(static_table=_table())
    evidence: list[PipelineEvidence] = []
    for name in ("CountVectorizer", "LogisticRegression", "TfidfVectorizer"):
        evidence.extend(_failures([name], 2))
    result = _propose(proposer, evidence)
    budget = result.summary_payload["budget"]
    assert budget["max_actions"] == 48
    assert budget["reserved"] <= 20
    assert budget["parser_slots"] >= 28


# ---------------------------------------------------------------------------
# Envelope, determinism, and reconciliation.
# ---------------------------------------------------------------------------


def _rich_scenario() -> tuple[RulesProposer, list[PipelineEvidence]]:
    proposer = RulesProposer(static_table=_table())
    evidence = (
        _failures(
            ["VarianceThreshold"],
            3,
            trace=_cat_trace("LogisticRegression_penalty", 0),
        )
        + _successes(["CountVectorizer"], 2)
        + _failures(
            ["CountVectorizer"],
            2,
            trace=_bool_trace("CountVectorizer_lowercase", True),
        )
        + [_penalty_failure("eval-parser-a"), _penalty_failure("eval-parser-b")]
        + [
            _clamp_failure("learning_rate must be at least 0.5", "eval-clamp-a"),
        ]
    )
    return proposer, evidence


def test_no_forbidden_action_types_emitted() -> None:
    proposer, evidence = _rich_scenario()
    result = _propose(proposer, evidence)
    types = {a["type"] for a in _actions(result)}
    assert types <= {"AvoidCategorical", "SetBooleanPrior", "ClampNumeric"}
    assert "PreferCategorical" not in json.dumps(result.envelope_payload)


def test_byte_identical_envelopes_and_summaries() -> None:
    proposer, evidence = _rich_scenario()
    first = _propose(proposer, evidence)
    second = _propose(proposer, evidence)
    assert json.dumps(first.envelope_payload, sort_keys=True) == json.dumps(
        second.envelope_payload, sort_keys=True
    )
    assert json.dumps(first.summary_payload, sort_keys=True) == json.dumps(
        second.summary_payload, sort_keys=True
    )
    # Shuffled evidence order produces the same envelope.
    third = _propose(proposer, list(reversed(evidence)))
    assert json.dumps(first.envelope_payload, sort_keys=True) == json.dumps(
        third.envelope_payload, sort_keys=True
    )


def test_envelope_validates_and_hash_recorded() -> None:
    proposer, evidence = _rich_scenario()
    result = _propose(proposer, evidence)
    envelope = load_action_envelope_payload(result.envelope_payload)
    assert envelope.run_id == "run-rules-backend"
    assert result.summary_payload["envelope_sha256"]
    assert len(str(result.summary_payload["envelope_sha256"])) == 64


def test_summary_reconciliation_equations() -> None:
    proposer, evidence = _rich_scenario()
    result = _propose(proposer, evidence)
    summary = result.summary_payload
    candidates = summary["candidates"]
    composition = summary["composition"]
    budget = summary["budget"]
    candidates_total = sum(candidates.values())
    duplicates = sum(
        len(record["dropped"]) for record in composition["duplicates_collapsed"]
    )
    merged = sum(len(record["merged_away"]) for record in composition["merged"])
    conflict_dropped = sum(
        len(record["contributors"]) for record in composition["conflicts"]
    )
    composed_total = summary["composed_action_count"]
    assert candidates_total == (composed_total + duplicates + merged + conflict_dropped)
    submitted = summary["submitted_action_count"]
    assert composed_total == submitted + len(budget["parser_dropped"])
    assert submitted == len(_actions(result))


def test_no_internal_generation_filtering() -> None:
    # The generator owns the prior-generations contract; the proposer must
    # consume exactly what it is given, including current-generation rows.
    proposer = RulesProposer(static_table=None)
    evidence = _failures(["CountVectorizer"], 2, generation=5)
    result = _propose(proposer, evidence, generation=5)
    assert _avoided_labels(result) == {"CountVectorizer": "strong"}


def test_backend_name_recorded() -> None:
    with_table = RulesProposer(static_table=_table())
    without_table = RulesProposer(static_table=None)
    assert _propose(with_table, [], generation=0).summary_payload["backend"] == "rules"
    assert (
        _propose(without_table, [], generation=0).summary_payload["backend"]
        == "rules_online"
    )
    assert _propose(with_table, [], generation=0).summary_payload["static_table"] == {
        "present": True,
        "corpus_fingerprint": "f" * 64,
    }
    assert _propose(without_table, [], generation=0).summary_payload[
        "static_table"
    ] == {"present": False, "corpus_fingerprint": None}
