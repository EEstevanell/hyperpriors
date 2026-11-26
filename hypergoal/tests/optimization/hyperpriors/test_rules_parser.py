"""Tests for the generic rules constraint parser."""

from __future__ import annotations

import hashlib
import json

import pytest

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    ActionTarget,
    AvoidCategorical,
    BooleanBounds,
    BooleanTarget,
    CategoricalBounds,
    CategoricalTarget,
    ChunkSpec,
    ClampNumeric,
    NumericBounds,
    NumericTarget,
    OptionCatalogEntry,
    PreferCategorical,
    SetBooleanPrior,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.rules import (
    parser as rp,
)

_CHUNK = "tier1.global"


def _categorical(target: str, labels: tuple[str | None, ...]) -> CategoricalTarget:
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


def _surface(*extra: ActionTarget) -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-rules-parser",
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
        targets=(
            _boolean("RandomForestClassifier_bootstrap"),
            _boolean("LinearSVC_dual"),
            _boolean("Lasso_positive"),
            _boolean("SVC_break_ties"),
            _categorical("SVC_decision_function_shape", ("ovo", "ovr")),
            _categorical(
                "SGDClassifier_learning_rate",
                ("constant", "optimal", "invscaling", "adaptive"),
            ),
            _categorical("LogisticRegression_penalty", ("l1", "l2", "none")),
            _numeric("AdaBoostClassifier_learning_rate", 0.1, 10.0),
        )
        + tuple(extra),
        budgets=ActionSurfaceBudgets(
            max_actions=48,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def _evidence(
    algorithms: list[tuple[str, dict[str, object]]],
    message: str | None,
    trace: dict[str, str | int | float | bool] | None = None,
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-rules-parser",
        evaluation_id="eval-1",
        generation=1,
        pipeline_repr="test-pipeline",
        pipeline_json={
            "algorithms": [
                {"module": "test", "name": name, "params": params}
                for name, params in algorithms
            ]
        },
        pipeline_hash="hash",
        source="model",
        sampler_trace=trace or {},
        status="ERROR",
        fitness=None,
        error_message=message,
    )


def _run(
    message: str | None,
    algorithms: list[tuple[str, dict[str, object]]],
    trace: dict[str, str | int | float | bool] | None = None,
    *extra_targets: ActionTarget,
) -> rp.MessageGuidanceResult:
    return rp.parse_and_compile_message(
        evidence=_evidence(algorithms, message, trace),
        surface_index=_surface(*extra_targets),
    )


def _actions(result: rp.MessageGuidanceResult) -> list[object]:
    return [d.action for d in result.decisions if d.action is not None]


def _abstention_reasons(result: rp.MessageGuidanceResult) -> set[str]:
    reasons = {a.reason_code for a in result.parse_result.abstentions}
    reasons.update(d.reason_code for d in result.decisions if d.outcome == "abstain")
    return reasons


# ---------------------------------------------------------------------------
# Parse-stage family matrix.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "pattern_id", "polarity", "relation", "param", "values"),
    [
        (
            "penalty must be 'l2'",
            "required_eq.must_be",
            "legal",
            "eq",
            "penalty",
            ("l2",),
        ),
        (
            "penalty is required to be equal to 'l2'",
            "required_eq.must_be",
            "legal",
            "eq",
            "penalty",
            ("l2",),
        ),
        (
            "penalty must not be 'l1'",
            "forbidden_eq.must_not",
            "illegal",
            "eq",
            "penalty",
            ("l1",),
        ),
        (
            "penalty='l1' is invalid",
            "forbidden_eq.assignment_invalid",
            "illegal",
            "eq",
            "penalty",
            ("l1",),
        ),
        (
            "'l1' is not supported for penalty",
            "forbidden_eq.value_for",
            "illegal",
            "eq",
            "penalty",
            ("l1",),
        ),
        (
            "Valid values for penalty are ['l1', 'l2']",
            "allowed_set.values_for",
            "legal",
            "in",
            "penalty",
            ("l1", "l2"),
        ),
        (
            "penalty must be one of ['l1', 'l2']",
            "allowed_set.one_of",
            "legal",
            "in",
            "penalty",
            ("l1", "l2"),
        ),
        (
            "Invalid values for penalty are ['l1']",
            "forbidden_set.values_for",
            "illegal",
            "in",
            "penalty",
            ("l1",),
        ),
        (
            "penalty cannot be one of ['l1', 'l2']",
            "forbidden_set.not_one_of",
            "illegal",
            "in",
            "penalty",
            ("l1", "l2"),
        ),
        (
            "learning_rate must be at least 0.5",
            "numeric_bound.at_least",
            "legal",
            "ge",
            "learning_rate",
            (0.5,),
        ),
        (
            "learning_rate <= 2",
            "numeric_bound.le",
            "legal",
            "le",
            "learning_rate",
            (2,),
        ),
        (
            "learning_rate > 0.5",
            "numeric_bound.gt",
            "legal",
            "gt",
            "learning_rate",
            (0.5,),
        ),
        (
            "supports only dual=False",
            "required_tail.supports_only",
            "legal",
            "eq",
            "dual",
            (False,),
        ),
        (
            "only available if bootstrap=True",
            "required_tail.only_available",
            "legal",
            "eq",
            "bootstrap",
            (True,),
        ),
        (
            "can be used only when positive=True",
            "required_tail.used_only_when",
            "legal",
            "eq",
            "positive",
            (True,),
        ),
    ],
)
def test_parse_family_matrix(
    message: str,
    pattern_id: str,
    polarity: str,
    relation: str,
    param: str,
    values: tuple[object, ...],
) -> None:
    result = rp.parse_constraints(message)
    assert len(result.constraints) == 1, result
    constraint = result.constraints[0]
    assert constraint.pattern_id == pattern_id
    assert constraint.polarity == polarity
    assert constraint.relation == relation
    assert constraint.parameter_name == param
    assert constraint.values == values


def test_parse_conditional_forward_and_reverse() -> None:
    forward = rp.parse_constraints(
        "break_ties must be False when decision_function_shape is 'ovo'"
    )
    assert len(forward.constraints) == 1
    constraint = forward.constraints[0]
    assert constraint.pattern_id == "conditional_required.forward"
    assert constraint.parameter_name == "break_ties"
    assert constraint.values == (False,)
    assert len(constraint.conditions) == 1
    condition = constraint.conditions[0]
    assert condition.parameter_name == "decision_function_shape"
    assert condition.relation == "eq"
    assert condition.value == "ovo"

    reverse = rp.parse_constraints(
        "decision_function_shape='ovo' only if break_ties=False"
    )
    assert len(reverse.constraints) == 1
    constraint = reverse.constraints[0]
    assert constraint.pattern_id == "conditional_required.reverse"
    assert constraint.parameter_name == "break_ties"
    assert constraint.values == (False,)
    assert constraint.conditions[0].parameter_name == "decision_function_shape"


def test_parse_conditional_inequality_condition() -> None:
    result = rp.parse_constraints("shrinking must be True when kernel is not 'linear'")
    assert len(result.constraints) == 1
    assert result.constraints[0].conditions[0].relation == "ne"


def test_parse_observed_then_domain() -> None:
    result = rp.parse_constraints(
        "You provided learning_rate=constant. "
        "Possible values are ['optimal', 'invscaling']"
    )
    assert len(result.constraints) == 1
    constraint = result.constraints[0]
    assert constraint.pattern_id == "observed_then_domain.provided"
    assert constraint.polarity == "legal"
    assert constraint.relation == "in"
    assert constraint.values == ("optimal", "invscaling")
    assert constraint.conditions[0].parameter_name == "learning_rate"
    assert isinstance(constraint.conditions[0].value, rp.BareLabel)


def test_parse_syntax_case_and_whitespace_insensitive() -> None:
    result = rp.parse_constraints("penalty   MUST   BE 'l2'")
    assert len(result.constraints) == 1
    assert result.constraints[0].parameter_name == "penalty"
    assert result.constraints[0].values == ("l2",)


def test_parse_signed_and_exponent_numbers() -> None:
    r1 = rp.parse_constraints("learning_rate must be at least 1e-3")
    assert r1.constraints[0].values == (0.001,)
    r2 = rp.parse_constraints("learning_rate must be at least +2.5")
    assert r2.constraints[0].values == (2.5,)


def test_parse_nonfinite_number_is_rejected() -> None:
    result = rp.parse_constraints("learning_rate must be at least 1e999")
    assert result.constraints == ()
    assert any(
        a.reason_code == rp.REASON_UNSUPPORTED_VALUE_TYPE for a in result.abstentions
    )


def test_collection_normalization_order_and_dedupe() -> None:
    ordered = rp.parse_constraints("penalty must be one of ('l2', 'l1', 'l1')")
    assert ordered.constraints[0].values == ("l2", "l1")
    unordered = rp.parse_constraints("penalty must be one of {'l2', 'l1'}")
    assert unordered.constraints[0].values == ("l1", "l2")


def test_owner_forms_parse() -> None:
    dotted = rp.parse_constraints(
        "AdaBoostClassifier.learning_rate must be at least 0.5"
    )
    assert dotted.constraints[0].owner_algorithm == "AdaBoostClassifier"
    phrase = rp.parse_constraints(
        "the 'learning_rate' parameter of AdaBoostClassifier must be at least 0.5"
    )
    assert phrase.constraints[0].owner_algorithm == "AdaBoostClassifier"
    assert phrase.constraints[0].parameter_name == "learning_rate"


def test_decision_id_matches_documented_formula() -> None:
    message = "penalty must be 'l2'"
    result = rp.parse_constraints(message)
    constraint = result.constraints[0]
    span = constraint.source_spans[0]
    payload = json.dumps(
        [rp.normalize_message(message), constraint.pattern_id, span[0], span[1]],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert constraint.decision_id == expected
    again = rp.parse_constraints(message)
    assert again.constraints[0].decision_id == expected


# ---------------------------------------------------------------------------
# Abstention families.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (
            "penalty must not be 'l1' unless dual=False",
            rp.REASON_AMBIGUOUS_NEGATION,
        ),
        (
            "Solver only works if the input matrix is dense",
            rp.REASON_CONDITION_NOT_RESOLVABLE,
        ),
        (
            "n_neighbors must be greater than n_components * 2",
            rp.REASON_DATA_DEPENDENT_CONSTRAINT,
        ),
        (
            "penalty must be one of [l1, l2",
            rp.REASON_UNSUPPORTED_VALUE_TYPE,
        ),
        (
            "Supported values are ['a', 'b']",
            rp.REASON_MISSING_PARAMETER,
        ),
        ("got dual=True", rp.REASON_AMBIGUOUS_POLARITY),
        ("['a', 'b']", rp.REASON_AMBIGUOUS_POLARITY),
    ],
)
def test_abstention_families(message: str, reason: str) -> None:
    result = rp.parse_constraints(message)
    assert result.constraints == ()
    assert any(a.reason_code == reason for a in result.abstentions), result


def test_no_supported_pattern_covers_whole_message() -> None:
    message = "Process terminated unexpectedly"
    result = rp.parse_constraints(message)
    assert result.constraints == ()
    assert len(result.abstentions) == 1
    abstention = result.abstentions[0]
    assert abstention.reason_code == rp.REASON_NO_SUPPORTED_PATTERN
    assert abstention.matched_pattern_ids == ()
    assert abstention.source_spans == (((0, len(message))),)


def test_abstention_decision_id_is_deterministic() -> None:
    message = "got dual=True"
    first = rp.parse_constraints(message)
    second = rp.parse_constraints(message)
    assert [a.decision_id for a in first.abstentions] == [
        a.decision_id for a in second.abstentions
    ]
    abstention = first.abstentions[0]
    span = abstention.source_spans[0]
    tag = (
        "abstain:"
        + abstention.reason_code
        + ":"
        + "|".join(sorted(abstention.matched_pattern_ids))
    )
    payload = json.dumps(
        [rp.normalize_message(message), tag, span[0], span[1]],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    assert abstention.decision_id == hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_conjunction_guard_yields_multiple_valid_repairs() -> None:
    result = rp.parse_constraints("penalty='l1' and loss='hinge' is not supported.")
    assert result.constraints == ()
    assert any(
        a.reason_code == rp.REASON_MULTIPLE_VALID_REPAIRS for a in result.abstentions
    )


def test_missing_error_message_via_entry_point() -> None:
    for message in (None, "", "   "):
        result = _run(message, [("LinearSVC", {"dual": True})])
        assert result.decisions == ()
        assert len(result.parse_result.abstentions) == 1
        abstention = result.parse_result.abstentions[0]
        assert abstention.reason_code == rp.REASON_MISSING_ERROR_MESSAGE
        assert abstention.source_spans == ((0, 0),)


# ---------------------------------------------------------------------------
# The four reference fixtures.
# ---------------------------------------------------------------------------


def test_fixture_only_available_if_bootstrap_true() -> None:
    result = _run(
        "Out of bag estimation only available if bootstrap=True",
        [("RandomForestClassifier", {"bootstrap": False})],
    )
    assert len(result.parse_result.constraints) == 1
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, SetBooleanPrior)
    assert action.target == "RandomForestClassifier_bootstrap"
    assert action.p_true == 0.75
    assert action.strength == "moderate"
    assert action.confidence == 1.0
    assert rp.REASON_CONFLICTING_CONSTRAINTS not in _abstention_reasons(result)
    suppressed = set(result.parse_result.suppressed_pattern_ids)
    assert "abstain.condition_not_resolvable" in suppressed
    assert "abstain.bare_assignment" in suppressed


def test_fixture_supports_only_dual_false() -> None:
    result = _run(
        "Solver lbfgs supports only dual=False, got dual=True",
        [("LinearSVC", {"dual": True})],
    )
    assert len(result.parse_result.constraints) == 1
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, SetBooleanPrior)
    assert action.target == "LinearSVC_dual"
    assert action.p_true == 0.25
    assert rp.REASON_CONFLICTING_CONSTRAINTS not in _abstention_reasons(result)


def test_fixture_used_only_when_positive_true() -> None:
    result = _run(
        "'lbfgs' solver can be used only when positive=True.",
        [("Lasso", {"positive": False})],
    )
    assert len(result.parse_result.constraints) == 1
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, SetBooleanPrior)
    assert action.target == "Lasso_positive"
    assert action.p_true == 0.75


def test_fixture_break_ties_conditional() -> None:
    result = _run(
        "break_ties must be False when decision_function_shape is 'ovo'",
        [("SVC", {"break_ties": True, "decision_function_shape": "ovo"})],
    )
    assert len(result.parse_result.constraints) == 1
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, SetBooleanPrior)
    assert action.target == "SVC_break_ties"
    assert action.p_true == 0.25
    grounding = result.grounding_decisions[0]
    assert isinstance(grounding, rp.GroundingSuccess)
    assert grounding.grounded.condition_values == (("decision_function_shape", "ovo"),)


def test_fixture_break_ties_condition_not_established() -> None:
    result = _run(
        "break_ties must be False when decision_function_shape is 'ovo'",
        [("SVC", {"break_ties": True, "decision_function_shape": "ovr"})],
    )
    assert _actions(result) == []
    assert rp.REASON_CONSTRAINT_NOT_VIOLATED in _abstention_reasons(result)


# ---------------------------------------------------------------------------
# Grounding and compile behavior.
# ---------------------------------------------------------------------------


def test_categorical_avoids_only_observed_option() -> None:
    result = _run(
        "penalty must be 'l1'",
        [("LogisticRegression", {"penalty": "l2"})],
    )
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, AvoidCategorical)
    assert action.target == "LogisticRegression_penalty"
    assert action.option_idx == 1  # observed 'l2'
    assert action.strength == "moderate"


def test_required_eq_not_violated_abstains() -> None:
    result = _run(
        "penalty must be 'l2'",
        [("LogisticRegression", {"penalty": "l2"})],
    )
    assert _actions(result) == []
    assert rp.REASON_CONSTRAINT_NOT_VIOLATED in _abstention_reasons(result)


def test_forbidden_eq_polarity_minimal_pair() -> None:
    legal = _run("penalty must be 'l1'", [("LogisticRegression", {"penalty": "l1"})])
    assert _actions(legal) == []
    illegal = _run(
        "penalty must not be 'l1'",
        [("LogisticRegression", {"penalty": "l1"})],
    )
    actions = _actions(illegal)
    assert len(actions) == 1
    assert isinstance(actions[0], AvoidCategorical)
    assert actions[0].option_idx == 0  # observed 'l1'


def test_allowed_and_forbidden_set_pair() -> None:
    allowed = _run(
        "Valid values for penalty are ['l1', 'l2']",
        [("LogisticRegression", {"penalty": "none"})],
    )
    actions = _actions(allowed)
    assert len(actions) == 1
    assert isinstance(actions[0], AvoidCategorical)
    assert actions[0].option_idx == 2  # observed 'none'

    forbidden = _run(
        "Invalid values for penalty are ['l2']",
        [("LogisticRegression", {"penalty": "l2"})],
    )
    actions = _actions(forbidden)
    assert len(actions) == 1
    assert actions[0].option_idx == 1

    not_hit = _run(
        "Invalid values for penalty are ['l2']",
        [("LogisticRegression", {"penalty": "l1"})],
    )
    assert _actions(not_hit) == []


def test_observed_then_domain_grounds_and_cross_checks() -> None:
    ok = _run(
        "You provided learning_rate=constant. "
        "Possible values are ['optimal', 'invscaling']",
        [("SGDClassifier", {"learning_rate": "constant"})],
    )
    actions = _actions(ok)
    assert len(actions) == 1
    assert isinstance(actions[0], AvoidCategorical)
    assert actions[0].target == "SGDClassifier_learning_rate"
    assert actions[0].option_idx == 0  # observed 'constant'

    mismatch = _run(
        "You provided learning_rate=constant. "
        "Possible values are ['optimal', 'invscaling']",
        [("SGDClassifier", {"learning_rate": "optimal"})],
    )
    assert _actions(mismatch) == []
    assert rp.REASON_EVIDENCE_MISMATCH in _abstention_reasons(mismatch)


def test_bare_label_relaxation_requires_catalog_membership() -> None:
    admitted = _run(
        "learning_rate must be optimal",
        [("SGDClassifier", {"learning_rate": "constant"})],
    )
    actions = _actions(admitted)
    assert len(actions) == 1
    assert isinstance(actions[0], AvoidCategorical)
    assert actions[0].option_idx == 0

    rejected = _run(
        "penalty must be elasticnet",
        [("LogisticRegression", {"penalty": "l2"})],
    )
    assert _actions(rejected) == []
    assert rp.REASON_UNSUPPORTED_VALUE_TYPE in _abstention_reasons(rejected)


def test_unknown_and_ambiguous_targets() -> None:
    unknown = _run("gamma must be 'scale'", [("LogisticRegression", {"penalty": "l2"})])
    assert rp.REASON_UNKNOWN_TARGET in _abstention_reasons(unknown)

    ambiguous = _run(
        "learning_rate must be at least 0.5",
        [
            ("AdaBoostClassifier", {"learning_rate": 0.2}),
            ("SGDClassifier", {"learning_rate": "constant"}),
        ],
    )
    assert rp.REASON_AMBIGUOUS_TARGET in _abstention_reasons(ambiguous)


def test_owner_disambiguates_duplicate_parameter_names() -> None:
    result = _run(
        "AdaBoostClassifier.learning_rate must be at least 0.5",
        [
            ("AdaBoostClassifier", {"learning_rate": 0.2}),
            ("SGDClassifier", {"learning_rate": "constant"}),
        ],
    )
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, ClampNumeric)
    assert action.target == "AdaBoostClassifier_learning_rate"
    assert action.min == 0.5
    assert action.max == 10.0


def test_repeated_instances_with_different_values_are_ambiguous() -> None:
    result = _run(
        "bootstrap must be True",
        [
            ("RandomForestClassifier", {"bootstrap": False}),
            ("RandomForestClassifier", {"bootstrap": True}),
        ],
    )
    assert rp.REASON_AMBIGUOUS_TARGET in _abstention_reasons(result)


def test_nested_algorithm_parameters_ground() -> None:
    evidence = PipelineEvidence(
        run_id="run",
        evaluation_id="eval-nested",
        generation=1,
        pipeline_repr="nested",
        pipeline_json={
            "algorithms": [
                {
                    "module": "test",
                    "name": "NltkPreprocessedVectorizer",
                    "params": {
                        "inner_vectorizer": {
                            "algorithm": "x._generated.LogisticRegression",
                            "params": {"penalty": "l2"},
                        }
                    },
                }
            ]
        },
        pipeline_hash="hash",
        source="model",
        sampler_trace={},
        status="ERROR",
        fitness=None,
        error_message="penalty must be 'l1'",
    )
    result = rp.parse_and_compile_message(evidence=evidence, surface_index=_surface())
    actions = _actions(result)
    assert len(actions) == 1
    assert isinstance(actions[0], AvoidCategorical)
    assert actions[0].option_idx == 1


# ---------------------------------------------------------------------------
# Numeric compile matrix.
# ---------------------------------------------------------------------------


def test_numeric_ge_clamps_and_intersects() -> None:
    result = _run(
        "learning_rate must be at least 0.5",
        [("AdaBoostClassifier", {"learning_rate": 0.2})],
    )
    actions = _actions(result)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, ClampNumeric)
    assert (action.min, action.max) == (0.5, 10.0)
    assert action.confidence == 1.0


def test_numeric_le_and_point_clamp() -> None:
    le = _run(
        "learning_rate must be at most 1.0",
        [("AdaBoostClassifier", {"learning_rate": 5.0})],
    )
    action = _actions(le)[0]
    assert isinstance(action, ClampNumeric)
    assert (action.min, action.max) == (0.1, 1.0)

    eq = _run(
        "learning_rate must be 2.0",
        [("AdaBoostClassifier", {"learning_rate": 0.2})],
    )
    action = _actions(eq)[0]
    assert isinstance(action, ClampNumeric)
    assert (action.min, action.max) == (2.0, 2.0)


def test_numeric_outside_surface_bounds() -> None:
    result = _run(
        "learning_rate must be at least 50",
        [("AdaBoostClassifier", {"learning_rate": 0.2})],
    )
    assert _actions(result) == []
    assert rp.REASON_OUTSIDE_SURFACE_BOUNDS in _abstention_reasons(result)


def test_numeric_strict_bound_abstains() -> None:
    result = _run(
        "learning_rate > 0.5",
        [("AdaBoostClassifier", {"learning_rate": 0.2})],
    )
    assert _actions(result) == []
    assert rp.REASON_UNREPRESENTABLE_DOMAIN in _abstention_reasons(result)


def test_numeric_not_violated() -> None:
    result = _run(
        "learning_rate must be at least 0.5",
        [("AdaBoostClassifier", {"learning_rate": 2.0})],
    )
    assert _actions(result) == []
    assert rp.REASON_CONSTRAINT_NOT_VIOLATED in _abstention_reasons(result)


def test_conditional_numeric_always_abstains() -> None:
    result = _run(
        "learning_rate must be 0.5 when shuffle=True",
        [("AdaBoostClassifier", {"learning_rate": 0.2, "shuffle": True})],
    )
    assert _actions(result) == []
    assert rp.REASON_UNREPRESENTABLE_DOMAIN in _abstention_reasons(result)


def test_numeric_relation_on_boolean_target_abstains() -> None:
    result = _run(
        "dual must be at least 1",
        [("LinearSVC", {"dual": True})],
    )
    assert _actions(result) == []
    assert rp.REASON_UNREPRESENTABLE_DOMAIN in _abstention_reasons(result)


# ---------------------------------------------------------------------------
# Boolean semantics.
# ---------------------------------------------------------------------------


def test_boolean_priors_are_exact_and_reachable() -> None:
    toward_true = _run(
        "bootstrap must be True",
        [("RandomForestClassifier", {"bootstrap": False})],
    )
    action = _actions(toward_true)[0]
    assert isinstance(action, SetBooleanPrior)
    assert action.p_true == 0.75
    assert 0.0 < action.p_true < 1.0

    toward_false = _run(
        "bootstrap must not be True",
        [("RandomForestClassifier", {"bootstrap": True})],
    )
    action = _actions(toward_false)[0]
    assert isinstance(action, SetBooleanPrior)
    assert action.p_true == 0.25
    assert 0.0 < action.p_true < 1.0


def test_boolean_string_value_is_rejected() -> None:
    result = _run(
        "dual must be 'False'",
        [("LinearSVC", {"dual": True})],
    )
    assert _actions(result) == []
    assert rp.REASON_UNSUPPORTED_VALUE_TYPE in _abstention_reasons(result)


# ---------------------------------------------------------------------------
# Trace consistency.
# ---------------------------------------------------------------------------


def test_trace_agreement_and_mismatch() -> None:
    base_trace: dict[str, str | int | float | bool] = {
        "0000.method": "weighted_choice",
        "0000.handle": "STRUCT.NEXT|__START__",
        "0000.value": 3,
        "0000.label": "SVC",
        "0001.method": "categorical",
        "0001.handle": "SVC_decision_function_shape",
        "0001.value": 0,
        "0001.label": "ovo",
    }
    ok = _run(
        "decision_function_shape must be 'ovr'",
        [("SVC", {"decision_function_shape": "ovo"})],
        base_trace,
    )
    actions = _actions(ok)
    assert len(actions) == 1
    assert isinstance(actions[0], AvoidCategorical)
    assert actions[0].option_idx == 0

    mismatch_trace = dict(base_trace)
    mismatch_trace["0001.value"] = 1  # trace says 'ovr', pipeline says 'ovo'
    mismatch = _run(
        "decision_function_shape must be 'ovr'",
        [("SVC", {"decision_function_shape": "ovo"})],
        mismatch_trace,
    )
    assert _actions(mismatch) == []
    assert rp.REASON_EVIDENCE_MISMATCH in _abstention_reasons(mismatch)


def test_boolean_trace_mismatch() -> None:
    trace: dict[str, str | int | float | bool] = {
        "0000.method": "boolean",
        "0000.handle": "LinearSVC_dual",
        "0000.value": False,
    }
    result = _run(
        "Solver lbfgs supports only dual=False, got dual=True",
        [("LinearSVC", {"dual": True})],
        trace,
    )
    assert _actions(result) == []
    assert rp.REASON_EVIDENCE_MISMATCH in _abstention_reasons(result)


def test_struct_entries_are_exempt_from_cross_check() -> None:
    trace: dict[str, str | int | float | bool] = {
        "0000.method": "weighted_choice",
        "0000.handle": "STRUCT.NEXT|__START__",
        "0000.value": 7,
        "0000.label": "RandomForestClassifier",
    }
    result = _run(
        "Out of bag estimation only available if bootstrap=True",
        [("RandomForestClassifier", {"bootstrap": False})],
        trace,
    )
    assert len(_actions(result)) == 1


# ---------------------------------------------------------------------------
# Catalog degeneracies.
# ---------------------------------------------------------------------------


def test_duplicate_decoded_labels_are_unrepresentable() -> None:
    degenerate = _categorical("Widget_mode", ("'a'", "a"))
    result = _run(
        "mode must be 'a'",
        [("Widget", {"mode": "b"})],
        None,
        degenerate,
    )
    assert _actions(result) == []
    assert rp.REASON_UNREPRESENTABLE_DOMAIN in _abstention_reasons(result)


def test_null_catalog_label_is_unrepresentable() -> None:
    degenerate = _categorical("Widget_mode", ("a", None))
    result = _run(
        "mode must be 'a'",
        [("Widget", {"mode": "b"})],
        None,
        degenerate,
    )
    assert _actions(result) == []
    assert rp.REASON_UNREPRESENTABLE_DOMAIN in _abstention_reasons(result)


def test_nonscalar_observed_value_abstains() -> None:
    result = _run(
        "learning_rate must be at least 0.5",
        [("AdaBoostClassifier", {"learning_rate": [1, 3]})],
    )
    assert _actions(result) == []
    assert rp.REASON_MISSING_OBSERVED_VALUE in _abstention_reasons(result)


# ---------------------------------------------------------------------------
# Within-message conflicts.
# ---------------------------------------------------------------------------


def test_conflicting_clamps_within_message() -> None:
    result = _run(
        "learning_rate must be at least 5. learning_rate must be at most 1.",
        [("AdaBoostClassifier", {"learning_rate": 3.0})],
    )
    assert _actions(result) == []
    conflict_reasons = [
        d.reason_code
        for d in result.decisions
        if d.reason_code == rp.REASON_CONFLICTING_CONSTRAINTS
    ]
    assert len(conflict_reasons) == 2


# ---------------------------------------------------------------------------
# Adversarial mutations: zero wrong-polarity, zero wrong-target actions.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "algorithms"),
    [
        (
            "Out of bag estimation not available if bootstrap=True",
            [("RandomForestClassifier", {"bootstrap": False})],
        ),
        (
            "Solver lbfgs supports only dual=True, got dual=True",
            [("LinearSVC", {"dual": True})],
        ),
        (
            "'lbfgs' solver can be used only when positive=False.",
            [("Lasso", {"positive": False})],
        ),
        (
            "break_ties must be False when decision_function_shape is 'ovr'",
            [("SVC", {"break_ties": True, "decision_function_shape": "ovo"})],
        ),
        (
            "penalty='l2' is supported",
            [("LogisticRegression", {"penalty": "l2"})],
        ),
    ],
)
def test_adversarial_mutations_emit_no_action(
    message: str, algorithms: list[tuple[str, dict[str, object]]]
) -> None:
    result = _run(message, algorithms)
    assert _actions(result) == []


def test_no_prefer_categorical_is_ever_emitted() -> None:
    fixtures: list[tuple[str, list[tuple[str, dict[str, object]]]]] = [
        (
            "Out of bag estimation only available if bootstrap=True",
            [("RandomForestClassifier", {"bootstrap": False})],
        ),
        (
            "Valid values for penalty are ['l1', 'l2']",
            [("LogisticRegression", {"penalty": "none"})],
        ),
        (
            "learning_rate must be at least 0.5",
            [("AdaBoostClassifier", {"learning_rate": 0.2})],
        ),
    ]
    for message, algorithms in fixtures:
        result = _run(message, algorithms)
        for action in _actions(result):
            assert not isinstance(action, PreferCategorical)
            assert isinstance(action, (AvoidCategorical, SetBooleanPrior, ClampNumeric))
