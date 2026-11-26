"""Generic precision-first constraint parser for the rules Hyperpriors backends.

This module parses failed-evaluation
error messages into flat, unary, message-entailed constraints; grounds them
against the failed pipeline configuration and the active action surface; and
compiles each grounded, violated constraint into exactly one marginal action
(`AvoidCategorical`, `SetBooleanPrior`, or `ClampNumeric`). Anything ambiguous
or unrepresentable becomes an audited abstention with a stable reason code.

Design constraints:

- Relation parser, not a keyword scorer: polarity is owned by governing
  phrases, matched by bounded declarative regexes (``PARSER_RULES``).
- Precision first: abstention is rule-based too (``ABSTENTION_RULES``);
  no estimator-specific cases anywhere.
- Never emits ``PreferCategorical``. Parser actions are always ``moderate``
  with ``confidence=1.0``.
- All spans and decision IDs are measured on the *normalized* message
  (whitespace collapsed via ``" ".join(message.strip().split())``).

Complexity: parsing is ``O(len(message) * |PARSER_RULES|)``; grounding is
linear in the number of algorithm instances in ``pipeline_json`` plus the
number of sampler-trace events.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionSurfaceIndex,
    ActionTarget,
    AvoidCategorical,
    BooleanTarget,
    CategoricalTarget,
    ClampNumeric,
    NumericTarget,
    SetBooleanPrior,
)

ScalarValue: TypeAlias = str | int | float | bool | None

_PARSER_STRENGTH: Literal["moderate"] = "moderate"
_BOOLEAN_TRUE_PRIOR = 0.75
_BOOLEAN_FALSE_PRIOR = 0.25

REASON_EMITTED = "emitted"
REASON_NO_SUPPORTED_PATTERN = "no_supported_pattern"
REASON_AMBIGUOUS_POLARITY = "ambiguous_polarity"
REASON_AMBIGUOUS_NEGATION = "ambiguous_negation"
REASON_MISSING_ERROR_MESSAGE = "missing_error_message"
REASON_MISSING_PARAMETER = "missing_parameter"
REASON_MISSING_OBSERVED_VALUE = "missing_observed_value"
REASON_UNSUPPORTED_VALUE_TYPE = "unsupported_value_type"
REASON_UNKNOWN_TARGET = "unknown_target"
REASON_AMBIGUOUS_TARGET = "ambiguous_target"
REASON_EVIDENCE_MISMATCH = "evidence_mismatch"
REASON_CONDITION_NOT_RESOLVABLE = "condition_not_resolvable"
REASON_MULTIPLE_VALID_REPAIRS = "multiple_valid_repairs"
REASON_DATA_DEPENDENT_CONSTRAINT = "data_dependent_constraint"
REASON_CONSTRAINT_NOT_VIOLATED = "constraint_not_violated"
REASON_UNREPRESENTABLE_DOMAIN = "unrepresentable_domain"
REASON_OUTSIDE_SURFACE_BOUNDS = "outside_surface_bounds"
REASON_CONFLICTING_CONSTRAINTS = "conflicting_constraints"

ABSTENTION_REASON_CODES: frozenset[str] = frozenset(
    {
        REASON_NO_SUPPORTED_PATTERN,
        REASON_AMBIGUOUS_POLARITY,
        REASON_AMBIGUOUS_NEGATION,
        REASON_MISSING_ERROR_MESSAGE,
        REASON_MISSING_PARAMETER,
        REASON_MISSING_OBSERVED_VALUE,
        REASON_UNSUPPORTED_VALUE_TYPE,
        REASON_UNKNOWN_TARGET,
        REASON_AMBIGUOUS_TARGET,
        REASON_EVIDENCE_MISMATCH,
        REASON_CONDITION_NOT_RESOLVABLE,
        REASON_MULTIPLE_VALID_REPAIRS,
        REASON_DATA_DEPENDENT_CONSTRAINT,
        REASON_CONSTRAINT_NOT_VIOLATED,
        REASON_UNREPRESENTABLE_DOMAIN,
        REASON_OUTSIDE_SURFACE_BOUNDS,
        REASON_CONFLICTING_CONSTRAINTS,
    }
)


class BareLabel(str):
    """A string captured from an *unquoted* bare token in a value slot.

    Bare labels are admissible only via the catalog-membership relaxation:
    the constraint must ground to a unique categorical target and the token
    must exactly match one of that target's catalog labels case-sensitively.
    Everywhere else a bare label is rejected as ``unsupported_value_type``.
    """

    __slots__ = ()


# ---------------------------------------------------------------------------
# Parse-stage dataclasses (flat by design; no general constraint AST).
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ParsedCondition:
    owner_algorithm: str | None
    parameter_name: str
    relation: Literal["eq", "ne"]
    value: ScalarValue


@dataclass(frozen=True, slots=True)
class ParsedConstraint:
    decision_id: str
    pattern_id: str
    owner_algorithm: str | None
    parameter_name: str
    polarity: Literal["legal", "illegal"]
    relation: Literal["eq", "lt", "le", "gt", "ge", "in"]
    values: tuple[ScalarValue, ...]
    conditions: tuple[ParsedCondition, ...]
    source_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ParseAbstention:
    decision_id: str
    reason_code: str
    matched_pattern_ids: tuple[str, ...]
    source_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ParseResult:
    matched_pattern_ids: tuple[str, ...]
    suppressed_pattern_ids: tuple[str, ...]
    constraints: tuple[ParsedConstraint, ...]
    abstentions: tuple[ParseAbstention, ...]


@dataclass(frozen=True, slots=True)
class ParseDecision:
    outcome: Literal["action", "abstain"]
    reason_code: str
    matched_pattern_ids: tuple[str, ...]
    target: str | None
    action: Action | None


@dataclass(frozen=True, slots=True)
class GroundedConstraint:
    parsed: ParsedConstraint
    target: ActionTarget
    observed_value: ScalarValue
    condition_values: tuple[tuple[str, ScalarValue], ...]
    violated: bool


@dataclass(frozen=True, slots=True)
class GroundingSuccess:
    grounded: GroundedConstraint


@dataclass(frozen=True, slots=True)
class GroundingAbstention:
    decision_id: str
    reason_code: str


GroundingDecision = GroundingSuccess | GroundingAbstention


@dataclass(frozen=True, slots=True)
class MessageGuidanceResult:
    parse_result: ParseResult
    grounding_decisions: tuple[GroundingDecision, ...]
    decisions: tuple[ParseDecision, ...]


# ---------------------------------------------------------------------------
# Token fragments. Bounded by construction: no permissive `.*` value slots.
# ---------------------------------------------------------------------------

_ID = r"[A-Za-z_][A-Za-z0-9_]*"
_OWNER = rf"{_ID}(?:\.{_ID})*"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_STRING = r"'[^'\n]*'|\"[^\"\n]*\""
_SCALAR = rf"(?:True|False|None|{_NUMBER}|{_STRING})"
_BARE = r"[A-Za-z_](?:[A-Za-z0-9_.\-]*[A-Za-z0-9_])?"
_VALUE = rf"(?:{_SCALAR}|{_BARE})"
_COLLECTION = (
    rf"(?:\[\s*{_SCALAR}(?:\s*,\s*{_SCALAR})*\s*,?\s*\]"
    rf"|\(\s*{_SCALAR}(?:\s*,\s*{_SCALAR})*\s*,?\s*\)"
    rf"|\{{\s*{_SCALAR}(?:\s*,\s*{_SCALAR})*\s*,?\s*\}})"
)
_OBSERVED = rf"(?:{_SCALAR}|{_BARE})"
# A match must end at punctuation, a clause separator, or end of message.
_END = r"(?=\s*(?:[.,;:!?\)\]]|$))"
_EQ_OP = r"(?:==|=|\s+is\s+)"
_NE_OP = r"(?:!=|\s+is\s+not\s+)"


def _quoted(name: str) -> str:
    return rf"(?P<{name}>'{_ID}'|\"{_ID}\"|{_ID})"


def _param_ref(tag: str) -> str:
    """Build a PARAM_REF alternation with tag-suffixed capture groups."""

    return (
        rf"(?:the\s+{_quoted(f'parama{tag}')}\s+parameter\s+of\s+"
        rf"(?P<ownera{tag}>{_OWNER})"
        rf"|(?:(?P<ownerb{tag}>{_OWNER})\.)?{_quoted(f'paramb{tag}')})"
    )


def _strip_quotes(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        return token[1:-1]
    return token


def _extract_ref(match: re.Match[str], tag: str) -> tuple[str, str | None]:
    groups = match.groupdict()
    param = groups.get(f"parama{tag}") or groups.get(f"paramb{tag}")
    owner = groups.get(f"ownera{tag}") or groups.get(f"ownerb{tag}")
    if param is None:  # pragma: no cover - regex guarantees a param capture
        raise ValueError("PARAM_REF match without parameter capture.")
    return _strip_quotes(param), owner


class _ValueRejected(Exception):
    """Raised when a captured value token fails the value grammar."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


def _decode_scalar_token(token: str) -> ScalarValue:
    """Decode one bounded scalar token; bare tokens become :class:`BareLabel`."""

    text = token.strip()
    if re.fullmatch(_STRING, text):
        return str(ast.literal_eval(text))
    if text in {"True", "False", "None"}:
        return ast.literal_eval(text)
    if re.fullmatch(_NUMBER, text):
        decoded = ast.literal_eval(text)
        if isinstance(decoded, float) and not math.isfinite(decoded):
            raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
        if isinstance(decoded, (int, float)):
            return decoded
        raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
    if re.fullmatch(_BARE, text):
        return BareLabel(text)
    raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)


def _typed_key(value: ScalarValue) -> tuple[str, str]:
    """Type-strict comparison key: ``True``, ``1``, and ``"1"`` all differ.

    :class:`BareLabel` deliberately keys as a plain string so a bare token can
    match a catalog label exactly.
    """

    if isinstance(value, BareLabel):
        return ("str", repr(str(value)))
    return (type(value).__name__, repr(value))


def _decode_collection(text: str) -> tuple[ScalarValue, ...]:
    """Decode a non-nested collection literal to a deterministic tuple."""

    try:
        decoded = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError) as exc:
        raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE) from exc
    if isinstance(decoded, dict):
        raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
    if not isinstance(decoded, (list, tuple, set, frozenset)):
        raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
    items: list[ScalarValue] = []
    for item in decoded:
        if isinstance(item, (list, tuple, set, frozenset, dict)):
            raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
        if isinstance(item, float) and not math.isfinite(item):
            raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
        if not isinstance(item, (str, int, float, bool)) and item is not None:
            raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
        items.append(item)
    if not items:
        raise _ValueRejected(REASON_UNSUPPORTED_VALUE_TYPE)
    unordered = isinstance(decoded, (set, frozenset))
    seen: set[tuple[str, str]] = set()
    unique: list[ScalarValue] = []
    for item in sorted(items, key=_typed_key) if unordered else items:
        key = _typed_key(item)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return tuple(unique)


# ---------------------------------------------------------------------------
# Declarative parser rules.
# ---------------------------------------------------------------------------

_FAMILY_OBSERVED_THEN_DOMAIN = "observed_then_domain"
_FAMILY_CONDITIONAL_REQUIRED = "conditional_required"
_FAMILY_REQUIRED_TAIL = "required_tail_assignment"
_FAMILY_FORBIDDEN_SET = "forbidden_set"
_FAMILY_FORBIDDEN_EQ = "forbidden_eq"
_FAMILY_ALLOWED_SET = "allowed_set"
_FAMILY_NUMERIC_BOUND = "numeric_bound"
_FAMILY_REQUIRED_EQ = "required_eq"


@dataclass(frozen=True, slots=True)
class ParserRule:
    """One declarative actionable relation template."""

    pattern_id: str
    family: str
    tier: int
    regex: re.Pattern[str]


def _rule(pattern_id: str, family: str, tier: int, pattern: str) -> ParserRule:
    return ParserRule(
        pattern_id=pattern_id,
        family=family,
        tier=tier,
        regex=re.compile(pattern, re.IGNORECASE),
    )


PARSER_RULES: tuple[ParserRule, ...] = (
    _rule(
        "observed_then_domain.provided",
        _FAMILY_OBSERVED_THEN_DOMAIN,
        60,
        rf"(?:you\s+provided|provided)\s+{_quoted('parama1')}\s*=\s*"
        rf"(?P<observed>{_OBSERVED})[\s.;:,]+"
        rf"(?:possible|valid|supported)\s+values\s+are\s+"
        rf"(?P<coll>{_COLLECTION}){_END}",
    ),
    _rule(
        "conditional_required.forward",
        _FAMILY_CONDITIONAL_REQUIRED,
        50,
        rf"{_param_ref('1')}\s+must\s+be\s+(?P<value>{_VALUE})\s+"
        rf"(?:if|when)\s+{_param_ref('2')}\s*"
        rf"(?:(?P<neop>{_NE_OP})|(?P<eqop>{_EQ_OP}))\s*"
        rf"(?P<cvalue>{_VALUE}){_END}",
    ),
    _rule(
        "conditional_required.reverse",
        _FAMILY_CONDITIONAL_REQUIRED,
        50,
        rf"{_param_ref('2')}\s*(?P<eqop>{_EQ_OP})\s*(?P<cvalue>{_VALUE})\s+"
        rf"only\s+if\s+{_param_ref('1')}\s*{_EQ_OP}\s*"
        rf"(?P<value>{_VALUE}){_END}",
    ),
    _rule(
        "required_tail.supports_only",
        _FAMILY_REQUIRED_TAIL,
        40,
        rf"supports\s+only\s+{_quoted('parama1')}\s*=\s*" rf"(?P<value>{_VALUE}){_END}",
    ),
    _rule(
        "required_tail.only_available",
        _FAMILY_REQUIRED_TAIL,
        40,
        rf"only\s+(?:available|supported|valid|usable)\s+(?:if|when)\s+"
        rf"{_quoted('parama1')}\s*=\s*(?P<value>{_VALUE}){_END}",
    ),
    _rule(
        "required_tail.used_only_when",
        _FAMILY_REQUIRED_TAIL,
        40,
        rf"can\s+be\s+used\s+only\s+when\s+{_quoted('parama1')}\s*=\s*"
        rf"(?P<value>{_VALUE}){_END}",
    ),
    _rule(
        "forbidden_set.values_for",
        _FAMILY_FORBIDDEN_SET,
        30,
        rf"(?:invalid|unsupported)\s+values\s+for\s+{_param_ref('1')}\s+are\s+"
        rf"(?P<coll>{_COLLECTION}){_END}",
    ),
    _rule(
        "forbidden_set.not_one_of",
        _FAMILY_FORBIDDEN_SET,
        30,
        rf"{_param_ref('1')}\s+(?:cannot\s+be|must\s+not\s+be)\s+one\s+of\s+"
        rf"(?P<coll>{_COLLECTION}){_END}",
    ),
    _rule(
        "forbidden_eq.must_not",
        _FAMILY_FORBIDDEN_EQ,
        30,
        rf"{_param_ref('1')}\s+(?:must\s+not\s+be|cannot\s+be)\s+"
        rf"(?:equal\s+to\s+)?(?P<value>{_VALUE}){_END}",
    ),
    _rule(
        "forbidden_eq.assignment_invalid",
        _FAMILY_FORBIDDEN_EQ,
        30,
        rf"{_quoted('parama1')}\s*=\s*(?P<value>{_VALUE})\s+is\s+"
        rf"(?:invalid|not\s+supported){_END}",
    ),
    _rule(
        "forbidden_eq.value_for",
        _FAMILY_FORBIDDEN_EQ,
        30,
        rf"(?P<value>{_SCALAR})\s+is\s+(?:invalid|not\s+supported)\s+for\s+"
        rf"{_param_ref('1')}{_END}",
    ),
    _rule(
        "allowed_set.values_for",
        _FAMILY_ALLOWED_SET,
        20,
        rf"(?:valid|supported|possible)\s+values\s+for\s+{_param_ref('1')}\s+"
        rf"are\s+(?P<coll>{_COLLECTION}){_END}",
    ),
    _rule(
        "allowed_set.one_of",
        _FAMILY_ALLOWED_SET,
        20,
        rf"{_param_ref('1')}\s+(?:must\s+be|is\s+expected\s+to\s+be)\s+"
        rf"one\s+of\s+(?P<coll>{_COLLECTION}){_END}",
    ),
    _rule(
        "numeric_bound.at_least",
        _FAMILY_NUMERIC_BOUND,
        20,
        rf"{_param_ref('1')}\s+must\s+be\s+at\s+least\s+"
        rf"(?P<value>{_NUMBER}){_END}",
    ),
    _rule(
        "numeric_bound.at_most",
        _FAMILY_NUMERIC_BOUND,
        20,
        rf"{_param_ref('1')}\s+must\s+be\s+at\s+most\s+" rf"(?P<value>{_NUMBER}){_END}",
    ),
    _rule(
        "numeric_bound.ge",
        _FAMILY_NUMERIC_BOUND,
        20,
        rf"{_param_ref('1')}\s*>=\s*(?P<value>{_NUMBER}){_END}",
    ),
    _rule(
        "numeric_bound.le",
        _FAMILY_NUMERIC_BOUND,
        20,
        rf"{_param_ref('1')}\s*<=\s*(?P<value>{_NUMBER}){_END}",
    ),
    _rule(
        "numeric_bound.gt",
        _FAMILY_NUMERIC_BOUND,
        20,
        rf"{_param_ref('1')}\s*>\s*(?P<value>{_NUMBER}){_END}",
    ),
    _rule(
        "numeric_bound.lt",
        _FAMILY_NUMERIC_BOUND,
        20,
        rf"{_param_ref('1')}\s*<\s*(?P<value>{_NUMBER}){_END}",
    ),
    _rule(
        "required_eq.must_be",
        _FAMILY_REQUIRED_EQ,
        20,
        rf"{_param_ref('1')}\s+(?:must\s+be|is\s+required\s+to\s+be)\s+"
        rf"(?:equal\s+to\s+)?(?P<value>{_VALUE}){_END}",
    ),
)


_RELATION_BY_RULE: dict[str, tuple[str, str]] = {
    # pattern_id -> (polarity, relation)
    "observed_then_domain.provided": ("legal", "in"),
    "conditional_required.forward": ("legal", "eq"),
    "conditional_required.reverse": ("legal", "eq"),
    "required_tail.supports_only": ("legal", "eq"),
    "required_tail.only_available": ("legal", "eq"),
    "required_tail.used_only_when": ("legal", "eq"),
    "forbidden_set.values_for": ("illegal", "in"),
    "forbidden_set.not_one_of": ("illegal", "in"),
    "forbidden_eq.must_not": ("illegal", "eq"),
    "forbidden_eq.assignment_invalid": ("illegal", "eq"),
    "forbidden_eq.value_for": ("illegal", "eq"),
    "allowed_set.values_for": ("legal", "in"),
    "allowed_set.one_of": ("legal", "in"),
    "numeric_bound.at_least": ("legal", "ge"),
    "numeric_bound.at_most": ("legal", "le"),
    "numeric_bound.ge": ("legal", "ge"),
    "numeric_bound.le": ("legal", "le"),
    "numeric_bound.gt": ("legal", "gt"),
    "numeric_bound.lt": ("legal", "lt"),
    "required_eq.must_be": ("legal", "eq"),
}


# ---------------------------------------------------------------------------
# Declarative abstention rules (generic audit classifiers; never actionable).
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AbstentionRule:
    """One generic rejection envelope. Never constructs a constraint."""

    pattern_id: str
    reason_code: str
    priority: int
    regex: re.Pattern[str]
    validator: Callable[[re.Match[str]], bool] | None = None


def _collection_head_is_valid(match: re.Match[str]) -> bool:
    env = match.group("env")
    return re.match(_COLLECTION, env) is None


ABSTENTION_RULES: tuple[AbstentionRule, ...] = (
    AbstentionRule(
        pattern_id="abstain.ambiguous_negation",
        reason_code=REASON_AMBIGUOUS_NEGATION,
        priority=1,
        regex=re.compile(
            r"(?:cannot\s+not\b"
            r"|\bnot\b[^.;:!?]{0,60}?\bnot\b"
            r"|must\s+not\b[^.;:!?]*\bunless\b)",
            re.IGNORECASE,
        ),
    ),
    AbstentionRule(
        pattern_id="abstain.condition_not_resolvable",
        reason_code=REASON_CONDITION_NOT_RESOLVABLE,
        priority=2,
        regex=re.compile(
            r"\b(?:only\s+if|if|when|unless)\b[^.;:!?]*",
            re.IGNORECASE,
        ),
    ),
    AbstentionRule(
        pattern_id="abstain.data_dependent_constraint",
        reason_code=REASON_DATA_DEPENDENT_CONSTRAINT,
        priority=3,
        regex=re.compile(
            rf"(?:>=|<=|>|<|\bat\s+least\b|\bat\s+most\b|\bgreater\s+than\b"
            rf"|\bless\s+than\b)\s*(?:the\s+)?"
            rf"(?:n_samples\b|n_features\b"
            rf"|number\s+of\s+(?:samples|features)\b"
            rf"|length\s+of\b"
            rf"|{_ID}\s*[*+/\-])",
            re.IGNORECASE,
        ),
    ),
    AbstentionRule(
        pattern_id="abstain.unsupported_value_type",
        reason_code=REASON_UNSUPPORTED_VALUE_TYPE,
        priority=4,
        regex=re.compile(
            r"(?:one\s+of|values\s+are|must\s+be|must\s+not\s+be"
            r"|cannot\s+be)\s+(?P<env>[\[\{\(][^\n]*)",
            re.IGNORECASE,
        ),
        validator=_collection_head_is_valid,
    ),
    AbstentionRule(
        pattern_id="abstain.missing_parameter",
        reason_code=REASON_MISSING_PARAMETER,
        priority=5,
        regex=re.compile(
            rf"(?:valid|supported|possible|invalid|unsupported)\s+values\s+"
            rf"are\s+{_COLLECTION}",
            re.IGNORECASE,
        ),
    ),
    AbstentionRule(
        pattern_id="abstain.bare_assignment",
        reason_code=REASON_AMBIGUOUS_POLARITY,
        priority=6,
        regex=re.compile(
            rf"\b{_ID}\s*=\s*(?:{_SCALAR}|{_BARE})",
            re.IGNORECASE,
        ),
    ),
    AbstentionRule(
        pattern_id="abstain.bare_collection",
        reason_code=REASON_AMBIGUOUS_POLARITY,
        priority=6,
        regex=re.compile(rf"^\s*{_COLLECTION}\s*$", re.IGNORECASE),
    ),
)


_CONJUNCTION_GUARD = re.compile(
    rf"{_ID}\s*=\s*(?:{_SCALAR}|{_BARE})\s+(?:and|or)\s+$",
    re.IGNORECASE,
)
_CONJUNCTION_GUARDED_FAMILIES = frozenset({_FAMILY_FORBIDDEN_EQ, _FAMILY_REQUIRED_EQ})


# ---------------------------------------------------------------------------
# Decision-ID hashing.
# ---------------------------------------------------------------------------


def normalize_message(message: str) -> str:
    """Collapse whitespace while preserving letter case and punctuation."""

    return " ".join(message.strip().split())


def _canonical_hash(items: list[object]) -> str:
    payload = json.dumps(items, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def constraint_decision_id(
    normalized_message: str, pattern_id: str, span: tuple[int, int]
) -> str:
    """Deterministic decision ID for an actionable constraint."""

    return _canonical_hash([normalized_message, pattern_id, span[0], span[1]])


def abstention_decision_id(
    normalized_message: str,
    reason_code: str,
    matched_pattern_ids: tuple[str, ...],
    span: tuple[int, int],
) -> str:
    """Deterministic decision ID for a parse abstention."""

    tag = "abstain:" + reason_code + ":" + "|".join(sorted(matched_pattern_ids))
    return _canonical_hash([normalized_message, tag, span[0], span[1]])


# ---------------------------------------------------------------------------
# Stage 1 — parse.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Candidate:
    rule: ParserRule
    match: re.Match[str]
    span: tuple[int, int]


class _BuildReject(Exception):
    def __init__(self, reason_code: str, span: tuple[int, int]) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code
        self.span = span


def _decode_group_value(raw: str) -> ScalarValue:
    return _decode_scalar_token(raw)


def _build_constraint(candidate: _Candidate, normalized: str) -> ParsedConstraint:
    """Build the canonical constraint for a surviving candidate."""

    rule = candidate.rule
    match = candidate.match
    span = candidate.span
    polarity, relation = _RELATION_BY_RULE[rule.pattern_id]
    groups = match.groupdict()

    conditions: tuple[ParsedCondition, ...] = ()
    try:
        if rule.family == _FAMILY_OBSERVED_THEN_DOMAIN:
            param = _strip_quotes(groups["parama1"])
            owner = None
            observed_raw = groups["observed"]
            observed = _decode_group_value(observed_raw)
            values = _decode_collection(groups["coll"])
            conditions = (
                ParsedCondition(
                    owner_algorithm=None,
                    parameter_name=param,
                    relation="eq",
                    value=observed,
                ),
            )
        elif rule.family == _FAMILY_CONDITIONAL_REQUIRED:
            param, owner = _extract_ref(match, "1")
            cparam, cowner = _extract_ref(match, "2")
            value = _decode_group_value(groups["value"])
            cvalue = _decode_group_value(groups["cvalue"])
            crel: Literal["eq", "ne"] = "ne" if groups.get("neop") is not None else "eq"
            values = (value,)
            conditions = (
                ParsedCondition(
                    owner_algorithm=cowner,
                    parameter_name=cparam,
                    relation=crel,
                    value=cvalue,
                ),
            )
        elif rule.family == _FAMILY_REQUIRED_TAIL:
            param = _strip_quotes(groups["parama1"])
            owner = None
            values = (_decode_group_value(groups["value"]),)
        elif rule.family in {_FAMILY_FORBIDDEN_SET, _FAMILY_ALLOWED_SET}:
            param, owner = _extract_ref(match, "1")
            values = _decode_collection(groups["coll"])
        elif rule.family == _FAMILY_NUMERIC_BOUND:
            param, owner = _extract_ref(match, "1")
            values = (_decode_group_value(groups["value"]),)
        elif rule.family in {_FAMILY_FORBIDDEN_EQ, _FAMILY_REQUIRED_EQ}:
            if "parama1" in groups and groups.get("parama1") is not None:
                maybe_a = groups.get("parama1")
                maybe_b = groups.get("paramb1")
                if maybe_a is not None or maybe_b is not None:
                    param, owner = _extract_ref(match, "1")
                else:  # pragma: no cover - defensive
                    raise _BuildReject(REASON_MISSING_PARAMETER, span)
            else:
                param, owner = _extract_ref(match, "1")
            values = (_decode_group_value(groups["value"]),)
        else:  # pragma: no cover - all families enumerated above
            raise _BuildReject(REASON_NO_SUPPORTED_PATTERN, span)
    except _ValueRejected as exc:
        raise _BuildReject(exc.reason_code, span) from exc
    except KeyError as exc:  # pragma: no cover - regex/group drift guard
        raise _BuildReject(REASON_MISSING_PARAMETER, span) from exc

    decision_id = constraint_decision_id(normalized, rule.pattern_id, span)
    return ParsedConstraint(
        decision_id=decision_id,
        pattern_id=rule.pattern_id,
        owner_algorithm=owner,
        parameter_name=param,
        polarity=polarity,  # type: ignore[arg-type]
        relation=relation,  # type: ignore[arg-type]
        values=values,
        conditions=conditions,
        source_spans=(span,),
    )


def _constraint_semantics_key(constraint: ParsedConstraint) -> tuple[object, ...]:
    return (
        constraint.polarity,
        constraint.relation,
        constraint.owner_algorithm,
        constraint.parameter_name,
        tuple(_typed_key(v) for v in constraint.values),
        tuple(
            (
                c.owner_algorithm,
                c.parameter_name,
                c.relation,
                _typed_key(c.value),
            )
            for c in constraint.conditions
        ),
    )


def _contains(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def parse_constraints(message: str) -> ParseResult:
    """Parse one raw error message into constraints and audited abstentions.

    The message is normalized first; all spans and decision IDs refer to the
    normalized text.
    """

    normalized = normalize_message(message)
    if not normalized:
        abstention = ParseAbstention(
            decision_id=abstention_decision_id(
                "", REASON_MISSING_ERROR_MESSAGE, (), (0, 0)
            ),
            reason_code=REASON_MISSING_ERROR_MESSAGE,
            matched_pattern_ids=(),
            source_spans=((0, 0),),
        )
        return ParseResult(
            matched_pattern_ids=(),
            suppressed_pattern_ids=(),
            constraints=(),
            abstentions=(abstention,),
        )

    candidates: list[_Candidate] = []
    for rule in PARSER_RULES:
        for match in rule.regex.finditer(normalized):
            candidates.append(_Candidate(rule=rule, match=match, span=match.span()))

    # Ownership resolution: higher tier first; ties broken deterministically.
    candidates.sort(
        key=lambda c: (-c.rule.tier, c.span[0], c.span[1], c.rule.pattern_id)
    )

    accepted: list[_Candidate] = []
    suppressed: list[str] = []
    matched_ids: list[str] = []
    forced_abstentions: list[ParseAbstention] = []

    for candidate in candidates:
        matched_ids.append(candidate.rule.pattern_id)
        container = next(
            (
                a
                for a in accepted
                if a.rule.tier > candidate.rule.tier
                and _contains(a.span, candidate.span)
            ),
            None,
        )
        if container is not None:
            suppressed.append(candidate.rule.pattern_id)
            continue
        accepted.append(candidate)

    # Build constraints; collapse identical same-specificity overlaps; turn
    # conflicting overlaps into abstentions. First-match wins is forbidden.
    built: list[tuple[_Candidate, ParsedConstraint]] = []
    for candidate in accepted:
        try:
            constraint = _build_constraint(candidate, normalized)
        except _BuildReject as reject:
            forced_abstentions.append(
                ParseAbstention(
                    decision_id=abstention_decision_id(
                        normalized,
                        reject.reason_code,
                        (candidate.rule.pattern_id,),
                        reject.span,
                    ),
                    reason_code=reject.reason_code,
                    matched_pattern_ids=(candidate.rule.pattern_id,),
                    source_spans=(reject.span,),
                )
            )
            continue

        prefix = normalized[: candidate.span[0]]
        if candidate.rule.family in _CONJUNCTION_GUARDED_FAMILIES:
            guard = _CONJUNCTION_GUARD.search(prefix)
            if guard is not None:
                union_span = (guard.start(), candidate.span[1])
                forced_abstentions.append(
                    ParseAbstention(
                        decision_id=abstention_decision_id(
                            normalized,
                            REASON_MULTIPLE_VALID_REPAIRS,
                            (candidate.rule.pattern_id,),
                            union_span,
                        ),
                        reason_code=REASON_MULTIPLE_VALID_REPAIRS,
                        matched_pattern_ids=(candidate.rule.pattern_id,),
                        source_spans=(union_span,),
                    )
                )
                continue
        built.append((candidate, constraint))

    surviving: list[tuple[_Candidate, ParsedConstraint]] = []
    conflicted: set[int] = set()
    for idx, (candidate, constraint) in enumerate(built):
        if idx in conflicted:
            continue
        keep = True
        for jdx in range(idx + 1, len(built)):
            if jdx in conflicted:
                continue
            other_candidate, other_constraint = built[jdx]
            if not _overlaps(candidate.span, other_candidate.span):
                continue
            same_key = _constraint_semantics_key(
                constraint
            ) == _constraint_semantics_key(other_constraint)
            if same_key:
                conflicted.add(jdx)  # collapse exact duplicate overlap
                continue
            if _contains(candidate.span, other_candidate.span) and (
                candidate.rule.tier > other_candidate.rule.tier
            ):
                suppressed.append(other_candidate.rule.pattern_id)
                conflicted.add(jdx)
                continue
            union_span = (
                min(candidate.span[0], other_candidate.span[0]),
                max(candidate.span[1], other_candidate.span[1]),
            )
            reason = (
                REASON_AMBIGUOUS_POLARITY
                if constraint.polarity != other_constraint.polarity
                else REASON_CONFLICTING_CONSTRAINTS
            )
            ids = (
                candidate.rule.pattern_id,
                other_candidate.rule.pattern_id,
            )
            forced_abstentions.append(
                ParseAbstention(
                    decision_id=abstention_decision_id(
                        normalized, reason, ids, union_span
                    ),
                    reason_code=reason,
                    matched_pattern_ids=ids,
                    source_spans=(union_span,),
                )
            )
            conflicted.add(idx)
            conflicted.add(jdx)
            keep = False
            break
        if keep and idx not in conflicted:
            surviving.append((candidate, constraint))

    owned_spans = [candidate.span for candidate, _ in surviving]

    # Abstention scan over spans not owned by actionable matches.
    scanned: dict[tuple[int, int], AbstentionRule] = {}
    scan_ids: dict[tuple[int, int], list[str]] = {}
    for rule_a in ABSTENTION_RULES:
        for match in rule_a.regex.finditer(normalized):
            span = match.span()
            if rule_a.validator is not None and not rule_a.validator(match):
                continue
            if any(_contains(owned, span) for owned in owned_spans):
                suppressed.append(rule_a.pattern_id)
                continue
            existing = scanned.get(span)
            if existing is None or rule_a.priority < existing.priority:
                scanned[span] = rule_a
            scan_ids.setdefault(span, []).append(rule_a.pattern_id)

    scan_abstentions: list[ParseAbstention] = []
    for span in sorted(scanned):
        rule_a = scanned[span]
        ids_tuple = tuple(sorted(set(scan_ids[span])))
        scan_abstentions.append(
            ParseAbstention(
                decision_id=abstention_decision_id(
                    normalized, rule_a.reason_code, ids_tuple, span
                ),
                reason_code=rule_a.reason_code,
                matched_pattern_ids=ids_tuple,
                source_spans=(span,),
            )
        )

    constraints = tuple(constraint for _, constraint in surviving)
    abstentions = tuple(forced_abstentions) + tuple(scan_abstentions)
    if not constraints and not abstentions:
        whole = (0, len(normalized))
        abstentions = (
            ParseAbstention(
                decision_id=abstention_decision_id(
                    normalized, REASON_NO_SUPPORTED_PATTERN, (), whole
                ),
                reason_code=REASON_NO_SUPPORTED_PATTERN,
                matched_pattern_ids=(),
                source_spans=(whole,),
            ),
        )

    return ParseResult(
        matched_pattern_ids=tuple(dict.fromkeys(matched_ids)),
        suppressed_pattern_ids=tuple(dict.fromkeys(suppressed)),
        constraints=constraints,
        abstentions=abstentions,
    )


# ---------------------------------------------------------------------------
# Stage 2 — grounding.
# ---------------------------------------------------------------------------


def _iter_algorithm_instances(
    pipeline_json: Mapping[str, object],
) -> Iterator[tuple[str, Mapping[str, object]]]:
    """Yield ``(algorithm_name, params)`` for top-level and nested algorithms."""

    def _walk_params(
        params: Mapping[str, object],
    ) -> Iterator[tuple[str, Mapping[str, object]]]:
        for value in params.values():
            if isinstance(value, Mapping) and "algorithm" in value:
                algorithm = value.get("algorithm")
                nested_params = value.get("params")
                if isinstance(algorithm, str):
                    name = algorithm.split(".")[-1]
                    safe_params = (
                        nested_params if isinstance(nested_params, Mapping) else {}
                    )
                    yield name, safe_params
                    yield from _walk_params(safe_params)

    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, Sequence) or isinstance(algorithms, (str, bytes)):
        return
    for entry in algorithms:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        params = entry.get("params")
        safe_params = params if isinstance(params, Mapping) else {}
        if isinstance(name, str):
            yield name.split(".")[-1], safe_params
            yield from _walk_params(safe_params)


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _surface_targets_by_handle(
    surface_index: ActionSurfaceIndex,
) -> dict[str, list[ActionTarget]]:
    by_handle: dict[str, list[ActionTarget]] = {}
    for target in surface_index.targets:
        by_handle.setdefault(target.target, []).append(target)
    return by_handle


_STRUCT_HANDLE_PREFIX = "STRUCT.NEXT|"


def _iter_trace_events(
    trace: Mapping[str, str | int | float | bool],
) -> Iterator[tuple[str, str, str | int | float | bool]]:
    idx = 0
    while True:
        prefix = f"{idx:04d}"
        method = trace.get(f"{prefix}.method")
        if method is None:
            return
        handle = trace.get(f"{prefix}.handle")
        value = trace.get(f"{prefix}.value")
        if isinstance(method, str) and isinstance(handle, str) and value is not None:
            yield method, handle, value
        idx += 1


def _catalog_key_map(
    target: CategoricalTarget,
) -> dict[tuple[str, str], int] | None:
    """Map typed label keys to option indices; ``None`` marks an unusable catalog."""

    mapping: dict[tuple[str, str], int] = {}
    for entry in target.option_catalog:
        if entry.label is None:
            return None
        raw = entry.label
        try:
            decoded_obj = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            decoded_obj = raw
        if not _is_scalar(decoded_obj):
            decoded_obj = raw
        if isinstance(decoded_obj, float) and not math.isfinite(decoded_obj):
            decoded_obj = raw
        key = _typed_key(decoded_obj)  # type: ignore[arg-type]
        if key in mapping:
            return None
        mapping[key] = entry.option_idx
    return mapping


def _observed_key(value: object) -> tuple[str, str] | None:
    if _is_scalar(value):
        return _typed_key(value)  # type: ignore[arg-type]
    return None


def _trace_consistency(
    handle: str,
    observed: object,
    target: ActionTarget,
    trace: Mapping[str, str | int | float | bool],
) -> str | None:
    """Return an abstention reason when trace and pipeline observations clash."""

    comparable: list[tuple[str, str]] = []
    for method, event_handle, value in _iter_trace_events(trace):
        if event_handle.startswith(_STRUCT_HANDLE_PREFIX):
            continue
        if event_handle != handle:
            continue
        if method == "categorical" and isinstance(target, CategoricalTarget):
            if not isinstance(value, int) or isinstance(value, bool):
                continue
            labels = {e.option_idx: e.label for e in target.option_catalog}
            label = labels.get(value)
            if label is None:
                continue
            try:
                decoded_obj = ast.literal_eval(label)
            except (ValueError, SyntaxError):
                decoded_obj = label
            if not _is_scalar(decoded_obj):
                decoded_obj = label
            comparable.append(_typed_key(decoded_obj))  # type: ignore[arg-type]
        elif method in {"boolean", "continuous", "discrete", "choice"}:
            comparable.append(_typed_key(value))
    if not comparable:
        return None
    if len({key for key in comparable}) > 1:
        return REASON_EVIDENCE_MISMATCH
    observed_key = _observed_key(observed)
    if observed_key is None:
        return None
    trace_key = comparable[0]
    if trace_key != observed_key and _numeric_pair_equal(trace_key, observed_key):
        return None
    if trace_key != observed_key:
        return REASON_EVIDENCE_MISMATCH
    return None


def _numeric_pair_equal(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """Numerically compare int/float keys so ``1`` and ``1.0`` traces agree."""

    numeric_types = {"int", "float"}
    if a[0] in numeric_types and b[0] in numeric_types:
        try:
            return float(ast.literal_eval(a[1])) == float(ast.literal_eval(b[1]))
        except (ValueError, SyntaxError):
            return False
    return False


def _resolve_observed(
    parsed: ParsedConstraint,
    instances: list[tuple[str, Mapping[str, object]]],
    by_handle: dict[str, list[ActionTarget]],
) -> tuple[str, ActionTarget, object] | str:
    """Resolve the unique ``(handle, target, observed)`` or a reason code."""

    owner = (
        parsed.owner_algorithm.split(".")[-1]
        if parsed.owner_algorithm is not None
        else None
    )
    observations: dict[str, list[object]] = {}
    for name, params in instances:
        if owner is not None and name != owner:
            continue
        if parsed.parameter_name in params:
            handle = f"{name}_{parsed.parameter_name}"
            observations.setdefault(handle, []).append(params[parsed.parameter_name])

    surfaced = {h: v for h, v in observations.items() if h in by_handle}
    if not surfaced:
        return REASON_UNKNOWN_TARGET
    if len(surfaced) > 1:
        return REASON_AMBIGUOUS_TARGET

    handle, observed_values = next(iter(surfaced.items()))
    keys = {
        _observed_key(value) if _is_scalar(value) else ("__nonscalar__", repr(value))
        for value in observed_values
    }
    if len(keys) > 1:
        return REASON_AMBIGUOUS_TARGET
    targets = by_handle[handle]
    if len(targets) > 1:
        return REASON_AMBIGUOUS_TARGET
    return handle, targets[0], observed_values[0]


def _resolve_condition(
    condition: ParsedCondition,
    instances: list[tuple[str, Mapping[str, object]]],
) -> tuple[bool, ScalarValue] | str:
    """Resolve one condition against the observed pipeline; True means it holds."""

    owner = (
        condition.owner_algorithm.split(".")[-1]
        if condition.owner_algorithm is not None
        else None
    )
    observed: list[object] = []
    for name, params in instances:
        if owner is not None and name != owner:
            continue
        if condition.parameter_name in params:
            observed.append(params[condition.parameter_name])
    if not observed:
        return REASON_CONDITION_NOT_RESOLVABLE
    keys = {
        _observed_key(value) if _is_scalar(value) else ("__nonscalar__", repr(value))
        for value in observed
    }
    if len(keys) > 1:
        return REASON_CONDITION_NOT_RESOLVABLE
    value = observed[0]
    if not _is_scalar(value):
        return REASON_CONDITION_NOT_RESOLVABLE
    if isinstance(condition.value, BareLabel):
        literal_key = ("str", repr(str(condition.value)))
    else:
        literal_key = _typed_key(condition.value)
    observed_key = _typed_key(value)  # type: ignore[arg-type]
    equal = observed_key == literal_key or _numeric_pair_equal(
        observed_key, literal_key
    )
    holds = equal if condition.relation == "eq" else not equal
    return holds, value  # type: ignore[return-value]


def _admit_values(
    parsed: ParsedConstraint, target: ActionTarget
) -> tuple[ScalarValue, ...] | str:
    """Admit constraint values for the resolved target (bare-label relaxation)."""

    admitted: list[ScalarValue] = []
    catalog: dict[tuple[str, str], int] | None = None
    if isinstance(target, CategoricalTarget):
        catalog = _catalog_key_map(target)
        if catalog is None:
            return REASON_UNREPRESENTABLE_DOMAIN
    for value in parsed.values:
        if isinstance(value, BareLabel):
            if catalog is None:
                return REASON_UNSUPPORTED_VALUE_TYPE
            if ("str", repr(str(value))) not in catalog:
                return REASON_UNSUPPORTED_VALUE_TYPE
            admitted.append(str(value))
        else:
            admitted.append(value)
    return tuple(admitted)


def _compute_violation(
    parsed: ParsedConstraint,
    target: ActionTarget,
    observed: object,
    values: tuple[ScalarValue, ...],
) -> bool | str:
    """Decide whether the observed configuration violates the constraint."""

    if isinstance(target, NumericTarget):
        if not isinstance(observed, (int, float)) or isinstance(observed, bool):
            return REASON_MISSING_OBSERVED_VALUE
        if parsed.relation == "in":
            return REASON_UNREPRESENTABLE_DOMAIN
        candidates = values
        if len(candidates) != 1 or not isinstance(candidates[0], (int, float)):
            return REASON_UNSUPPORTED_VALUE_TYPE
        bound = float(candidates[0])
        observed_f = float(observed)
        if parsed.polarity == "illegal":
            return REASON_UNREPRESENTABLE_DOMAIN
        if parsed.relation == "eq":
            return observed_f != bound
        if parsed.relation == "ge":
            return observed_f < bound
        if parsed.relation == "le":
            return observed_f > bound
        if parsed.relation == "gt":
            return observed_f <= bound
        if parsed.relation == "lt":
            return observed_f >= bound
        return REASON_UNREPRESENTABLE_DOMAIN

    if isinstance(target, BooleanTarget):
        if not isinstance(observed, bool):
            return REASON_MISSING_OBSERVED_VALUE
        if parsed.relation not in {"eq", "in"}:
            return REASON_UNREPRESENTABLE_DOMAIN
        bool_values = [value for value in values if isinstance(value, bool)]
        if len(bool_values) != len(values):
            return REASON_UNSUPPORTED_VALUE_TYPE
        if parsed.relation == "eq":
            required = bool_values[0]
            if parsed.polarity == "legal":
                return observed is not required
            return observed is required
        legal_domain = (
            set(bool_values)
            if parsed.polarity == "legal"
            else {True, False} - set(bool_values)
        )
        if len(legal_domain) != 1:
            return REASON_MULTIPLE_VALID_REPAIRS
        return observed is not next(iter(legal_domain))

    # Categorical target.
    if parsed.relation in {"ge", "le", "gt", "lt"}:
        return REASON_UNREPRESENTABLE_DOMAIN
    observed_key = _observed_key(observed)
    if observed_key is None:
        return REASON_MISSING_OBSERVED_VALUE
    value_keys = {_typed_key(value) for value in values}
    if parsed.polarity == "legal":
        return observed_key not in value_keys
    return observed_key in value_keys


def ground_constraint(
    parsed: ParsedConstraint,
    *,
    evidence: PipelineEvidence,
    surface_index: ActionSurfaceIndex,
) -> GroundingDecision:
    """Ground one parsed constraint against evidence and the action surface.

    Grounding resolves the unique target handle, extracts the observed value
    from ``pipeline_json`` (the authoritative observation), cross-checks the
    sampler trace for parameter handles, resolves conditions, admits values
    (including the bare-label catalog relaxation), and computes violation.
    """

    instances = list(_iter_algorithm_instances(evidence.pipeline_json))
    by_handle = _surface_targets_by_handle(surface_index)

    resolved = _resolve_observed(parsed, instances, by_handle)
    if isinstance(resolved, str):
        return GroundingAbstention(decision_id=parsed.decision_id, reason_code=resolved)
    handle, target, observed = resolved

    mismatch = _trace_consistency(handle, observed, target, evidence.sampler_trace)
    if mismatch is not None:
        return GroundingAbstention(decision_id=parsed.decision_id, reason_code=mismatch)

    condition_values: list[tuple[str, ScalarValue]] = []
    for condition in parsed.conditions:
        outcome = _resolve_condition(condition, instances)
        if isinstance(outcome, str):
            return GroundingAbstention(
                decision_id=parsed.decision_id, reason_code=outcome
            )
        holds, condition_value = outcome
        if parsed.pattern_id.startswith("observed_then_domain") and not holds:
            return GroundingAbstention(
                decision_id=parsed.decision_id,
                reason_code=REASON_EVIDENCE_MISMATCH,
            )
        if not holds:
            return GroundingAbstention(
                decision_id=parsed.decision_id,
                reason_code=REASON_CONSTRAINT_NOT_VIOLATED,
            )
        condition_values.append((condition.parameter_name, condition_value))

    admitted = _admit_values(parsed, target)
    if isinstance(admitted, str):
        return GroundingAbstention(decision_id=parsed.decision_id, reason_code=admitted)

    violated = _compute_violation(parsed, target, observed, admitted)
    if isinstance(violated, str):
        return GroundingAbstention(decision_id=parsed.decision_id, reason_code=violated)

    observed_value: ScalarValue
    if _is_scalar(observed):
        observed_value = observed  # type: ignore[assignment]
    else:
        observed_value = repr(observed)

    grounded = GroundedConstraint(
        parsed=replace(parsed, values=admitted),
        target=target,
        observed_value=observed_value,
        condition_values=tuple(condition_values),
        violated=bool(violated),
    )
    return GroundingSuccess(grounded=grounded)


# ---------------------------------------------------------------------------
# Stage 3 — compile.
# ---------------------------------------------------------------------------


def _abstain_decision(
    parsed: ParsedConstraint, reason: str, target: str | None
) -> ParseDecision:
    return ParseDecision(
        outcome="abstain",
        reason_code=reason,
        matched_pattern_ids=(parsed.pattern_id,),
        target=target,
        action=None,
    )


def compile_guidance(grounded: GroundedConstraint) -> ParseDecision:
    """Compile one grounded constraint into exactly one action or an abstention."""

    parsed = grounded.parsed
    target = grounded.target
    handle = target.target
    rationale = f"rules parser decision {parsed.decision_id}"

    if not grounded.violated:
        return _abstain_decision(parsed, REASON_CONSTRAINT_NOT_VIOLATED, handle)

    if isinstance(target, NumericTarget):
        if parsed.conditions:
            return _abstain_decision(parsed, REASON_UNREPRESENTABLE_DOMAIN, handle)
        if parsed.pattern_id.startswith("required_tail"):
            return _abstain_decision(parsed, REASON_UNREPRESENTABLE_DOMAIN, handle)
        if parsed.polarity != "legal" or parsed.relation not in {"eq", "ge", "le"}:
            return _abstain_decision(parsed, REASON_UNREPRESENTABLE_DOMAIN, handle)
        bound_value = parsed.values[0]
        if not isinstance(bound_value, (int, float)) or isinstance(bound_value, bool):
            return _abstain_decision(parsed, REASON_UNSUPPORTED_VALUE_TYPE, handle)
        bound = float(bound_value)
        clamp_min = target.bounds.clamp_min
        clamp_max = target.bounds.clamp_max
        if parsed.relation == "eq":
            low, high = bound, bound
        elif parsed.relation == "ge":
            low, high = bound, clamp_max
        else:
            low, high = clamp_min, bound
        low = max(low, clamp_min)
        high = min(high, clamp_max)
        if low > high:
            return _abstain_decision(parsed, REASON_OUTSIDE_SURFACE_BOUNDS, handle)
        action: Action = ClampNumeric(
            type="ClampNumeric",
            chunk_id=target.chunk_id,
            target=handle,
            min=low,
            max=high,
            confidence=1.0,
            rationale=rationale,
        )
        return ParseDecision(
            outcome="action",
            reason_code=REASON_EMITTED,
            matched_pattern_ids=(parsed.pattern_id,),
            target=handle,
            action=action,
        )

    if isinstance(target, BooleanTarget):
        bool_values = [value for value in parsed.values if isinstance(value, bool)]
        if parsed.relation == "eq":
            required = bool_values[0]
            legal_value = required if parsed.polarity == "legal" else not required
        else:
            legal_domain = (
                set(bool_values)
                if parsed.polarity == "legal"
                else {True, False} - set(bool_values)
            )
            legal_value = next(iter(legal_domain))
        p_true = _BOOLEAN_TRUE_PRIOR if legal_value else _BOOLEAN_FALSE_PRIOR
        action = SetBooleanPrior(
            type="SetBooleanPrior",
            chunk_id=target.chunk_id,
            target=handle,
            p_true=p_true,
            strength=_PARSER_STRENGTH,
            confidence=1.0,
            rationale=rationale,
        )
        return ParseDecision(
            outcome="action",
            reason_code=REASON_EMITTED,
            matched_pattern_ids=(parsed.pattern_id,),
            target=handle,
            action=action,
        )

    # Categorical target: avoid only the observed invalid option.
    catalog = _catalog_key_map(target)
    if catalog is None:
        return _abstain_decision(parsed, REASON_UNREPRESENTABLE_DOMAIN, handle)
    observed_key = _observed_key(grounded.observed_value)
    if observed_key is None:
        return _abstain_decision(parsed, REASON_MISSING_OBSERVED_VALUE, handle)
    option_idx = catalog.get(observed_key)
    if option_idx is None:
        return _abstain_decision(parsed, REASON_UNREPRESENTABLE_DOMAIN, handle)
    action = AvoidCategorical(
        type="AvoidCategorical",
        chunk_id=target.chunk_id,
        target=handle,
        option_idx=option_idx,
        strength=_PARSER_STRENGTH,
        confidence=1.0,
        rationale=rationale,
    )
    return ParseDecision(
        outcome="action",
        reason_code=REASON_EMITTED,
        matched_pattern_ids=(parsed.pattern_id,),
        target=handle,
        action=action,
    )


# ---------------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------------


def _action_identity(action: Action) -> tuple[object, ...]:
    if isinstance(action, AvoidCategorical):
        return ("categorical", action.chunk_id, action.target, action.option_idx)
    return (type(action).__name__, action.chunk_id, action.target)


def _mark_message_conflicts(
    decisions: list[ParseDecision],
) -> list[ParseDecision]:
    """Convert opposing same-identity actions within one message to abstentions."""

    grouped: dict[tuple[object, ...], list[int]] = {}
    for idx, decision in enumerate(decisions):
        if decision.action is None:
            continue
        grouped.setdefault(_action_identity(decision.action), []).append(idx)

    conflicted: set[int] = set()
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        actions = [decisions[i].action for i in indices]
        first = actions[0]
        if isinstance(first, SetBooleanPrior):
            values = {
                action.p_true
                for action in actions
                if isinstance(action, SetBooleanPrior)
            }
            if len(values) > 1:
                conflicted.update(indices)
        elif isinstance(first, ClampNumeric):
            clamps = [action for action in actions if isinstance(action, ClampNumeric)]
            low = max(action.min for action in clamps)
            high = min(action.max for action in clamps)
            if low > high:
                conflicted.update(indices)

    if not conflicted:
        return decisions
    out: list[ParseDecision] = []
    for idx, decision in enumerate(decisions):
        if idx in conflicted:
            out.append(
                ParseDecision(
                    outcome="abstain",
                    reason_code=REASON_CONFLICTING_CONSTRAINTS,
                    matched_pattern_ids=decision.matched_pattern_ids,
                    target=decision.target,
                    action=None,
                )
            )
        else:
            out.append(decision)
    return out


def parse_and_compile_message(
    *,
    evidence: PipelineEvidence,
    surface_index: ActionSurfaceIndex,
) -> MessageGuidanceResult:
    """Parse, ground, and compile one failed evaluation's error message.

    This is the only parser entry point used by ``RulesProposer``. Parse-stage
    abstentions are preserved in ``parse_result``; per-clause grounding and
    compile dispositions are returned in ``decisions``. Opposing actions
    within the message are downgraded to ``conflicting_constraints``.
    """

    message = evidence.error_message
    if message is None or not message.strip():
        abstention = ParseAbstention(
            decision_id=abstention_decision_id(
                "", REASON_MISSING_ERROR_MESSAGE, (), (0, 0)
            ),
            reason_code=REASON_MISSING_ERROR_MESSAGE,
            matched_pattern_ids=(),
            source_spans=((0, 0),),
        )
        parse_result = ParseResult(
            matched_pattern_ids=(),
            suppressed_pattern_ids=(),
            constraints=(),
            abstentions=(abstention,),
        )
        return MessageGuidanceResult(
            parse_result=parse_result,
            grounding_decisions=(),
            decisions=(),
        )

    parse_result = parse_constraints(message)
    grounding_decisions: list[GroundingDecision] = []
    decisions: list[ParseDecision] = []
    for constraint in parse_result.constraints:
        grounding = ground_constraint(
            constraint, evidence=evidence, surface_index=surface_index
        )
        grounding_decisions.append(grounding)
        if isinstance(grounding, GroundingAbstention):
            decisions.append(_abstain_decision(constraint, grounding.reason_code, None))
        else:
            decisions.append(compile_guidance(grounding.grounded))

    decisions = _mark_message_conflicts(decisions)
    return MessageGuidanceResult(
        parse_result=parse_result,
        grounding_decisions=tuple(grounding_decisions),
        decisions=tuple(decisions),
    )


__all__ = [
    "ABSTENTION_REASON_CODES",
    "ABSTENTION_RULES",
    "AbstentionRule",
    "BareLabel",
    "GroundedConstraint",
    "GroundingAbstention",
    "GroundingDecision",
    "GroundingSuccess",
    "MessageGuidanceResult",
    "ParseAbstention",
    "ParseDecision",
    "ParseResult",
    "ParsedCondition",
    "ParsedConstraint",
    "ParserRule",
    "PARSER_RULES",
    "REASON_EMITTED",
    "ScalarValue",
    "abstention_decision_id",
    "compile_guidance",
    "constraint_decision_id",
    "ground_constraint",
    "normalize_message",
    "parse_and_compile_message",
    "parse_constraints",
]
