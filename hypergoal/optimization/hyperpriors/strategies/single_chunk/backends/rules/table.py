"""Static rules-table types, validation, and loading for the ``rules`` backend.

This module owns the typed representation of a static negative-guidance
component table: the odds-matched strength rule shared by every
rate-derived layer, the structural payload validator, and the path loader.
The backend ships no table data: every table is an experiment-supplied input
built offline (see
``hypergoal/examples/experiments/assets/negative_guidance/rules_static_components.json``)
and passed
at execution time via ``hyperpriors.rules_table_path``.

The odds-matched strength rule grants a rate-derived avoid the strongest
semantic tier whose odds multiplier (weak 1.5, moderate 3, strong 6 — the
same constants applied by ``actions/apply.py``) does not exceed the observed
failure odds ``f/s``. The imposed penalty therefore never exceeds the
empirical evidence and the rule has no free parameter.

Complexity: table validation is ``O(top_n)``; the strength rule is ``O(1)``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SemanticStrengthName = Literal["weak", "moderate", "strong"]

RULES_TABLE_SCHEMA_VERSION = "hyperpriors.rules_static_components.v1"
RULES_STRENGTH_RULE_ID = "odds_matched.v1"

STATIC_MINIMUM_FAILURES = 5
STATIC_TOP_N = 5
ONLINE_COMPONENT_MINIMUM_FAILURES = 2
ONLINE_COMPONENT_TOP_N = 5
ONLINE_OPTION_MINIMUM_FAILURES = 2
ONLINE_OPTION_TOP_N = 10

# Mirrors _ODDS_MULTIPLIER_BY_STRENGTH in hypergoal/optimization/hyperpriors/
# actions/apply.py; the strength rule is defined in terms of these constants.
ODDS_MULTIPLIER_BY_STRENGTH: dict[SemanticStrengthName, float] = {
    "weak": 1.5,
    "moderate": 3.0,
    "strong": 6.0,
}


class RulesTableError(ValueError):
    """Raised when the static rules table resource is missing or invalid."""


def odds_matched_strength(
    failure_count: int, success_count: int
) -> SemanticStrengthName:
    """Return the strongest tier whose multiplier the failure odds support.

    Args:
        failure_count: Failed-evaluation exposure count ``f`` (must be >= 0).
        success_count: Successful-evaluation exposure count ``s`` (must be
            >= 0).

    Returns:
        ``"strong"`` when ``f >= 6*s`` (including ``s == 0``), ``"moderate"``
        when ``f >= 3*s``, otherwise ``"weak"``.
    """

    if failure_count < 0 or success_count < 0:
        raise RulesTableError(
            "odds_matched_strength requires non-negative counts "
            f"(got f={failure_count}, s={success_count})."
        )
    if success_count == 0 or failure_count >= 6 * success_count:
        return "strong"
    if failure_count >= 3 * success_count:
        return "moderate"
    return "weak"


def boolean_prior_for_strength(
    strength: SemanticStrengthName, *, toward_true: bool
) -> float:
    """Return the ``p_true`` giving ``k:1`` odds for the granted tier ``k``.

    ``p_true = k/(k+1)`` toward ``True`` and ``1/(k+1)`` toward ``False``,
    computed from the tier multiplier so the values never drift from the
    channel constants.
    """

    multiplier = ODDS_MULTIPLIER_BY_STRENGTH[strength]
    p_true = multiplier / (multiplier + 1.0)
    return p_true if toward_true else 1.0 - p_true


@dataclass(frozen=True, slots=True)
class StaticComponentRule:
    """One historically failing component with its exposure statistics."""

    component: str
    failure_count: int
    success_count: int
    failure_rate: float
    strength: SemanticStrengthName


@dataclass(frozen=True, slots=True)
class RulesSelectionPolicy:
    """The frozen selection policy recorded inside the static resource."""

    suite_names: tuple[str, ...]
    approach: Literal["no-hyperpriors"]
    completed_runs_only: Literal[True]
    failure_definition: Literal["status != SUCCESS"]
    component_counting: Literal["once_per_evaluation"]
    minimum_failures: Literal[5]
    top_n: Literal[5]
    rate_formula: Literal["f/(f+s)"]
    strength_rule: Literal["odds_matched.v1"]


@dataclass(frozen=True, slots=True)
class RulesTable:
    """The validated static component table."""

    schema_version: str
    corpus_fingerprint: str
    included_run_ids: tuple[str, ...]
    included_run_count: int
    included_evaluation_count: int
    selection: RulesSelectionPolicy
    entries: tuple[StaticComponentRule, ...]


def _require(condition: bool, message: str, *, source: str) -> None:
    if not condition:
        raise RulesTableError(f"Invalid rules table from {source}: {message}")


def _require_str(value: object, field: str, *, source: str) -> str:
    _require(
        isinstance(value, str) and len(value) > 0,
        f"field {field!r} must be a non-empty string (got {value!r}).",
        source=source,
    )
    return str(value)


def _require_int(value: object, field: str, *, source: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"field {field!r} must be a non-negative integer (got {value!r}).",
        source=source,
    )
    return int(value)


def parse_rules_table_payload(payload: object, *, source: str) -> RulesTable:
    """Validate a decoded static-table payload and return a ``RulesTable``.

    Every structural, count, rate, ordering, and strength invariant of the
    frozen selection policy is checked; any violation raises
    ``RulesTableError`` naming the offending field.
    """

    _require(isinstance(payload, dict), "payload must be a JSON object.", source=source)
    data: dict[str, object] = dict(payload)  # type: ignore[arg-type]

    schema_version = _require_str(
        data.get("schema_version"), "schema_version", source=source
    )
    _require(
        schema_version == RULES_TABLE_SCHEMA_VERSION,
        f"schema_version must be {RULES_TABLE_SCHEMA_VERSION!r} "
        f"(got {schema_version!r}).",
        source=source,
    )
    corpus_fingerprint = _require_str(
        data.get("corpus_fingerprint"), "corpus_fingerprint", source=source
    )

    run_ids_raw = data.get("included_run_ids")
    _require(
        isinstance(run_ids_raw, list)
        and len(run_ids_raw) > 0
        and all(isinstance(r, str) and r for r in run_ids_raw),
        "included_run_ids must be a non-empty list of non-empty strings.",
        source=source,
    )
    included_run_ids = tuple(str(r) for r in run_ids_raw)  # type: ignore[union-attr]
    _require(
        len(set(included_run_ids)) == len(included_run_ids),
        "included_run_ids must be unique.",
        source=source,
    )
    included_run_count = _require_int(
        data.get("included_run_count"), "included_run_count", source=source
    )
    _require(
        included_run_count == len(included_run_ids),
        f"included_run_count ({included_run_count}) must equal the number of "
        f"included_run_ids ({len(included_run_ids)}).",
        source=source,
    )
    included_evaluation_count = _require_int(
        data.get("included_evaluation_count"),
        "included_evaluation_count",
        source=source,
    )
    _require(
        included_evaluation_count > 0,
        "included_evaluation_count must be positive.",
        source=source,
    )

    selection_raw = data.get("selection")
    _require(
        isinstance(selection_raw, dict),
        "selection must be a JSON object.",
        source=source,
    )
    selection_data: dict[str, object] = dict(selection_raw)  # type: ignore[arg-type]
    # suite_names is provenance metadata recorded by the offline builder; the
    # backend is dataset-agnostic, so validation is structural only: a
    # non-empty, strictly-sorted list of unique, non-empty strings.
    suite_names_raw = selection_data.get("suite_names")
    _require(
        isinstance(suite_names_raw, list)
        and len(suite_names_raw) > 0
        and all(isinstance(name, str) and name for name in suite_names_raw)
        and all(
            earlier < later
            for earlier, later in zip(suite_names_raw, suite_names_raw[1:])
        ),
        "selection.suite_names must be a non-empty, strictly-sorted list of "
        f"unique non-empty strings (got {suite_names_raw!r}).",
        source=source,
    )
    suite_names = tuple(str(name) for name in suite_names_raw)  # type: ignore[union-attr]
    expected_selection: dict[str, object] = {
        "approach": "no-hyperpriors",
        "completed_runs_only": True,
        "failure_definition": "status != SUCCESS",
        "component_counting": "once_per_evaluation",
        "minimum_failures": STATIC_MINIMUM_FAILURES,
        "top_n": STATIC_TOP_N,
        "rate_formula": "f/(f+s)",
        "strength_rule": RULES_STRENGTH_RULE_ID,
    }
    for field, expected in expected_selection.items():
        actual = selection_data.get(field)
        _require(
            actual == expected,
            f"selection.{field} must be {expected!r} (got {actual!r}).",
            source=source,
        )
    selection = RulesSelectionPolicy(
        suite_names=suite_names,
        approach="no-hyperpriors",
        completed_runs_only=True,
        failure_definition="status != SUCCESS",
        component_counting="once_per_evaluation",
        minimum_failures=5,
        top_n=5,
        rate_formula="f/(f+s)",
        strength_rule="odds_matched.v1",
    )

    entries_raw = data.get("entries")
    _require(
        isinstance(entries_raw, list) and len(entries_raw) == STATIC_TOP_N,
        f"entries must be a list of exactly {STATIC_TOP_N} objects "
        f"(got {entries_raw!r}).",
        source=source,
    )
    entries: list[StaticComponentRule] = []
    for position, entry_raw in enumerate(entries_raw):  # type: ignore[union-attr]
        _require(
            isinstance(entry_raw, dict),
            f"entries[{position}] must be a JSON object.",
            source=source,
        )
        entry_data: dict[str, object] = dict(entry_raw)
        component = _require_str(
            entry_data.get("component"), f"entries[{position}].component", source=source
        )
        failure_count = _require_int(
            entry_data.get("failure_count"),
            f"entries[{position}].failure_count",
            source=source,
        )
        success_count = _require_int(
            entry_data.get("success_count"),
            f"entries[{position}].success_count",
            source=source,
        )
        _require(
            failure_count >= STATIC_MINIMUM_FAILURES,
            f"entries[{position}].failure_count must be >= "
            f"{STATIC_MINIMUM_FAILURES} (got {failure_count}).",
            source=source,
        )
        rate_raw = entry_data.get("failure_rate")
        _require(
            isinstance(rate_raw, float) and math.isfinite(rate_raw),
            f"entries[{position}].failure_rate must be a finite float "
            f"(got {rate_raw!r}).",
            source=source,
        )
        failure_rate = float(rate_raw)  # type: ignore[arg-type]
        expected_rate = failure_count / (failure_count + success_count)
        _require(
            failure_rate == expected_rate,
            f"entries[{position}].failure_rate ({failure_rate!r}) must equal "
            f"f/(f+s) ({expected_rate!r}).",
            source=source,
        )
        strength_raw = entry_data.get("strength")
        expected_strength = odds_matched_strength(failure_count, success_count)
        _require(
            strength_raw == expected_strength,
            f"entries[{position}].strength must be {expected_strength!r} per "
            f"the odds-matched rule (got {strength_raw!r}).",
            source=source,
        )
        entries.append(
            StaticComponentRule(
                component=component,
                failure_count=failure_count,
                success_count=success_count,
                failure_rate=failure_rate,
                strength=expected_strength,
            )
        )

    components = [entry.component for entry in entries]
    _require(
        len(set(components)) == len(components),
        f"entries must name unique components (got {components!r}).",
        source=source,
    )
    sort_keys = [
        (-entry.failure_rate, -entry.failure_count, entry.component)
        for entry in entries
    ]
    _require(
        sort_keys == sorted(sort_keys),
        "entries must be ordered by (-failure_rate, -failure_count, component).",
        source=source,
    )

    return RulesTable(
        schema_version=schema_version,
        corpus_fingerprint=corpus_fingerprint,
        included_run_ids=included_run_ids,
        included_run_count=included_run_count,
        included_evaluation_count=included_evaluation_count,
        selection=selection,
        entries=tuple(entries),
    )


def rules_table_to_payload(table: RulesTable) -> dict[str, object]:
    """Serialize a ``RulesTable`` to its canonical JSON payload."""

    return {
        "schema_version": table.schema_version,
        "corpus_fingerprint": table.corpus_fingerprint,
        "included_run_ids": list(table.included_run_ids),
        "included_run_count": table.included_run_count,
        "included_evaluation_count": table.included_evaluation_count,
        "selection": {
            "suite_names": list(table.selection.suite_names),
            "approach": table.selection.approach,
            "completed_runs_only": table.selection.completed_runs_only,
            "failure_definition": table.selection.failure_definition,
            "component_counting": table.selection.component_counting,
            "minimum_failures": table.selection.minimum_failures,
            "top_n": table.selection.top_n,
            "rate_formula": table.selection.rate_formula,
            "strength_rule": table.selection.strength_rule,
        },
        "entries": [
            {
                "component": entry.component,
                "failure_count": entry.failure_count,
                "success_count": entry.success_count,
                "failure_rate": entry.failure_rate,
                "strength": entry.strength,
            }
            for entry in table.entries
        ],
    }


def canonical_table_json(payload: dict[str, object]) -> str:
    """Render a payload as canonical JSON text with a trailing newline."""

    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def load_rules_table_from_path(path: Path) -> RulesTable:
    """Load and validate a static rules table from an explicit file path."""

    if not path.is_file():
        raise RulesTableError(f"Static rules table not found at {path}.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RulesTableError(
            f"Static rules table at {path} is not valid JSON: {exc}."
        ) from exc
    return parse_rules_table_payload(payload, source=str(path))
