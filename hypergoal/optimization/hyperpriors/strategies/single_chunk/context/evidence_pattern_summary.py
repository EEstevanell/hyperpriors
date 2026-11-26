"""Typed evidence-pattern helpers for Tier-1 Single-Chunk Hyperpriors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

ClaimSupportClass = Literal["supported", "contradicted", "inconclusive"]
SupportBasis = Literal[
    "positive_dominant",
    "performance_negative_dominant",
    "feasibility_negative_repeated",
    "runtime_negative_repeated",
    "isolated_feasibility_negative",
    "isolated_runtime_negative",
    "tie",
    "none",
]
AdviceType = Literal["PreferCategorical", "AvoidCategorical"]
NegativeEvidenceKind = Literal["performance", "feasibility", "runtime"]

_RUNTIME_STATUSES = {"OOM", "TIMEOUT", "CRASH"}
_FEASIBILITY_STATUSES = {"REJECTED"}
_FEASIBILITY_ERROR_PATTERNS = (
    "supports only",
    "not supported",
    "invalid",
    "incompatible",
    "must be",
    "must have",
    "cannot be",
    "can't be",
    "requires ",
    "expected ",
    "out of range",
    "beyond the limits",
    "mismatch",
)


def classify_claim_support(
    *,
    advice_type: AdviceType,
    positive_hits: int,
    performance_negative_hits: int,
    feasibility_negative_hits: int,
    runtime_negative_hits: int,
) -> tuple[ClaimSupportClass, SupportBasis]:
    """Return support class plus dominant evidence basis for one claim."""

    positive = max(0, int(positive_hits))
    effective_negative, negative_basis = effective_negative_hits_and_basis(
        performance_negative_hits=performance_negative_hits,
        feasibility_negative_hits=feasibility_negative_hits,
        runtime_negative_hits=runtime_negative_hits,
    )
    total_hits = positive + effective_negative
    if total_hits <= 0:
        return "inconclusive", negative_basis
    if positive == effective_negative:
        return "inconclusive", "tie"

    positive_dominant = positive > effective_negative
    if advice_type == "PreferCategorical":
        if positive_dominant:
            return "supported", "positive_dominant"
        return "contradicted", negative_basis

    if positive_dominant:
        return "contradicted", "positive_dominant"
    return "supported", negative_basis


def effective_negative_hits_and_basis(
    *,
    performance_negative_hits: int,
    feasibility_negative_hits: int,
    runtime_negative_hits: int,
) -> tuple[int, SupportBasis]:
    """Collapse typed negatives into contradiction-eligible signal plus a basis label."""

    performance = max(0, int(performance_negative_hits))
    feasibility = max(0, int(feasibility_negative_hits))
    runtime = max(0, int(runtime_negative_hits))

    feasibility_repeated = feasibility if feasibility >= 2 else 0
    runtime_repeated = runtime if runtime >= 2 else 0
    effective_negative = performance + feasibility_repeated + runtime_repeated

    if effective_negative <= 0:
        if runtime > 0:
            return 0, "isolated_runtime_negative"
        if feasibility > 0:
            return 0, "isolated_feasibility_negative"
        return 0, "none"

    if performance >= feasibility_repeated and performance >= runtime_repeated:
        return effective_negative, "performance_negative_dominant"
    if runtime_repeated >= feasibility_repeated:
        return effective_negative, "runtime_negative_repeated"
    return effective_negative, "feasibility_negative_repeated"


def classify_failed_evidence(
    *,
    status: str,
    error_type: str | None,
    error_message: str | None,
) -> NegativeEvidenceKind:
    """Return the typed-negative category for a failed evaluation."""

    normalized_status = str(status).upper()
    if normalized_status in _RUNTIME_STATUSES:
        return "runtime"
    if normalized_status in _FEASIBILITY_STATUSES:
        return "feasibility"
    if normalized_status == "ERROR":
        blob = f"{error_type or ''} {error_message or ''}".lower()
        if any(pattern in blob for pattern in _FEASIBILITY_ERROR_PATTERNS):
            return "feasibility"
    return "runtime"


def build_pattern_support_counters(
    *, evidence_packet: Mapping[str, object]
) -> dict[str, Counter[tuple[str, int]]]:
    """Return directional support counters derived from the evidence packet summary rows."""

    counters = {
        "positive": Counter(),
        "performance_negative": Counter(),
        "feasibility_negative": Counter(),
        "runtime_negative": Counter(),
    }
    for row in _decision_support_rows(evidence_packet):
        key = (row["target"], row["option_idx"])
        counters["positive"][key] += row["positive_hits"]
        counters["performance_negative"][key] += row["performance_negative_hits"]
        counters["feasibility_negative"][key] += row["feasibility_negative_hits"]
        counters["runtime_negative"][key] += row["runtime_negative_hits"]
    return counters


def build_evidence_pattern_summary(
    *,
    evidence_packet: Mapping[str, object],
    max_patterns_per_bucket: int = 5,
) -> str:
    """Build a bounded textual summary of repeated typed evidence patterns."""

    rows = _decision_support_rows(evidence_packet)
    if not rows:
        return (
            "No repeated bindable evidence patterns were found. "
            "Keep exploit claims cautious and prefer exploration when evidence is mixed."
        )

    positive_rows = [row for row in rows if row["positive_hits"] > 0]
    performance_rows = [row for row in rows if row["performance_negative_hits"] > 0]
    feasibility_rows = [row for row in rows if row["feasibility_negative_hits"] > 0]
    runtime_rows = [row for row in rows if row["runtime_negative_hits"] > 0]
    mixed_rows = [
        row
        for row in rows
        if row["positive_hits"] > 0
        and (
            row["performance_negative_hits"]
            + row["feasibility_negative_hits"]
            + row["runtime_negative_hits"]
        )
        > 0
    ]

    lines = [
        "Positive patterns: "
        + _format_bucket(
            rows=positive_rows,
            count_key="positive_hits",
            max_patterns_per_bucket=max_patterns_per_bucket,
        ),
        "Performance-negative patterns: "
        + _format_bucket(
            rows=performance_rows,
            count_key="performance_negative_hits",
            max_patterns_per_bucket=max_patterns_per_bucket,
        ),
        "Feasibility-negative patterns: "
        + _format_bucket(
            rows=feasibility_rows,
            count_key="feasibility_negative_hits",
            max_patterns_per_bucket=max_patterns_per_bucket,
        ),
        "Runtime-negative patterns: "
        + _format_bucket(
            rows=runtime_rows,
            count_key="runtime_negative_hits",
            max_patterns_per_bucket=max_patterns_per_bucket,
        ),
        "Mixed patterns: "
        + _format_mixed_bucket(
            rows=mixed_rows,
            max_patterns_per_bucket=max_patterns_per_bucket,
        ),
    ]
    return "\n".join(lines)


def _decision_support_rows(
    evidence_packet: Mapping[str, object],
) -> list[dict[str, int | str]]:
    raw_rows = evidence_packet.get("decision_support")
    if not isinstance(raw_rows, Sequence):
        return []

    rows: list[dict[str, int | str]] = []
    for item in raw_rows:
        if not isinstance(item, Mapping):
            continue
        target = item.get("target")
        option_idx = item.get("option_idx")
        pattern_text = item.get("pattern_text")
        if not isinstance(target, str) or not target:
            continue
        if not isinstance(option_idx, int):
            continue
        if not isinstance(pattern_text, str) or not pattern_text:
            continue
        rows.append(
            {
                "target": target,
                "option_idx": int(option_idx),
                "pattern_text": pattern_text,
                "positive_hits": _int_field(item.get("positive_hits")),
                "performance_negative_hits": _int_field(
                    item.get("performance_negative_hits")
                ),
                "feasibility_negative_hits": _int_field(
                    item.get("feasibility_negative_hits")
                ),
                "runtime_negative_hits": _int_field(item.get("runtime_negative_hits")),
            }
        )
    return rows


def _format_bucket(
    *,
    rows: Sequence[dict[str, int | str]],
    count_key: Literal[
        "positive_hits",
        "performance_negative_hits",
        "feasibility_negative_hits",
        "runtime_negative_hits",
    ],
    max_patterns_per_bucket: int,
) -> str:
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            -_int_field(row[count_key]),
            -_int_field(row["positive_hits"]),
            str(row["pattern_text"]),
        ),
    )
    if not sorted_rows:
        return "none"
    formatted = [
        _format_row(row) for row in sorted_rows[: max(1, int(max_patterns_per_bucket))]
    ]
    return "; ".join(formatted)


def _format_mixed_bucket(
    *,
    rows: Sequence[dict[str, int | str]],
    max_patterns_per_bucket: int,
) -> str:
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            -(
                _int_field(row["positive_hits"])
                + _int_field(row["performance_negative_hits"])
                + _int_field(row["feasibility_negative_hits"])
                + _int_field(row["runtime_negative_hits"])
            ),
            str(row["pattern_text"]),
        ),
    )
    if not sorted_rows:
        return "none"
    formatted = [
        _format_row(row) for row in sorted_rows[: max(1, int(max_patterns_per_bucket))]
    ]
    return "; ".join(formatted)


def _format_row(row: Mapping[str, int | str]) -> str:
    counts: list[str] = []
    positive = _int_field(row["positive_hits"])
    performance = _int_field(row["performance_negative_hits"])
    feasibility = _int_field(row["feasibility_negative_hits"])
    runtime = _int_field(row["runtime_negative_hits"])
    if positive > 0:
        counts.append(f"{positive} positive")
    if performance > 0:
        counts.append(f"{performance} performance-negative")
    if feasibility > 0:
        counts.append(f"{feasibility} feasibility-negative")
    if runtime > 0:
        counts.append(f"{runtime} runtime-negative")
    joined = ", ".join(counts) if counts else "0 hits"
    return f"{row['pattern_text']} ({joined})"


def _int_field(value: object) -> int:
    return int(value) if isinstance(value, int) else 0
