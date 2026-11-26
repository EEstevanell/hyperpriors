"""Sampling traces (evidence-friendly).

The Evidence module persists sampler traces as JSONL, so traces must:
- be JSON-serializable,
- avoid arbitrary Python objects,
- remain compact enough to store per evaluation.

We encode traces as a *flat dict* of primitives to keep JSONL simple.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

SamplerTrace: TypeAlias = dict[str, str | int | float | bool]
"""A JSON-serializable trace of sampling decisions (flat dict of primitives)."""


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One sampling decision (internal representation).

    This is not persisted directly. Use :func:`encode_trace_events` to produce
    a JSON-serializable :data:`SamplerTrace`.
    """

    method: str
    handle: str
    value: int | float | bool
    label: str | None = None


def encode_trace_events(events: list[TraceEvent]) -> SamplerTrace:
    """Encode events into a JSON-serializable flat dict.

    Args:
        events: Ordered list of sampling decisions.

    Returns:
        A flat dict with keys like ``"0000.method"``, ``"0000.handle"``, ``"0000.value"``,
        and optionally ``"0000.label"``.
    """

    trace: SamplerTrace = {}
    for i, e in enumerate(events):
        prefix = f"{i:04d}"
        trace[f"{prefix}.method"] = e.method
        trace[f"{prefix}.handle"] = e.handle
        trace[f"{prefix}.value"] = e.value
        if e.label is not None:
            trace[f"{prefix}.label"] = e.label
    return trace


def default_choice_label(value: object, *, max_len: int = 200) -> str | None:
    """Best-effort stable label for trace readability.

    This is intended for debugging and evidence inspection, not for replay.

    Rules (in order):
    - Types/classes: use ``__name__``.
    - Primitives: use ``repr(value)``.
    - Fallback: use ``repr(value)``.

    The output is truncated to ``max_len``.
    """

    label: str
    if isinstance(value, type):
        label = value.__name__
    else:
        last_algorithm = getattr(value, "last_algorithm", None)
        if isinstance(last_algorithm, type):
            # Prefix-graph nodes: prefer the algorithm class name for readability.
            label = last_algorithm.__name__
        else:
            label = repr(value)

    if not label:
        return None

    if len(label) > max_len:
        return label[: max_len - 3] + "..."
    return label
