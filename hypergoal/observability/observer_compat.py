"""Compatibility helpers for observer hook signatures."""

from __future__ import annotations

import inspect
from typing import Callable

from hypergoal.observability.events import JsonValue


def _call_with_fallback(method: Callable[..., None], signatures: list[tuple]) -> None:
    """Call ``method`` with the first argument tuple its signature accepts."""

    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        method(*signatures[0])
        return
    for args in signatures:
        try:
            signature.bind(*args)
        except TypeError:
            continue
        method(*args)
        return
    name = getattr(method, "__qualname__", repr(method))
    raise TypeError(f"Observer hook {name} does not accept any supported signature.")


def call_pipeline_sampled(
    method: Callable[..., None],
    *,
    state: object,
    pipeline_repr: str,
    source: str,
    pipeline_hash: str | None,
    pipeline_json: dict[str, JsonValue] | None,
    sample_seq: int | None = None,
) -> None:
    """Call pipeline-sampled hook supporting legacy and extended signatures."""

    signatures: list[tuple] = []
    if sample_seq is not None:
        signatures.append(
            (
                state,
                pipeline_repr,
                source,
                pipeline_hash,
                pipeline_json,
                sample_seq,
            )
        )
    signatures.append((state, pipeline_repr, source, pipeline_hash, pipeline_json))
    signatures.append((state, pipeline_repr, source, pipeline_hash))
    signatures.append((state, pipeline_repr, source))
    _call_with_fallback(method, signatures)


def call_evaluation_start(
    method: Callable[..., None],
    *,
    state: object,
    generation: int,
    pipeline_hash: str,
    source: str,
    index: int,
    total: int,
    evaluation_seq: int,
    sample_seq: int | None = None,
) -> None:
    """Call evaluation-start hook supporting legacy and extended signatures."""

    signatures: list[tuple] = []
    if sample_seq is not None:
        signatures.append(
            (
                state,
                generation,
                pipeline_hash,
                source,
                index,
                total,
                evaluation_seq,
                sample_seq,
            )
        )
    signatures.append(
        (
            state,
            generation,
            pipeline_hash,
            source,
            index,
            total,
            evaluation_seq,
        )
    )
    _call_with_fallback(method, signatures)
