"""Shared prompt-safe algorithm metadata helpers for Hyperpriors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from hypergoal.core.registry import get_algorithm


@dataclass(frozen=True, slots=True)
class AlgorithmPromptMetadata:
    """Compact prompt-safe metadata for one algorithm."""

    family: str | None
    parameter_count: int | None
    context_window: int | None
    resource_modes_supported: tuple[str, ...]


def build_algorithm_prompt_metadata(
    algorithm_name: str,
) -> AlgorithmPromptMetadata | None:
    """Resolve concise prompt metadata for one registered algorithm name."""

    algorithm_cls = get_algorithm(algorithm_name)
    if algorithm_cls is None:
        return None

    family_raw = getattr(algorithm_cls, "family", None)
    family = family_raw if isinstance(family_raw, str) and family_raw.strip() else None

    parameter_count_raw = getattr(algorithm_cls, "parameter_count", None)
    parameter_count = (
        int(parameter_count_raw)
        if isinstance(parameter_count_raw, int) and parameter_count_raw > 0
        else None
    )

    context_window_raw = getattr(algorithm_cls, "context_window", None)
    context_window = (
        int(context_window_raw)
        if isinstance(context_window_raw, int) and context_window_raw > 0
        else None
    )

    resource_modes_raw = getattr(algorithm_cls, "resource_modes_supported", None)
    resource_modes_supported: tuple[str, ...] = ()
    if isinstance(resource_modes_raw, Sequence) and not isinstance(
        resource_modes_raw, str
    ):
        resource_modes_supported = tuple(
            str(item)
            for item in resource_modes_raw
            if isinstance(item, str) and item.strip()
        )

    metadata = AlgorithmPromptMetadata(
        family=family,
        parameter_count=parameter_count,
        context_window=context_window,
        resource_modes_supported=resource_modes_supported,
    )
    if not any(
        (
            metadata.family is not None,
            metadata.parameter_count is not None,
            metadata.context_window is not None,
            len(metadata.resource_modes_supported) > 0,
        )
    ):
        return None
    return metadata


def render_algorithm_prompt_metadata_lines(algorithm_name: str) -> list[str]:
    """Render compact prompt lines for one algorithm, or nothing when absent."""

    metadata = build_algorithm_prompt_metadata(algorithm_name)
    if metadata is None:
        return []

    lines: list[str] = []
    if metadata.family is not None:
        lines.append(f"- family: {metadata.family}")
    if metadata.parameter_count is not None:
        lines.append(
            f"- params: {_format_parameter_count_short(metadata.parameter_count)}"
        )
    if metadata.context_window is not None:
        lines.append(f"- context: {metadata.context_window}")
    return lines


def _format_parameter_count_short(value: int) -> str:
    if value >= 1_000_000_000:
        billions = value / 1_000_000_000
        if billions >= 10:
            return f"{billions:.0f}B"
        return f"{billions:.1f}B"
    millions = value / 1_000_000
    return f"{millions:.0f}M"
