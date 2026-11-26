"""Shared benchmark dataclasses for local text-generation experiment families."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TextGenerationBenchmarkDataset:
    """Benchmark-ready search and held-out splits for one text-generation task."""

    search_prompts: list[str]
    search_targets: list[str]
    search_reference_sets: list[tuple[str, ...]]
    official_test_prompts: list[str]
    official_test_targets: list[str]
    official_test_reference_sets: list[tuple[str, ...]]
    train_split_names: tuple[str, ...]
    test_split_name: str
    task_kind: str
