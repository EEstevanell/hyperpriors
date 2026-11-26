"""Shared evaluator stratification helpers."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from random import Random
from typing import Literal, TypeAlias

from hypergoal.core.data import DataSource
from hypergoal.core.typesystem.base import Target
from hypergoal.types import VectorCategorical

StratifyMode: TypeAlias = Literal["auto"] | bool


def normalize_stratify_mode(stratify: object) -> StratifyMode:
    """Validate and normalize a user-facing stratification mode."""

    if stratify == "auto" or isinstance(stratify, bool):
        return stratify
    raise ValueError(f"stratify must be 'auto', True, or False (got {stratify!r}).")


def resolve_stratification_labels(
    data: DataSource,
    *,
    stratify: object,
    context: str,
) -> Sequence[object] | None:
    """Return labels when stratification should be active for this dataset."""

    mode = normalize_stratify_mode(stratify)
    if mode is False:
        return None

    target_columns: list[tuple[str, type]] = []
    for name, field in data.schema.fields.items():
        semantic_type = field.semantic_type
        if issubclass(semantic_type, Target):
            target_columns.append((name, semantic_type))

    if len(target_columns) != 1:
        if mode is True:
            raise ValueError(
                f"{context} stratify=True requires exactly one "
                "Target[VectorCategorical] column."
            )
        return None

    column_name, semantic_type = target_columns[0]
    get_internal_type = getattr(semantic_type, "_get_internal_type", None)
    internal_type = get_internal_type() if callable(get_internal_type) else None
    if not isinstance(internal_type, type) or not issubclass(
        internal_type, VectorCategorical
    ):
        if mode is True:
            raise ValueError(
                f"{context} stratify=True requires exactly one "
                "Target[VectorCategorical] column."
            )
        return None

    return data.column(column_name)


def stratified_kfold_indices(
    indices: list[int],
    *,
    labels: Sequence[object],
    n_folds: int,
    shuffle: bool,
    random_state: int | None,
) -> list[tuple[list[int], list[int]]]:
    """Return strict, deterministic stratified k-fold splits."""

    if n_folds <= 1:
        raise ValueError(f"n_folds must be > 1 (got {n_folds}).")
    if len(indices) != len(labels):
        raise ValueError("indices and labels must have the same length.")

    grouped = _group_indices_by_label(indices, labels=labels)
    for label, group_indices in grouped.items():
        if len(group_indices) < n_folds:
            raise ValueError(
                "Stratified CV requires every class to have at least "
                f"{n_folds} samples (label {label!r} has {len(group_indices)})."
            )

    rng = Random(random_state)
    if shuffle:
        for group_indices in grouped.values():
            rng.shuffle(group_indices)

    val_folds: list[list[int]] = [[] for _ in range(n_folds)]
    for label in _sorted_labels(grouped):
        group_indices = grouped[label]
        for offset, idx in enumerate(group_indices):
            val_folds[offset % n_folds].append(idx)

    if shuffle:
        for fold_indices in val_folds:
            rng.shuffle(fold_indices)

    splits: list[tuple[list[int], list[int]]] = []
    for val_idx in val_folds:
        val_set = set(val_idx)
        train_idx = [idx for idx in indices if idx not in val_set]
        splits.append((train_idx, val_idx))
    return splits


def stratified_holdout_indices(
    indices: list[int],
    *,
    labels: Sequence[object],
    n_test: int,
    shuffle: bool,
    random_state: int | None,
) -> tuple[list[int], list[int]]:
    """Return a strict, deterministic stratified holdout split."""

    n = len(indices)
    if n_test <= 0 or n_test >= n:
        raise ValueError(
            f"n_test must be between 1 and {n - 1} for holdout (got {n_test})."
        )
    if len(indices) != len(labels):
        raise ValueError("indices and labels must have the same length.")

    grouped = _group_indices_by_label(indices, labels=labels)
    label_order = _sorted_labels(grouped)
    n_classes = len(label_order)
    n_train = n - n_test

    for label in label_order:
        count = len(grouped[label])
        if count < 2:
            raise ValueError(
                "Stratified holdout requires at least 2 samples per class "
                f"(label {label!r} has {count})."
            )

    if n_test < n_classes:
        raise ValueError(
            "Stratified holdout requires at least one validation sample per class "
            f"(got n_test={n_test}, num_classes={n_classes})."
        )
    if n_train < n_classes:
        raise ValueError(
            "Stratified holdout requires at least one training sample per class "
            f"(got n_train={n_train}, num_classes={n_classes})."
        )

    rng = Random(random_state)
    if shuffle:
        for group_indices in grouped.values():
            rng.shuffle(group_indices)

    val_counts = _allocate_holdout_validation_counts(
        grouped,
        n_test=n_test,
        label_order=label_order,
    )
    val_idx: list[int] = []
    for label in label_order:
        val_idx.extend(grouped[label][: val_counts[label]])

    val_set = set(val_idx)
    train_idx = [idx for idx in indices if idx not in val_set]
    return train_idx, val_idx


def _group_indices_by_label(
    indices: list[int], *, labels: Sequence[object]
) -> dict[object, list[int]]:
    grouped: dict[object, list[int]] = {}
    try:
        for idx in indices:
            label = labels[idx]
            grouped.setdefault(label, []).append(idx)
    except TypeError as exc:
        raise ValueError(
            "Stratified splitting requires hashable target labels."
        ) from exc
    return grouped


def _allocate_holdout_validation_counts(
    grouped: dict[object, list[int]],
    *,
    n_test: int,
    label_order: list[object],
) -> dict[object, int]:
    val_counts = {label: 1 for label in label_order}
    remaining = n_test - len(label_order)
    if remaining == 0:
        return val_counts

    capacities = {label: len(grouped[label]) - 1 for label in label_order}
    total_capacity = sum(capacities.values())
    allocated_extra = {label: 0 for label in label_order}
    remainders: list[tuple[Fraction, object]] = []

    for label in label_order:
        exact_extra = Fraction(remaining * capacities[label], total_capacity)
        floor_extra = exact_extra.numerator // exact_extra.denominator
        allocated_extra[label] = floor_extra
        remainders.append((exact_extra - floor_extra, label))

    leftover = remaining - sum(allocated_extra.values())
    remainders.sort(key=lambda item: (-item[0], repr(item[1])))
    for _ in range(leftover):
        for _remainder, label in remainders:
            if allocated_extra[label] < capacities[label]:
                allocated_extra[label] += 1
                break

    for label in label_order:
        val_counts[label] += allocated_extra[label]
    return val_counts


def _sorted_labels(grouped: dict[object, list[int]]) -> list[object]:
    return sorted(grouped, key=repr)
