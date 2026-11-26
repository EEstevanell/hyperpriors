"""Canonical API column naming.

These names are part of the API normalization contract.
"""

from __future__ import annotations


def input_column_names(n_inputs: int) -> tuple[str, ...]:
    """Return canonical input column names for a given number of inputs.

    Args:
        n_inputs: Number of semantic inputs.

    Returns:
        Tuple of column names: ("input",) for single-input tasks, otherwise
        ("input_0", "input_1", ...).
    """

    if n_inputs <= 0:
        raise ValueError(f"n_inputs must be >= 1 (got {n_inputs}).")
    if n_inputs == 1:
        return ("input",)
    return tuple(f"input_{i}" for i in range(n_inputs))
