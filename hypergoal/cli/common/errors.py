"""Typed CLI exceptions with explicit exit-code mapping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CLIError(Exception):
    """Command error mapped to a deterministic process exit code."""

    message: str
    exit_code: int
