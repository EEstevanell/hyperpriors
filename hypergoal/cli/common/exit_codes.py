"""Shared CLI exit code contract."""

from __future__ import annotations

SUCCESS = 0
USAGE = 2
VALIDATION_ERROR = 10
MISSING_DEPENDENCY = 11
RUNTIME_ERROR = 12
INTERNAL_ERROR = 13

__all__ = [
    "INTERNAL_ERROR",
    "MISSING_DEPENDENCY",
    "RUNTIME_ERROR",
    "SUCCESS",
    "USAGE",
    "VALIDATION_ERROR",
]
