"""Shared utilities for HyperGOAL CLI command modules."""

from hypergoal.cli.common.errors import CLIError
from hypergoal.cli.common.exit_codes import (
    INTERNAL_ERROR,
    MISSING_DEPENDENCY,
    RUNTIME_ERROR,
    SUCCESS,
    USAGE,
    VALIDATION_ERROR,
)

__all__ = [
    "CLIError",
    "INTERNAL_ERROR",
    "MISSING_DEPENDENCY",
    "RUNTIME_ERROR",
    "SUCCESS",
    "USAGE",
    "VALIDATION_ERROR",
]
