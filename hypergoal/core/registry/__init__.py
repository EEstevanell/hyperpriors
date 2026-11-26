"""Algorithm registry (explicit decorator-based)."""

from hypergoal.core.registry.registry import (
    AlgorithmEntry,
    PIPE_SENTINEL_END,
    PIPE_SENTINEL_START,
    filter_algorithms,
    get_algorithm,
    get_algorithms,
    get_registry,
    register_algorithm,
    register_algorithm_alias,
)
__all__ = [
    "AlgorithmEntry",
    "PIPE_SENTINEL_START",
    "PIPE_SENTINEL_END",
    "register_algorithm",
    "get_registry",
    "get_algorithms",
    "get_algorithm",
    "filter_algorithms",
    "register_algorithm_alias",
]
