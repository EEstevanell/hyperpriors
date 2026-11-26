"""Runtime helpers used by the public AutoML API orchestration."""

from __future__ import annotations

from hypergoal.api.runtime.bootstrap import (
    build_search_state,
    resolve_search_space_or_raise,
)
from hypergoal.api.runtime.factories import (
    resolve_evaluator,
    resolve_max_generations,
    resolve_random_state,
    resolve_search_algorithm,
)
from hypergoal.api.runtime.metadata import (
    persist_run_config_metadata,
    persist_search_space_metadata,
)
from hypergoal.api.runtime.metrics import resolve_metrics
from hypergoal.api.runtime.search_runner import run_search_algorithm
from hypergoal.api.runtime.search_session import SearchSession
from hypergoal.api.runtime.search_wiring import wire_custom_search_observer
from hypergoal.api.runtime.stop_conditions import (
    resolve_max_evaluations,
    resolve_search_timeout_s,
    resolve_termination_reason,
)

__all__ = [
    "build_search_state",
    "persist_run_config_metadata",
    "persist_search_space_metadata",
    "resolve_evaluator",
    "resolve_max_generations",
    "resolve_max_evaluations",
    "resolve_metrics",
    "resolve_random_state",
    "resolve_search_timeout_s",
    "resolve_search_algorithm",
    "resolve_search_space_or_raise",
    "resolve_termination_reason",
    "SearchSession",
    "run_search_algorithm",
    "wire_custom_search_observer",
]
