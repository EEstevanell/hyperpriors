"""Compatibility adapter for executing search algorithms."""

from __future__ import annotations

import inspect
from typing import cast

from hypergoal.api.runtime.stop_conditions import (
    SearchTerminationReason,
    is_termination_reason,
)
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.search import SearchAlgorithm, SearchResult, SearchState
from hypergoal.runtime.evaluation import Evaluator


def run_search_algorithm(
    *,
    search_algorithm: SearchAlgorithm,
    state: SearchState,
    evaluator: Evaluator,
    max_generations: int,
    max_evaluations: int | None,
    search_timeout_s: float | None,
    persistence: EvidenceStore,
) -> list[SearchResult]:
    run_method = search_algorithm.run
    try:
        signature = inspect.signature(run_method)
    except (TypeError, ValueError):
        signature = None

    supports_var_kwargs = False
    parameters: dict[str, inspect.Parameter] = {}
    if signature is not None:
        parameters = dict(signature.parameters)
        supports_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    else:
        supports_var_kwargs = True

    kwargs: dict[str, object] = {
        "max_generations": int(max_generations),
    }
    if _supports_parameter("persistence", parameters, supports_var_kwargs):
        kwargs["persistence"] = persistence
    if max_evaluations is not None and _supports_parameter(
        "max_evaluations", parameters, supports_var_kwargs
    ):
        kwargs["max_evaluations"] = int(max_evaluations)
    if search_timeout_s is not None and _supports_parameter(
        "search_timeout_s", parameters, supports_var_kwargs
    ):
        kwargs["search_timeout_s"] = float(search_timeout_s)

    return run_method(
        state,
        evaluator,
        **kwargs,
    )


def read_search_termination_reason(
    search_algorithm: SearchAlgorithm,
) -> SearchTerminationReason | None:
    """Read canonical termination reason exposed by a search algorithm when present."""

    for name in ("last_termination_reason", "termination_reason"):
        value = getattr(search_algorithm, name, None)
        if is_termination_reason(value):
            return cast(SearchTerminationReason, value)
    return None


def _supports_parameter(
    parameter_name: str,
    parameters: dict[str, inspect.Parameter],
    supports_var_kwargs: bool,
) -> bool:
    return supports_var_kwargs or parameter_name in parameters
