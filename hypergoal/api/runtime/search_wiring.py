"""Runtime helpers for search observer wiring and compatibility checks."""

from __future__ import annotations

from hypergoal.api.runtime.search_runtime_config import SearchLogMode
from hypergoal.observability.observers import SearchObserver, combine_observers
from hypergoal.optimization.search import SearchAlgorithm

_SEARCH_OBSERVER_METHODS = (
    "on_run_start",
    "on_generation_start",
    "on_pipeline_sampled",
    "on_evaluation_end",
    "on_generation_end",
    "on_run_end",
)


def wire_custom_search_observer(
    *,
    search_algorithm: SearchAlgorithm,
    session_observer: SearchObserver,
    search_log_mode: SearchLogMode,
) -> int | None:
    """Attach the run session observer to a custom search algorithm.

    Returns:
        Count of observers attached to the algorithm when available; otherwise
        ``None`` (plain/off modes may proceed without observer hooks).
    """

    observer_wired = _attach_session_observer_to_custom_search_algorithm(
        search_algorithm=search_algorithm,
        session_observer=session_observer,
    )
    if observer_wired:
        return _count_algorithm_observers(search_algorithm)
    if search_log_mode in {"interactive", "jsonl"}:
        raise ValueError(
            "search_log_mode='interactive'/'jsonl' requires a custom "
            "search_algorithm that exposes observer hooks compatible "
            "with SearchObserver. Use search_log_mode='plain' or "
            "add a writable 'observer' attribute / set_observer(...) "
            "hook in the custom algorithm."
        )
    return None


def _attach_session_observer_to_custom_search_algorithm(
    *,
    search_algorithm: SearchAlgorithm,
    session_observer: SearchObserver,
) -> bool:
    has_observer_attr = hasattr(search_algorithm, "observer")
    existing = getattr(search_algorithm, "observer", None)
    if has_observer_attr and _is_observer_like(existing):
        try:
            setattr(
                search_algorithm,
                "observer",
                combine_observers((existing, session_observer)),
            )
            return True
        except BaseException:
            return False

    set_observer = getattr(search_algorithm, "set_observer", None)
    if callable(set_observer):
        try:
            set_observer(session_observer)
            return True
        except BaseException:
            return False

    if has_observer_attr:
        try:
            setattr(search_algorithm, "observer", session_observer)
            return True
        except BaseException:
            return False

    return False


def _is_observer_like(candidate: object) -> bool:
    if candidate is None:
        return False

    for method in _SEARCH_OBSERVER_METHODS:
        if not callable(getattr(candidate, method, None)):
            return False
    return hasattr(candidate, "should_stop")


def _count_algorithm_observers(search_algorithm: SearchAlgorithm) -> int | None:
    observer = getattr(search_algorithm, "observer", None)
    if observer is None:
        return None
    observers = getattr(observer, "observers", None)
    if isinstance(observers, tuple):
        return len(observers)
    if _is_observer_like(observer):
        return 1
    return None
