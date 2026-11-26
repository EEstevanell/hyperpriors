from __future__ import annotations

from hypergoal.examples.imdb_search_sklearn_nltk import (
    EVALUATION_MODE,
    EVALUATION_MEMORY_LIMIT_BYTES,
    EVALUATION_TIMEOUT_S,
    MAX_GENERATIONS,
    N_FOLDS,
    OBJECTIVES,
    OBSERVABLES,
    OBSERVABILITY,
    POPULATION_SIZE,
    RUN_ID,
    SEARCH_TIMEOUT_S,
)


def test_imdb_example_has_static_run_name() -> None:
    assert RUN_ID == "imdb-search-sklearn-nltk-full"


def test_imdb_example_locks_runtime_bounds() -> None:
    assert SEARCH_TIMEOUT_S == 3600.0
    assert EVALUATION_TIMEOUT_S == 900.0
    assert EVALUATION_MEMORY_LIMIT_BYTES == 64 * 1024**3
    assert MAX_GENERATIONS is None
    assert POPULATION_SIZE == 10


def test_imdb_example_uses_cv_defaults() -> None:
    assert EVALUATION_MODE == "cv"
    assert N_FOLDS == 2


def test_imdb_example_uses_basic_telemetry_and_full_model_report() -> None:
    assert OBSERVABILITY["telemetry"]["mode"] == "basic"
    assert OBSERVABILITY["model_updates"]["capture_level"] == "full"
    assert OBSERVABILITY["model_updates"]["summary_level"] == "detailed"
    assert OBSERVABILITY["model_updates"]["export_to_telemetry"] is True


def test_imdb_example_optimizes_macro_f1() -> None:
    assert OBJECTIVES == ["f1_macro"]
    assert OBSERVABLES == ["accuracy"]
