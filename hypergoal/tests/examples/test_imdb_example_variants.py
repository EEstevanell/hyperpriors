from __future__ import annotations

import hypergoal.examples.imdb_search_sklearn_nltk_single_chunk_llm as imdb_single_chunk_llm_example
from hypergoal.examples.imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION
from hypergoal.examples.imdb_search_sklearn_nltk_single_chunk import (
    EVALUATION_MEMORY_LIMIT_BYTES as HEUR_EVAL_MEMORY_LIMIT_BYTES,
    EVALUATION_TIMEOUT_S as HEUR_EVAL_TIMEOUT_S,
    HYPERPRIORS_RUN_CONFIG as HEUR_RUN_CONFIG,
    MAX_GENERATIONS as HEUR_MAX_GENERATIONS,
    POPULATION_SIZE as HEUR_POPULATION_SIZE,
    RUN_ID as HEUR_RUN_ID,
    SEARCH_TIMEOUT_S as HEUR_SEARCH_TIMEOUT_S,
)
from hypergoal.examples.imdb_search_sklearn_nltk_single_chunk_llm import (
    EVALUATION_MEMORY_LIMIT_BYTES as LLM_EVAL_MEMORY_LIMIT_BYTES,
    EVALUATION_TIMEOUT_S as LLM_EVAL_TIMEOUT_S,
    HYPERPRIORS_RUN_CONFIG as LLM_RUN_CONFIG,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_S,
    MAX_GENERATIONS as LLM_MAX_GENERATIONS,
    POPULATION_SIZE as LLM_POPULATION_SIZE,
    RUN_ID as LLM_RUN_ID,
    SEARCH_TIMEOUT_S as LLM_SEARCH_TIMEOUT_S,
)


def test_imdb_single_chunk_example_has_static_run_name() -> None:
    assert HEUR_RUN_ID == "imdb-search-sklearn-nltk-single-chunk"


def test_imdb_single_chunk_example_locks_runtime_bounds() -> None:
    assert HEUR_SEARCH_TIMEOUT_S == 3600.0
    assert HEUR_EVAL_TIMEOUT_S == 900.0
    assert HEUR_EVAL_MEMORY_LIMIT_BYTES == 64 * 1024**3
    assert HEUR_MAX_GENERATIONS is None
    assert HEUR_POPULATION_SIZE == 10
    assert HEUR_RUN_CONFIG.backend == "heuristic"
    assert HEUR_RUN_CONFIG.enabled is True
    assert HEUR_RUN_CONFIG.audit_capture_model_probabilities_raw is True


def test_imdb_single_chunk_llm_example_has_static_run_name() -> None:
    assert LLM_RUN_ID == "imdb-search-sklearn-nltk-single-chunk-llm-1"


def test_imdb_single_chunk_llm_example_locks_runtime_bounds() -> None:
    assert LLM_SEARCH_TIMEOUT_S == 3600.0
    assert LLM_EVAL_TIMEOUT_S == 900.0
    assert LLM_EVAL_MEMORY_LIMIT_BYTES == 64 * 1024**3
    assert LLM_MAX_GENERATIONS is None
    assert LLM_POPULATION_SIZE == 10
    assert LLM_RUN_CONFIG.backend == "llm"
    assert LLM_RUN_CONFIG.enabled is True
    assert LLM_RUN_CONFIG.audit_capture_model_probabilities_raw is True
    assert LLM_RUN_CONFIG.audit_capture_llm_io is True
    assert LLM_RUN_CONFIG.audit_prompt_excerpt_chars is None
    assert LLM_RUN_CONFIG.audit_capture_llm_prompt_text is True
    assert LLM_RUN_CONFIG.context_max_targets == 256
    assert LLM_TIMEOUT_S == 300.0
    assert LLM_MAX_RETRIES == 4


def test_imdb_single_chunk_llm_example_passes_dataset_description(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_search_example(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        imdb_single_chunk_llm_example,
        "run_imdb_search_example",
        _fake_run_imdb_search_example,
    )

    summary = imdb_single_chunk_llm_example.run_example(run_id="imdb-dataset-desc-test")
    assert summary == {"ok": True}

    llm_config = captured.get("llm")
    assert llm_config is not None
    dataset_description = getattr(llm_config, "dataset_description", None)
    assert dataset_description == IMDB_SENTIMENT_DATASET_DESCRIPTION
    assert "50,000" in str(dataset_description)
    assert "25,000 train + 25,000 test" in str(dataset_description)
    assert "binary sentiment" in str(dataset_description).lower()
    assert getattr(llm_config, "timeout_s", None) == 300.0
    assert getattr(llm_config, "max_retries", None) == 4
