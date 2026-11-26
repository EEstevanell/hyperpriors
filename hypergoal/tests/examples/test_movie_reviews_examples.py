from __future__ import annotations

from pathlib import Path

import pytest

import hypergoal.examples.movie_reviews_finetune_generative_sentiment_single_chunk_llm as movie_reviews_finetune_single_chunk_llm_example
import hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk_llm as movie_reviews_single_chunk_llm_example
import hypergoal.examples.movie_reviews_zero_shot_generative_sentiment_single_chunk_llm as movie_reviews_zero_shot_single_chunk_llm_example
from hypergoal.examples import movie_reviews_search_sklearn_nltk as search_example
from hypergoal.config.paths import resolve_hypergoal_home
from hypergoal.api.runtime.run_paths import prepare_run_root
from hypergoal.observability import ModelProbabilitiesArtifactObserver
from hypergoal.examples.movie_reviews_data import (
    MOVIE_REVIEWS_DATASET_DESCRIPTION,
    SENTIMENT_NEGATIVE,
    SENTIMENT_POSITIVE,
    build_sentiment_prompt,
    build_sentiment_prompts,
    build_sentiment_task,
    compute_macro_f1,
    configure_example_runtime,
    normalize_sentiment_label,
    sentiment_f1_macro,
    split_dataset,
    to_generative_labels,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    EVALUATION_TIMEOUT_S as FINETUNE_EVALUATION_TIMEOUT_S,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    OBJECTIVE_NAMES as FINETUNE_OBJECTIVE_NAMES,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    OBSERVABLE_NAMES as FINETUNE_OBSERVABLE_NAMES,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    OBSERVABILITY as FINETUNE_OBSERVABILITY,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    MAX_GENERATIONS as FINETUNE_MAX_GENERATIONS,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    POPULATION_SIZE as FINETUNE_POPULATION_SIZE,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    RUN_ID as FINETUNE_RUN_ID,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment import (
    SEARCH_TIMEOUT_S as FINETUNE_SEARCH_TIMEOUT_S,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    EVALUATION_MODE as SEARCH_EVALUATION_MODE,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    EVALUATION_TIMEOUT_S as SEARCH_EVALUATION_TIMEOUT_S,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    OBJECTIVES as SEARCH_OBJECTIVES,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    OBSERVABLES as SEARCH_OBSERVABLES,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    OBSERVABILITY as SEARCH_OBSERVABILITY,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    MAX_GENERATIONS as SEARCH_MAX_GENERATIONS,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    POPULATION_SIZE as SEARCH_POPULATION_SIZE,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import RUN_ID as SEARCH_RUN_ID
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    SEARCH_TIMEOUT_S as SEARCH_SEARCH_TIMEOUT_S,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk import (
    N_FOLDS as SEARCH_N_FOLDS,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    EVALUATION_TIMEOUT_S as ZERO_SHOT_EVALUATION_TIMEOUT_S,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    OBJECTIVE_NAMES as ZERO_SHOT_OBJECTIVE_NAMES,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    OBSERVABLE_NAMES as ZERO_SHOT_OBSERVABLE_NAMES,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    OBSERVABILITY as ZERO_SHOT_OBSERVABILITY,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    MAX_GENERATIONS as ZERO_SHOT_MAX_GENERATIONS,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    POPULATION_SIZE as ZERO_SHOT_POPULATION_SIZE,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    RUN_ID as ZERO_SHOT_RUN_ID,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment import (
    SEARCH_TIMEOUT_S as ZERO_SHOT_SEARCH_TIMEOUT_S,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk import (
    HYPERPRIORS_RUN_CONFIG as MOVIE_SINGLE_CHUNK_RUN_CONFIG,
)
from hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk_llm import (
    HYPERPRIORS_RUN_CONFIG as MOVIE_SINGLE_CHUNK_LLM_RUN_CONFIG,
)
from hypergoal.examples.movie_reviews_zero_shot_generative_sentiment_single_chunk_llm import (
    HYPERPRIORS_RUN_CONFIG as ZERO_SHOT_SINGLE_CHUNK_LLM_RUN_CONFIG,
)
from hypergoal.examples.movie_reviews_finetune_generative_sentiment_single_chunk_llm import (
    HYPERPRIORS_RUN_CONFIG as FINETUNE_SINGLE_CHUNK_LLM_RUN_CONFIG,
)


def test_to_generative_labels_maps_legacy_pos_neg() -> None:
    labels = ["pos", "neg", "positive", "negative", "1", "0"]
    mapped = to_generative_labels(labels)
    assert mapped == [
        SENTIMENT_POSITIVE,
        SENTIMENT_NEGATIVE,
        SENTIMENT_POSITIVE,
        SENTIMENT_NEGATIVE,
        SENTIMENT_POSITIVE,
        SENTIMENT_NEGATIVE,
    ]


def test_build_sentiment_prompt_has_explicit_constraint() -> None:
    prompt = build_sentiment_prompt("A very good movie.")
    assert "exactly one word" in prompt.lower()
    assert "positive or negative" in prompt.lower()
    assert prompt.rstrip().endswith("Sentiment:")


def test_build_sentiment_prompts_preserves_size() -> None:
    prompts = build_sentiment_prompts(["A", "B", "C"], max_chars=10)
    assert len(prompts) == 3


def test_normalize_sentiment_label_handles_variants() -> None:
    assert normalize_sentiment_label("positive") == SENTIMENT_POSITIVE
    assert normalize_sentiment_label("NEGATIVE") == SENTIMENT_NEGATIVE
    assert normalize_sentiment_label("The answer is positive.") == SENTIMENT_POSITIVE
    assert normalize_sentiment_label("pos") == SENTIMENT_POSITIVE
    assert normalize_sentiment_label("neg") == SENTIMENT_NEGATIVE
    assert normalize_sentiment_label("uncertain") is None


def test_split_dataset_returns_non_empty_stratified_partitions() -> None:
    texts = [f"sample-{i}" for i in range(20)]
    labels = ["pos"] * 10 + ["neg"] * 10

    x_train, y_train, x_test, y_test = split_dataset(
        texts, labels, test_size=0.2, seed=5
    )

    assert x_train
    assert x_test
    assert len(x_train) + len(x_test) == len(texts)
    assert sorted(y_train + y_test) == sorted(labels)
    assert set(y_train) == {"pos", "neg"}
    assert set(y_test) == {"pos", "neg"}


def test_build_sentiment_task_builds_aligned_prompt_label_splits() -> None:
    texts = [f"review {i}. good movie." for i in range(20)]
    labels = ["pos"] * 10 + ["neg"] * 10

    train_prompts, train_labels, test_prompts, test_labels = build_sentiment_task(
        texts=texts,
        labels=labels,
        test_size=0.2,
        seed=7,
        max_review_chars=200,
    )

    assert train_prompts
    assert test_prompts
    assert len(train_prompts) == len(train_labels)
    assert len(test_prompts) == len(test_labels)
    assert set(train_labels) == {SENTIMENT_POSITIVE, SENTIMENT_NEGATIVE}
    assert set(test_labels) == {SENTIMENT_POSITIVE, SENTIMENT_NEGATIVE}


def test_compute_macro_f1_handles_unparsed_predictions() -> None:
    score = compute_macro_f1(
        predicted=[SENTIMENT_POSITIVE, SENTIMENT_NEGATIVE, None, SENTIMENT_NEGATIVE],
        expected=[
            SENTIMENT_POSITIVE,
            SENTIMENT_POSITIVE,
            SENTIMENT_NEGATIVE,
            SENTIMENT_NEGATIVE,
        ],
    )
    assert score == pytest.approx(7.0 / 12.0, abs=1e-9)


def test_sentiment_f1_macro_metric_normalizes_generated_labels() -> None:
    score = sentiment_f1_macro(
        y_ref=[
            SENTIMENT_POSITIVE,
            SENTIMENT_NEGATIVE,
            SENTIMENT_POSITIVE,
            SENTIMENT_NEGATIVE,
        ],
        y_pred=["positive", "negative", "unclear", "negative"],
    )
    assert score == pytest.approx(5.0 / 6.0, abs=1e-9)


def test_example_scripts_have_static_run_names() -> None:
    assert SEARCH_RUN_ID == "movie-reviews-search-sklearn-nltk"
    assert ZERO_SHOT_RUN_ID == "movie-reviews-zero-shot-generative-search"
    assert FINETUNE_RUN_ID == "movie-reviews-finetune-generative-search"


def test_example_scripts_use_search_run_ids() -> None:
    assert ZERO_SHOT_RUN_ID.startswith("movie-reviews-")
    assert FINETUNE_RUN_ID.startswith("movie-reviews-")


def test_example_scripts_lock_runtime_bounds() -> None:
    assert SEARCH_SEARCH_TIMEOUT_S == 3600.0
    assert SEARCH_EVALUATION_TIMEOUT_S == 900.0
    assert SEARCH_MAX_GENERATIONS is None
    assert SEARCH_POPULATION_SIZE == 20

    assert ZERO_SHOT_SEARCH_TIMEOUT_S == 1800.0
    assert ZERO_SHOT_EVALUATION_TIMEOUT_S == 300.0
    assert ZERO_SHOT_MAX_GENERATIONS == 10
    assert ZERO_SHOT_POPULATION_SIZE == 20

    assert FINETUNE_SEARCH_TIMEOUT_S == 1800.0
    assert FINETUNE_EVALUATION_TIMEOUT_S == 300.0
    assert FINETUNE_MAX_GENERATIONS == 10
    assert FINETUNE_POPULATION_SIZE == 20


def test_sklearn_example_uses_cv_defaults() -> None:
    assert SEARCH_EVALUATION_MODE == "cv"
    assert SEARCH_N_FOLDS == 2


def test_example_scripts_use_basic_telemetry_and_full_model_report() -> None:
    for profile in (
        SEARCH_OBSERVABILITY,
        ZERO_SHOT_OBSERVABILITY,
        FINETUNE_OBSERVABILITY,
    ):
        assert profile["telemetry"]["mode"] == "basic"
        assert profile["model_updates"]["capture_level"] == "full"
        assert profile["model_updates"]["summary_level"] == "detailed"
        assert profile["model_updates"]["export_to_telemetry"] is True


def test_example_scripts_optimize_macro_f1() -> None:
    assert SEARCH_OBJECTIVES == ["f1_macro"]
    assert SEARCH_OBSERVABLES == ["accuracy"]
    assert ZERO_SHOT_OBJECTIVE_NAMES == ["sentiment_f1_macro"]
    assert ZERO_SHOT_OBSERVABLE_NAMES == ["sentiment_accuracy"]
    assert FINETUNE_OBJECTIVE_NAMES == ["sentiment_f1_macro"]
    assert FINETUNE_OBSERVABLE_NAMES == ["sentiment_accuracy"]


def test_configure_example_runtime_keeps_user_observability_env(monkeypatch) -> None:
    import os

    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "full")
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", "compact")
    configure_example_runtime()
    assert os.environ["HYPERGOAL_TELEMETRY_MODE"] == "full"
    assert os.environ["HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL"] == "compact"


def test_sklearn_example_injects_model_probabilities_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    monkeypatch.setattr(
        search_example,
        "load_movie_reviews",
        lambda *, max_examples=None, seed=None: (["good", "bad"], ["pos", "neg"]),
    )

    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, input_types, output_type) -> None:  # noqa: ANN001
            _ = input_types, output_type

        def fit(self, *args, **kwargs):  # noqa: ANN002, ANN003
            _ = args
            captured["kwargs"] = kwargs
            run_config = kwargs["run"]
            assert run_config.io.run_root is None
            run_root = prepare_run_root(
                run_root=resolve_hypergoal_home() / "runs" / str(run_config.io.run_id),
                delete_existing=bool(run_config.io.delete_existing),
            )
            captured["run_root"] = run_root
            return type(
                "_Run",
                (),
                {
                    "results": [object()],
                    "run_root": run_root,
                    "artifacts_root": run_root / "artifacts",
                    "success": True,
                    "termination_reason": "max_generations_reached",
                    "error_message": None,
                    "search_summary_path": run_root / "meta" / "search_summary.json",
                    "run_config_metadata": {
                        "logging": {"search_log_mode": "interactive"}
                    },
                    "load_search_summary": (
                        lambda self: {
                            "schema_version": "search_summary.v1",
                            "total_evaluated": 0,
                            "success_count": 0,
                            "error_count": 0,
                            "pareto_size": 1,
                        }
                    ),
                },
            )()

    fake_best = type(
        "_Best",
        (),
        {
            "fitness": (0.5,),
            "pipeline_hash": "fake-pipeline-hash",
        },
    )()

    monkeypatch.setattr(search_example, "AutoML", _FakeAutoML)
    monkeypatch.setattr(
        search_example, "select_best_result", lambda *_args, **_kwargs: fake_best
    )

    summary = search_example.run_example(run_id="movie-reviews-observer-injection")

    kwargs_obj = captured["kwargs"]
    assert isinstance(kwargs_obj, dict)
    run_config = kwargs_obj["run"]
    observers_obj = run_config.observers
    assert isinstance(observers_obj, list)
    assert len(observers_obj) == 1
    observer = observers_obj[0]
    assert isinstance(observer, ModelProbabilitiesArtifactObserver)
    assert observer.output_dir is None
    assert observer.dir_name == "model_probabilities_raw"

    run_root = Path(str(summary["run_root"]))
    assert run_root == captured["run_root"]
    assert run_config.io.run_root is None
    assert run_config.io.run_id == "movie-reviews-observer-injection"
    assert captured["kwargs"]["run"].evaluation.evaluation_memory_limit_bytes is None
    assert Path(str(summary["model_probabilities_artifacts_dir"])) == (
        run_root / "artifacts" / "model_probabilities_raw"
    )


def test_movie_reviews_single_chunk_runs_capture_model_probabilities_raw() -> None:
    assert MOVIE_SINGLE_CHUNK_RUN_CONFIG.audit_capture_model_probabilities_raw is True
    assert (
        MOVIE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_model_probabilities_raw is True
    )
    assert MOVIE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_llm_io is True
    assert MOVIE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_prompt_excerpt_chars is None
    assert MOVIE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_llm_prompt_text is True
    assert MOVIE_SINGLE_CHUNK_LLM_RUN_CONFIG.context_max_targets == 256
    assert ZERO_SHOT_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_llm_io is True
    assert ZERO_SHOT_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_prompt_excerpt_chars is None
    assert ZERO_SHOT_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_llm_prompt_text is True
    assert ZERO_SHOT_SINGLE_CHUNK_LLM_RUN_CONFIG.context_max_targets == 256
    assert FINETUNE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_llm_io is True
    assert FINETUNE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_prompt_excerpt_chars is None
    assert FINETUNE_SINGLE_CHUNK_LLM_RUN_CONFIG.audit_capture_llm_prompt_text is True
    assert FINETUNE_SINGLE_CHUNK_LLM_RUN_CONFIG.context_max_targets == 256


@pytest.mark.parametrize(
    ("module_obj", "run_id"),
    [
        (
            movie_reviews_single_chunk_llm_example,
            "movie-reviews-dataset-description-search",
        ),
        (
            movie_reviews_zero_shot_single_chunk_llm_example,
            "movie-reviews-dataset-description-zero-shot",
        ),
        (
            movie_reviews_finetune_single_chunk_llm_example,
            "movie-reviews-dataset-description-finetune",
        ),
    ],
)
def test_movie_reviews_single_chunk_llm_examples_pass_dataset_description(
    monkeypatch: pytest.MonkeyPatch, module_obj: object, run_id: str
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_base_example(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(module_obj, "_run_base_example", _fake_run_base_example)

    summary = module_obj.run_example(run_id=run_id)
    assert summary == {"ok": True}

    llm_config = captured.get("llm")
    assert llm_config is not None
    dataset_description = getattr(llm_config, "dataset_description", None)
    assert dataset_description == MOVIE_REVIEWS_DATASET_DESCRIPTION
    assert "2,000" in str(dataset_description)
    assert "`pos`=1,000" in str(dataset_description)
    assert "`neg`=1,000" in str(dataset_description)
    assert "binary sentiment" in str(dataset_description).lower()
