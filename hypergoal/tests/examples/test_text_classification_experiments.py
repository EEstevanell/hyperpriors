from __future__ import annotations

import pytest

from hypergoal.api import RunHyperpriorsConfig
from hypergoal.examples.ag_news_data import (
    AG_NEWS_DATASET_DESCRIPTION,
    AG_NEWS_DATASET_DESCRIPTION_REDACTED,
)
from hypergoal.examples.liar_data import (
    LIAR_DATASET_DESCRIPTION,
    LIAR_DATASET_DESCRIPTION_REDACTED,
)
from hypergoal.examples.olid_data import OLID_DATASET_DESCRIPTION
from hypergoal.examples.sst2_data import (
    SST2_DATASET_DESCRIPTION,
    SST2_DATASET_DESCRIPTION_REDACTED,
)
from hypergoal.examples.trec6_data import TREC6_DATASET_DESCRIPTION
from hypergoal.examples.twenty_newsgroups_data import (
    TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
)
from hypergoal.examples.experiments import (
    ag_news_hyperpriors_heuristic as ag_news_heuristic,
)
from hypergoal.examples.experiments import (
    ag_news_hyperpriors_hierarchical as ag_news_hierarchical,
)
from hypergoal.examples.experiments import (
    ag_news_hyperpriors_hierarchical_redacted as ag_news_hierarchical_redacted,
)
from hypergoal.examples.experiments import ag_news_hyperpriors_llm as ag_news_llm
from hypergoal.examples.experiments import ag_news_hyperpriors_rules as ag_news_rules
from hypergoal.examples.experiments import (
    ag_news_hyperpriors_rules_online as ag_news_rules_online,
)
from hypergoal.examples.experiments import sst2_hyperpriors_rules as sst2_rules
from hypergoal.examples.experiments import (
    sst2_hyperpriors_rules_online as sst2_rules_online,
)
from hypergoal.examples.experiments import liar_hyperpriors_rules as liar_rules
from hypergoal.examples.experiments import (
    liar_hyperpriors_rules_online as liar_rules_online,
)
from hypergoal.examples.experiments import trec6_hyperpriors_rules as trec6_rules
from hypergoal.examples.experiments import (
    trec6_hyperpriors_rules_online as trec6_rules_online,
)
from hypergoal.examples.experiments import olid_hyperpriors_rules as olid_rules
from hypergoal.examples.experiments import (
    olid_hyperpriors_rules_online as olid_rules_online,
)
from hypergoal.examples.experiments import (
    twenty_newsgroups_hyperpriors_rules as twenty_newsgroups_rules,
)
from hypergoal.examples.experiments import (
    twenty_newsgroups_hyperpriors_rules_online as twenty_newsgroups_rules_online,
)
from hypergoal.examples.experiments import imdb_experiment_common
from hypergoal.examples.experiments import ag_news_no_hyperpriors as ag_news_no_hp
from hypergoal.examples.experiments import liar_hyperpriors_heuristic as liar_heuristic
from hypergoal.examples.experiments import (
    liar_hyperpriors_hierarchical as liar_hierarchical,
)
from hypergoal.examples.experiments import (
    liar_hyperpriors_hierarchical_redacted as liar_hierarchical_redacted,
)
from hypergoal.examples.experiments import liar_hyperpriors_llm as liar_llm
from hypergoal.examples.experiments import liar_no_hyperpriors as liar_no_hp
from hypergoal.examples.experiments import olid_hyperpriors_heuristic as olid_heuristic
from hypergoal.examples.experiments import (
    olid_hyperpriors_hierarchical as olid_hierarchical,
)
from hypergoal.examples.experiments import olid_hyperpriors_llm as olid_llm
from hypergoal.examples.experiments import olid_no_hyperpriors as olid_no_hp
from hypergoal.examples.experiments import sst2_hyperpriors_heuristic as sst2_heuristic
from hypergoal.examples.experiments import (
    sst2_hyperpriors_hierarchical as sst2_hierarchical,
)
from hypergoal.examples.experiments import (
    sst2_hyperpriors_hierarchical_redacted as sst2_hierarchical_redacted,
)
from hypergoal.examples.experiments import sst2_hyperpriors_llm as sst2_llm
from hypergoal.examples.experiments import sst2_no_hyperpriors as sst2_no_hp
from hypergoal.examples.experiments import (
    text_classification_experiment_common as common,
)
from hypergoal.examples.experiments import (
    trec6_hyperpriors_heuristic as trec6_heuristic,
)
from hypergoal.examples.experiments import (
    trec6_hyperpriors_hierarchical as trec6_hierarchical,
)
from hypergoal.examples.experiments import trec6_hyperpriors_llm as trec6_llm
from hypergoal.examples.experiments import trec6_no_hyperpriors as trec6_no_hp
from hypergoal.examples.experiments import (
    twenty_newsgroups_hyperpriors_heuristic as twenty_newsgroups_heuristic,
)
from hypergoal.examples.experiments import (
    twenty_newsgroups_hyperpriors_hierarchical as twenty_newsgroups_hierarchical,
)
from hypergoal.examples.experiments import (
    twenty_newsgroups_hyperpriors_llm as twenty_newsgroups_llm,
)
from hypergoal.examples.experiments import (
    twenty_newsgroups_no_hyperpriors as twenty_newsgroups_no_hp,
)


def test_text_classification_experiment_common_locks_protocol_defaults() -> None:
    assert common.SEARCH_TIMEOUT_S == 21_600.0
    assert common.EVALUATION_MODE == "holdout"
    assert common.TEST_SIZE == 0.2
    assert common.STRATIFY is True
    assert common.OFFICIAL_TEST_TOP_K == 2
    assert common.MAX_GENERATIONS == 10
    assert common.LIAR_EVALUATION_TIMEOUT_S == 900.0
    assert common.SST2_EVALUATION_TIMEOUT_S == 1_800.0
    assert common.AG_NEWS_EVALUATION_TIMEOUT_S == 1_800.0
    assert common.TREC6_EVALUATION_TIMEOUT_S == 900.0
    assert common.OLID_EVALUATION_TIMEOUT_S == 900.0
    assert common.TWENTY_NEWSGROUPS_EVALUATION_TIMEOUT_S == 1_800.0


@pytest.mark.parametrize(
    ("dataset_name", "expected_eval_timeout", "expected_official_test_top_k"),
    [
        ("liar", 900.0, 2),
        ("sst2", 1_800.0, 1),
        ("ag-news", 1_800.0, 2),
        ("trec-6", 900.0, 2),
        ("olid", 900.0, 2),
        ("twenty-newsgroups", 1_800.0, 2),
    ],
)
def test_text_classification_common_forwards_dataset_specific_protocol(
    monkeypatch: pytest.MonkeyPatch,
    dataset_name: str,
    expected_eval_timeout: float,
    expected_official_test_top_k: int,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_text_classification_search_example(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        common,
        "run_text_classification_search_example",
        _fake_run_text_classification_search_example,
    )

    summary = common.run_text_classification_train_only_experiment(
        example_name=f"{dataset_name}_example",
        dataset_name=dataset_name,
        dataset_description=f"{dataset_name} description",
        load_dataset=lambda: None,
        run_id=f"{dataset_name}-run",
        seed=52,
        hyperpriors=RunHyperpriorsConfig(enabled=False),
        epsilon_greed=0.0,
    )

    assert summary == {"ok": True}
    assert captured["dataset_name"] == dataset_name
    assert captured["run_id"] == f"{dataset_name}-run"
    assert captured["seed"] == 52
    assert captured["search_timeout_s"] == 21_600.0
    assert captured["evaluation_timeout_s"] == expected_eval_timeout
    assert captured["max_generations"] == 10
    assert captured["evaluation_mode"] == "holdout"
    assert captured["test_size"] == 0.2
    assert captured["stratify"] is True
    assert captured["official_test_top_k"] == expected_official_test_top_k


@pytest.mark.parametrize(
    ("module", "example_name", "dataset_name", "dataset_description", "markers"),
    [
        (
            sst2_no_hp,
            "sst2_experiment_no_hyperpriors",
            "sst2",
            SST2_DATASET_DESCRIPTION,
            (
                "Stanford Sentiment Treebank",
                "excerpts from movie reviews",
                "neutral examples discarded",
            ),
        ),
        (
            ag_news_no_hp,
            "ag_news_experiment_no_hyperpriors",
            "ag-news",
            AG_NEWS_DATASET_DESCRIPTION,
            (
                "more than 2,000 sources",
                "`world`, `sports`, `business`, and `science_technology`",
                "title and description",
            ),
        ),
        (
            liar_no_hp,
            "liar_experiment_no_hyperpriors",
            "liar",
            LIAR_DATASET_DESCRIPTION,
            (
                "PolitiFact",
                "`pants-fire`, `false`, `barely-true`, `half-true`, `mostly-true`, or `true`",
                "speaker credit history",
            ),
        ),
        (
            trec6_no_hp,
            "trec6_experiment_no_hyperpriors",
            "trec-6",
            TREC6_DATASET_DESCRIPTION,
            ("question classification benchmark", "abbreviation, description"),
        ),
        (
            olid_no_hp,
            "olid_experiment_no_hyperpriors",
            "olid",
            OLID_DATASET_DESCRIPTION,
            ("offensive language identification", "OffensEval 2019"),
        ),
        (
            twenty_newsgroups_no_hp,
            "twenty_newsgroups_experiment_no_hyperpriors",
            "twenty-newsgroups",
            TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
            (
                "20-class English document classification",
                "headers, footers, and quoted",
            ),
        ),
    ],
)
def test_no_hyperpriors_profiles_disable_hyperpriors_and_set_zero_epsilon_greed(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    example_name: str,
    dataset_name: str,
    dataset_description: str,
    markers: tuple[str, ...],
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_text_classification_train_only_experiment(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        module,
        "run_text_classification_train_only_experiment",
        _fake_run_text_classification_train_only_experiment,
    )
    summary = module.run_example(run_id=f"{dataset_name}-no-hp-test")

    assert summary == {"ok": True}
    assert captured["example_name"] == example_name
    assert captured["dataset_name"] == dataset_name
    assert captured["dataset_description"] == dataset_description
    for marker in markers:
        assert marker in dataset_description
    assert "HyperGOAL" not in dataset_description
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0
    hyperpriors = captured["hyperpriors"]
    assert isinstance(hyperpriors, RunHyperpriorsConfig)
    assert hyperpriors.enabled is False


@pytest.mark.parametrize(
    (
        "module",
        "example_name",
        "dataset_name",
        "backend",
        "strategy",
        "dataset_description",
        "markers",
    ),
    [
        (
            sst2_heuristic,
            "sst2_experiment_hyperpriors_heuristic",
            "sst2",
            "heuristic",
            "single_chunk",
            SST2_DATASET_DESCRIPTION,
            ("Stanford Sentiment Treebank", "neutral examples discarded"),
        ),
        (
            ag_news_heuristic,
            "ag_news_experiment_hyperpriors_heuristic",
            "ag-news",
            "heuristic",
            "single_chunk",
            AG_NEWS_DATASET_DESCRIPTION,
            ("more than 2,000 sources", "title and description"),
        ),
        (
            liar_heuristic,
            "liar_experiment_hyperpriors_heuristic",
            "liar",
            "heuristic",
            "single_chunk",
            LIAR_DATASET_DESCRIPTION,
            ("PolitiFact", "speaker credit history"),
        ),
        (
            trec6_heuristic,
            "trec6_experiment_hyperpriors_heuristic",
            "trec-6",
            "heuristic",
            "single_chunk",
            TREC6_DATASET_DESCRIPTION,
            ("question classification benchmark", "abbreviation, description"),
        ),
        (
            olid_heuristic,
            "olid_experiment_hyperpriors_heuristic",
            "olid",
            "heuristic",
            "single_chunk",
            OLID_DATASET_DESCRIPTION,
            ("offensive language identification", "OffensEval 2019"),
        ),
        (
            twenty_newsgroups_heuristic,
            "twenty_newsgroups_experiment_hyperpriors_heuristic",
            "twenty-newsgroups",
            "heuristic",
            "single_chunk",
            TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
            (
                "20-class English document classification",
                "headers, footers, and quoted",
            ),
        ),
        (
            sst2_llm,
            "sst2_experiment_hyperpriors_llm",
            "sst2",
            "llm",
            "single_chunk",
            SST2_DATASET_DESCRIPTION,
            ("Stanford Sentiment Treebank", "neutral examples discarded"),
        ),
        (
            ag_news_llm,
            "ag_news_experiment_hyperpriors_llm",
            "ag-news",
            "llm",
            "single_chunk",
            AG_NEWS_DATASET_DESCRIPTION,
            ("more than 2,000 sources", "title and description"),
        ),
        (
            liar_llm,
            "liar_experiment_hyperpriors_llm",
            "liar",
            "llm",
            "single_chunk",
            LIAR_DATASET_DESCRIPTION,
            ("PolitiFact", "speaker credit history"),
        ),
        (
            trec6_llm,
            "trec6_experiment_hyperpriors_llm",
            "trec-6",
            "llm",
            "single_chunk",
            TREC6_DATASET_DESCRIPTION,
            ("question classification benchmark", "abbreviation, description"),
        ),
        (
            olid_llm,
            "olid_experiment_hyperpriors_llm",
            "olid",
            "llm",
            "single_chunk",
            OLID_DATASET_DESCRIPTION,
            ("offensive language identification", "OffensEval 2019"),
        ),
        (
            twenty_newsgroups_llm,
            "twenty_newsgroups_experiment_hyperpriors_llm",
            "twenty-newsgroups",
            "llm",
            "single_chunk",
            TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
            (
                "20-class English document classification",
                "headers, footers, and quoted",
            ),
        ),
        (
            sst2_hierarchical,
            "sst2_experiment_hyperpriors_hierarchical",
            "sst2",
            "llm",
            "hierarchical",
            SST2_DATASET_DESCRIPTION,
            ("Stanford Sentiment Treebank", "neutral examples discarded"),
        ),
        (
            ag_news_hierarchical,
            "ag_news_experiment_hyperpriors_hierarchical",
            "ag-news",
            "llm",
            "hierarchical",
            AG_NEWS_DATASET_DESCRIPTION,
            ("more than 2,000 sources", "title and description"),
        ),
        (
            liar_hierarchical,
            "liar_experiment_hyperpriors_hierarchical",
            "liar",
            "llm",
            "hierarchical",
            LIAR_DATASET_DESCRIPTION,
            ("PolitiFact", "speaker credit history"),
        ),
        (
            trec6_hierarchical,
            "trec6_experiment_hyperpriors_hierarchical",
            "trec-6",
            "llm",
            "hierarchical",
            TREC6_DATASET_DESCRIPTION,
            ("question classification benchmark", "abbreviation, description"),
        ),
        (
            olid_hierarchical,
            "olid_experiment_hyperpriors_hierarchical",
            "olid",
            "llm",
            "hierarchical",
            OLID_DATASET_DESCRIPTION,
            ("offensive language identification", "OffensEval 2019"),
        ),
        (
            twenty_newsgroups_hierarchical,
            "twenty_newsgroups_experiment_hyperpriors_hierarchical",
            "twenty-newsgroups",
            "llm",
            "hierarchical",
            TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
            (
                "20-class English document classification",
                "headers, footers, and quoted",
            ),
        ),
    ],
)
def test_hyperpriors_profiles_forward_expected_runtime_config(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    example_name: str,
    dataset_name: str,
    backend: str,
    strategy: str,
    dataset_description: str,
    markers: tuple[str, ...],
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_text_classification_train_only_experiment(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        module,
        "run_text_classification_train_only_experiment",
        _fake_run_text_classification_train_only_experiment,
    )
    summary = module.run_example(run_id=f"{dataset_name}-hp-test", seed=46)

    assert summary == {"ok": True}
    assert captured["example_name"] == example_name
    assert captured["dataset_name"] == dataset_name
    assert captured["dataset_description"] == dataset_description
    for marker in markers:
        assert marker in dataset_description
    assert "HyperGOAL" not in dataset_description
    assert captured["seed"] == 46
    assert captured["epsilon_greed"] == 0.0
    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "backend", None) == backend
    assert getattr(hyperpriors, "strategy", None) == strategy
    if backend == "llm":
        llm = captured["llm"]
        assert getattr(llm, "dataset_description", None) == dataset_description
        assert getattr(llm, "timeout_s", None) == 300.0
        assert getattr(llm, "max_retries", None) == 4
    else:
        assert captured.get("llm") is None


@pytest.mark.parametrize(
    (
        "module",
        "example_name",
        "dataset_name",
        "original_description",
        "redacted_description",
        "forbidden_tokens",
    ),
    [
        (
            sst2_hierarchical_redacted,
            "sst2_experiment_hyperpriors_hierarchical_redacted",
            "sst2",
            SST2_DATASET_DESCRIPTION,
            SST2_DATASET_DESCRIPTION_REDACTED,
            ("sst", "stanford", "treebank"),
        ),
        (
            ag_news_hierarchical_redacted,
            "ag_news_experiment_hyperpriors_hierarchical_redacted",
            "ag-news",
            AG_NEWS_DATASET_DESCRIPTION,
            AG_NEWS_DATASET_DESCRIPTION_REDACTED,
            ("ag news", "2,000", "world", "science_technology"),
        ),
        (
            liar_hierarchical_redacted,
            "liar_experiment_hyperpriors_hierarchical_redacted",
            "liar",
            LIAR_DATASET_DESCRIPTION,
            LIAR_DATASET_DESCRIPTION_REDACTED,
            (
                "liar",
                "politifact",
                "pants-fire",
                "barely-true",
                "half-true",
                "mostly-true",
            ),
        ),
    ],
)
def test_hierarchical_redacted_profiles_forward_deidentified_description_only(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    example_name: str,
    dataset_name: str,
    original_description: str,
    redacted_description: str,
    forbidden_tokens: tuple[str, ...],
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_text_classification_search_example(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        common,
        "run_text_classification_search_example",
        _fake_run_text_classification_search_example,
    )
    summary = module.run_example(
        run_id=f"{dataset_name}-hierarchical-redacted-test", seed=46
    )

    assert summary == {"ok": True}
    assert captured["example_name"] == example_name
    assert captured["dataset_name"] == dataset_name
    assert captured["seed"] == 46
    assert captured["epsilon_greed"] == 0.0
    assert captured["dataset_description"] == redacted_description

    llm = captured["llm"]
    assert getattr(llm, "dataset_description", None) == redacted_description
    assert getattr(llm, "timeout_s", None) == 300.0
    assert getattr(llm, "max_retries", None) == 4

    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "strategy", None) == "hierarchical"
    assert getattr(hyperpriors, "backend", None) == "llm"

    assert redacted_description != original_description
    lowered = redacted_description.lower()
    for token in forbidden_tokens:
        assert token not in lowered


@pytest.mark.parametrize(
    ("module", "example_name", "dataset_name", "backend"),
    [
        (ag_news_rules, "ag_news_experiment_hyperpriors_rules", "ag-news", "rules"),
        (
            ag_news_rules_online,
            "ag_news_experiment_hyperpriors_rules_online",
            "ag-news",
            "rules_online",
        ),
        (sst2_rules, "sst2_experiment_hyperpriors_rules", "sst2", "rules"),
        (
            sst2_rules_online,
            "sst2_experiment_hyperpriors_rules_online",
            "sst2",
            "rules_online",
        ),
        (liar_rules, "liar_experiment_hyperpriors_rules", "liar", "rules"),
        (
            liar_rules_online,
            "liar_experiment_hyperpriors_rules_online",
            "liar",
            "rules_online",
        ),
        (trec6_rules, "trec6_experiment_hyperpriors_rules", "trec-6", "rules"),
        (
            trec6_rules_online,
            "trec6_experiment_hyperpriors_rules_online",
            "trec-6",
            "rules_online",
        ),
        (olid_rules, "olid_experiment_hyperpriors_rules", "olid", "rules"),
        (
            olid_rules_online,
            "olid_experiment_hyperpriors_rules_online",
            "olid",
            "rules_online",
        ),
        (
            twenty_newsgroups_rules,
            "twenty_newsgroups_experiment_hyperpriors_rules",
            "twenty-newsgroups",
            "rules",
        ),
        (
            twenty_newsgroups_rules_online,
            "twenty_newsgroups_experiment_hyperpriors_rules_online",
            "twenty-newsgroups",
            "rules_online",
        ),
    ],
)
def test_rules_profiles_forward_frozen_runtime_config(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    example_name: str,
    dataset_name: str,
    backend: str,
) -> None:
    """The classical `rules` / `rules-online` arms reuse the IMDb configs byte-for-byte."""

    captured: dict[str, object] = {}

    def _fake_run_text_classification_train_only_experiment(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        module,
        "run_text_classification_train_only_experiment",
        _fake_run_text_classification_train_only_experiment,
    )
    summary = module.run_example(run_id=f"{dataset_name}-rules-test", seed=46)

    assert summary == {"ok": True}
    assert captured["example_name"] == example_name
    assert captured["dataset_name"] == dataset_name
    assert captured["seed"] == 46
    assert captured["epsilon_greed"] == 0.0
    assert captured.get("llm") is None

    hyperpriors = captured["hyperpriors"]
    expected = (
        imdb_experiment_common.RULES_HYPERPRIORS_RUN_CONFIG
        if backend == "rules"
        else imdb_experiment_common.RULES_ONLINE_HYPERPRIORS_RUN_CONFIG
    )
    assert hyperpriors is expected
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "strategy", None) == "single_chunk"
    assert getattr(hyperpriors, "backend", None) == backend
    if backend == "rules":
        assert getattr(hyperpriors, "rules_table_path", None) == str(
            imdb_experiment_common.RULES_STATIC_TABLE_PATH
        )
        assert imdb_experiment_common.RULES_STATIC_TABLE_PATH.is_file()
    else:
        assert getattr(hyperpriors, "rules_table_path", None) is None
    assert getattr(hyperpriors, "audit_capture_model_probabilities_raw", None) is True
    assert getattr(hyperpriors, "audit_capture_llm_io", None) is False
