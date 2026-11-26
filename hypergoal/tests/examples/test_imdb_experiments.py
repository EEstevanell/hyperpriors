from __future__ import annotations

import pytest

from hypergoal.api import RunHyperpriorsConfig
from hypergoal.examples.experiments import imdb_experiment_common as common
from hypergoal.examples.experiments import (
    imdb_hyperpriors_heuristic as heuristic,
)
from hypergoal.examples.experiments import (
    imdb_hyperpriors_hierarchical as hierarchical,
)
from hypergoal.examples.experiments import (
    imdb_hyperpriors_hierarchical_redacted as hierarchical_redacted,
)
from hypergoal.examples.experiments import imdb_hyperpriors_llm as llm
from hypergoal.examples.experiments import (
    imdb_hyperpriors_rules as rules,
)
from hypergoal.examples.experiments import (
    imdb_hyperpriors_rules_online as rules_online,
)
from hypergoal.examples.experiments import imdb_no_hyperpriors as no_hp
from hypergoal.examples.imdb_data import (
    IMDB_SENTIMENT_DATASET_DESCRIPTION,
    IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED,
    IMDbBenchmarkDataset,
)


def _dataset(*, train_includes_eval_split: bool) -> IMDbBenchmarkDataset:
    return IMDbBenchmarkDataset(
        search_texts=["t1", "t2"],
        search_labels=["pos", "neg"],
        official_test_texts=["x1", "x2"],
        official_test_labels=["pos", "neg"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=train_includes_eval_split,
    )


def test_imdb_experiment_common_locks_runtime_bounds() -> None:
    assert common.SEARCH_TIMEOUT_S == 21_600.0
    assert common.EVALUATION_TIMEOUT_S == 900.0
    assert common.EVALUATION_MEMORY_LIMIT_BYTES == 64 * 1024**3
    assert common.POPULATION_SIZE == 20
    assert common.OFFICIAL_TEST_TOP_K == 2
    assert common.EVALUATION_MODE == "holdout"
    assert common.TEST_SIZE == 0.2
    assert common.STRATIFY is True
    assert common.MAX_GENERATIONS == 10


def test_imdb_experiment_common_uses_full_bounded_telemetry() -> None:
    telemetry = common.OBSERVABILITY["telemetry"]
    assert telemetry["mode"] == "full"
    assert telemetry["sinks"] == ["local"]
    assert telemetry["emit_periodic_snapshots"] is False


def test_load_imdb_train_only_forces_train_split_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, bool] = {}

    def _fake_load_imdb_full(*, include_eval_in_train: bool) -> IMDbBenchmarkDataset:
        captured["include_eval_in_train"] = include_eval_in_train
        return _dataset(train_includes_eval_split=False)

    monkeypatch.setattr(common, "load_imdb_full", _fake_load_imdb_full)
    dataset = common.load_imdb_train_only()

    assert captured["include_eval_in_train"] is False
    assert dataset.train_split_names == ("train",)
    assert dataset.train_includes_eval_split is False


def test_load_imdb_train_only_rejects_eval_merged_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_load_imdb_full(*, include_eval_in_train: bool) -> IMDbBenchmarkDataset:
        _ = include_eval_in_train
        return IMDbBenchmarkDataset(
            search_texts=["t1"],
            search_labels=["pos"],
            official_test_texts=["x1"],
            official_test_labels=["neg"],
            train_split_names=("train", "validation"),
            test_split_name="test",
            train_includes_eval_split=True,
        )

    monkeypatch.setattr(common, "load_imdb_full", _fake_load_imdb_full)
    with pytest.raises(ValueError, match="train_split_names"):
        common.load_imdb_train_only()


def test_imdb_no_hyperpriors_profile_wiring_sets_zero_epsilon_greed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        no_hp, "run_imdb_train_only_experiment", _fake_run_imdb_train_only_experiment
    )
    summary = no_hp.run_example(run_id="imdb-exp-no-hp-test")

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-exp-no-hp-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0
    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is False


def test_imdb_experiment_common_forwards_explicit_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_search_example(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        common, "run_imdb_search_example", _fake_run_imdb_search_example
    )

    summary = common.run_imdb_train_only_experiment(
        example_name="imdb_experiment_no_hyperpriors",
        run_id="imdb-seeded-run",
        seed=45,
        hyperpriors=RunHyperpriorsConfig(enabled=False),
        epsilon_greed=0.0,
    )

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-seeded-run"
    assert captured["seed"] == 45
    assert captured["evaluation_mode"] == "holdout"
    assert captured["test_size"] == 0.2
    assert captured["stratify"] is True


def test_imdb_experiment_common_forwards_holdout_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_search_example(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        common, "run_imdb_search_example", _fake_run_imdb_search_example
    )

    summary = common.run_imdb_train_only_experiment(
        example_name="imdb_experiment_no_hyperpriors",
        run_id="imdb-seeded-run",
        seed=48,
        hyperpriors=RunHyperpriorsConfig(enabled=False),
        epsilon_greed=0.0,
    )

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-seeded-run"
    assert captured["seed"] == 48
    assert captured["search_timeout_s"] == 21_600.0
    assert captured["evaluation_timeout_s"] == 900.0
    assert captured["max_generations"] == 10
    assert captured["evaluation_mode"] == "holdout"
    assert captured["test_size"] == 0.2
    assert captured["stratify"] is True
    assert captured["official_test_top_k"] == 2


def test_imdb_hyperpriors_heuristic_profile_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        heuristic,
        "run_imdb_train_only_experiment",
        _fake_run_imdb_train_only_experiment,
    )
    summary = heuristic.run_example(run_id="imdb-exp-heuristic-test")

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-exp-heuristic-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0
    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "backend", None) == "heuristic"
    assert getattr(hyperpriors, "strategy", None) == "single_chunk"
    assert getattr(hyperpriors, "context_max_targets", None) == 4096
    assert getattr(hyperpriors, "context_max_actions", None) == 24
    assert getattr(hyperpriors, "max_algorithm_actions", None) == 8
    assert getattr(hyperpriors, "max_parameter_actions", None) == 16


def test_imdb_hyperpriors_llm_profile_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        llm, "run_imdb_train_only_experiment", _fake_run_imdb_train_only_experiment
    )
    summary = llm.run_example(run_id="imdb-exp-llm-test")

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-exp-llm-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0

    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "backend", None) == "llm"
    assert getattr(hyperpriors, "context_max_targets", None) == 512
    assert getattr(hyperpriors, "context_max_actions", None) == 48

    llm_config = captured["llm"]
    assert getattr(llm_config, "dataset_description", None)
    assert getattr(llm_config, "timeout_s", None) == 300.0
    assert getattr(llm_config, "max_retries", None) == 4


def test_imdb_hyperpriors_hierarchical_profile_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        hierarchical,
        "run_imdb_train_only_experiment",
        _fake_run_imdb_train_only_experiment,
    )
    summary = hierarchical.run_example(run_id="imdb-exp-hierarchical-test")

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-exp-hierarchical-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0

    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "strategy", None) == "hierarchical"
    assert getattr(hyperpriors, "backend", None) == "llm"
    assert getattr(hyperpriors, "max_algorithm_actions", None) == 8
    assert getattr(hyperpriors, "max_parameter_actions", None) == 16
    assert getattr(hyperpriors, "max_focused_clusters", None) == 2
    assert getattr(hyperpriors, "max_rendered_parameters", None) == 32
    assert getattr(hyperpriors, "max_rendered_traces", None) == 64
    assert getattr(hyperpriors, "context_max_targets", None) is None
    assert getattr(hyperpriors, "context_max_actions", None) is None
    assert getattr(hyperpriors, "memory_enabled", None) is True
    assert getattr(hyperpriors, "hyperprior_memory_size", None) == 5

    llm_config = captured["llm"]
    assert getattr(llm_config, "dataset_description", None)
    assert getattr(llm_config, "timeout_s", None) == 300.0
    assert getattr(llm_config, "max_retries", None) == 4


def test_imdb_hyperpriors_hierarchical_redacted_profile_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        hierarchical_redacted,
        "run_imdb_train_only_experiment",
        _fake_run_imdb_train_only_experiment,
    )
    summary = hierarchical_redacted.run_example(
        run_id="imdb-exp-hierarchical-redacted-test"
    )

    assert summary == {"ok": True}
    assert (
        captured["example_name"] == "imdb_experiment_hyperpriors_hierarchical_redacted"
    )
    assert captured["run_id"] == "imdb-exp-hierarchical-redacted-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0

    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "strategy", None) == "hierarchical"
    assert getattr(hyperpriors, "backend", None) == "llm"

    llm_config = captured["llm"]
    assert (
        getattr(llm_config, "dataset_description", None)
        == IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED
    )
    assert getattr(llm_config, "timeout_s", None) == 300.0
    assert getattr(llm_config, "max_retries", None) == 4

    assert (
        IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED
        != IMDB_SENTIMENT_DATASET_DESCRIPTION
    )
    lowered = IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED.lower()
    for token in ("imdb", "large movie review", "50,000", "25,000"):
        assert token not in lowered


def test_imdb_hyperpriors_rules_profile_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        rules,
        "run_imdb_train_only_experiment",
        _fake_run_imdb_train_only_experiment,
    )
    summary = rules.run_example(run_id="imdb-exp-rules-test")

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-exp-rules-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0
    assert "llm" not in captured

    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "strategy", None) == "single_chunk"
    assert getattr(hyperpriors, "backend", None) == "rules"
    assert getattr(hyperpriors, "rules_table_path", None) == str(
        common.RULES_STATIC_TABLE_PATH
    )
    assert getattr(hyperpriors, "context_max_targets", None) == 512
    assert getattr(hyperpriors, "context_max_actions", None) == 48
    assert getattr(hyperpriors, "audit_capture_model_probabilities_raw", None) is True
    assert getattr(hyperpriors, "audit_capture_llm_io", None) is False


def test_imdb_hyperpriors_rules_online_profile_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_imdb_train_only_experiment(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        rules_online,
        "run_imdb_train_only_experiment",
        _fake_run_imdb_train_only_experiment,
    )
    summary = rules_online.run_example(run_id="imdb-exp-rules-online-test")

    assert summary == {"ok": True}
    assert captured["run_id"] == "imdb-exp-rules-online-test"
    assert captured["seed"] == common.DEFAULT_SEED
    assert captured["epsilon_greed"] == 0.0
    assert "llm" not in captured

    hyperpriors = captured["hyperpriors"]
    assert getattr(hyperpriors, "enabled", None) is True
    assert getattr(hyperpriors, "strategy", None) == "single_chunk"
    assert getattr(hyperpriors, "backend", None) == "rules_online"
    assert getattr(hyperpriors, "rules_table_path", None) is None
    assert getattr(hyperpriors, "context_max_targets", None) == 512
    assert getattr(hyperpriors, "context_max_actions", None) == 48
    assert getattr(hyperpriors, "audit_capture_model_probabilities_raw", None) is True
    assert getattr(hyperpriors, "audit_capture_llm_io", None) is False


def test_imdb_rules_static_table_asset_exists_and_validates() -> None:
    from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.rules import (
        load_rules_table_from_path,
    )

    assert common.RULES_STATIC_TABLE_PATH.is_file()
    table = load_rules_table_from_path(common.RULES_STATIC_TABLE_PATH)
    assert len(table.entries) == 5


def test_imdb_hyperpriors_heuristic_main_parses_seed_flag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_example(*, run_id: str, seed: int) -> dict[str, object]:
        captured["run_id"] = run_id
        captured["seed"] = seed
        return {"run_id": run_id, "seed": seed}

    monkeypatch.setattr(heuristic, "run_example", _fake_run_example)

    assert heuristic.main(["--run-id", "seeded-heuristic", "--seed", "43"]) == 0
    payload = capsys.readouterr().out

    assert captured == {"run_id": "seeded-heuristic", "seed": 43}
    assert '"seed": 43' in payload
