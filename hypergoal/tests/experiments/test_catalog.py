from __future__ import annotations

from pathlib import Path

import pytest

import hypergoal.experiments.catalog as catalog
from hypergoal.experiments.catalog import (
    ExperimentSuiteValidationError,
    plan_experiment_suite,
)


def test_plan_experiment_suite_imdb_expands_all_seeded_tasks(tmp_path: Path) -> None:
    tasks = plan_experiment_suite(
        "imdb",
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert len(tasks) == 180
    assert {task.selector_leaf for task in tasks} == {
        "imdb/no-hyperpriors",
        "imdb/heuristic",
        "imdb/hierarchical",
        "imdb/hierarchical-glm",
        "imdb/hierarchical-redacted",
        "imdb/hierarchical-no-verdicts",
        "imdb/hierarchical-no-params",
        "imdb/hierarchical-no-memory",
        "imdb/hierarchical-nemotron",
        "imdb/hierarchical-redacted-nemotron",
        "imdb/hierarchical-no-verdicts-nemotron",
        "imdb/hierarchical-no-params-nemotron",
        "imdb/hierarchical-no-memory-nemotron",
        "imdb/rules",
        "imdb/rules-online",
    }
    assert {task.seed for task in tasks} == set(range(42, 54))

    rules_tasks = [task for task in tasks if task.selector_leaf == "imdb/rules"]
    rules_online_tasks = [
        task for task in tasks if task.selector_leaf == "imdb/rules-online"
    ]
    assert len(rules_tasks) == 12
    assert len(rules_online_tasks) == 12

    rules_seed_47 = next(task for task in rules_tasks if task.seed == 47)
    assert rules_seed_47.example_name == "imdb_experiment_hyperpriors_rules"
    assert rules_seed_47.profile_name == "benchmark-15m"
    assert rules_seed_47.required_env == ()
    assert rules_seed_47.logical_run_id == "imdb-rules-seed-47"

    rules_online_seed_53 = next(task for task in rules_online_tasks if task.seed == 53)
    assert (
        rules_online_seed_53.example_name == "imdb_experiment_hyperpriors_rules_online"
    )
    assert rules_online_seed_53.profile_name == "benchmark-15m"
    assert rules_online_seed_53.required_env == ()
    assert rules_online_seed_53.logical_run_id == "imdb-rules-online-seed-53"

    heuristic_seed_43 = next(
        task
        for task in tasks
        if task.selector_leaf == "imdb/heuristic" and task.seed == 43
    )
    assert heuristic_seed_43.example_name == "imdb_experiment_hyperpriors_heuristic"
    assert heuristic_seed_43.profile_name == "benchmark-15m"
    assert heuristic_seed_43.required_env == ()
    assert heuristic_seed_43.logical_run_id == "imdb-heuristic-seed-43"
    assert heuristic_seed_43.example_run_root == (
        tmp_path / ".hypergoal" / "runs" / "imdb" / "heuristic" / "seed-43"
    )
    assert heuristic_seed_43.slurm_run_dir == (
        tmp_path / ".hypergoal" / "runs" / "slurm" / "imdb" / "heuristic" / "seed-43"
    )
    assert heuristic_seed_43.slurm_stdout_path == (
        heuristic_seed_43.slurm_run_dir / "logs" / "%j.out"
    )
    assert heuristic_seed_43.slurm_stderr_path == (
        heuristic_seed_43.slurm_run_dir / "logs" / "%j.err"
    )
    assert heuristic_seed_43.payload_command[-2:] == ("--seed", "43")

    hierarchical_seed_52 = next(
        task
        for task in tasks
        if task.selector_leaf == "imdb/hierarchical" and task.seed == 52
    )
    assert (
        hierarchical_seed_52.example_name == "imdb_experiment_hyperpriors_hierarchical"
    )
    assert hierarchical_seed_52.profile_name == "benchmark-15m"
    assert hierarchical_seed_52.required_env == (
        "FIREWORKS_API_KEY_A",
        "FIREWORKS_API_KEY_B",
    )
    assert hierarchical_seed_52.logical_run_id == "imdb-hierarchical-seed-52"
    assert hierarchical_seed_52.example_run_root == (
        tmp_path / ".hypergoal" / "runs" / "imdb" / "hierarchical" / "seed-52"
    )


def test_plan_experiment_suite_rejects_removed_imdb_holdout_selector(
    tmp_path: Path,
) -> None:
    with pytest.raises(ExperimentSuiteValidationError, match="Unknown selector"):
        plan_experiment_suite(
            "imdb-holdout-6h-15m-top2",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )


@pytest.mark.parametrize(
    ("selector", "expected_leaves", "expected_task_count", "expected_seeds"),
    [
        (
            "sst2",
            {
                "sst2/no-hyperpriors",
                "sst2/heuristic",
                "sst2/hierarchical",
                "sst2/hierarchical-glm",
                "sst2/hierarchical-redacted",
                "sst2/hierarchical-20b",
                "sst2/rules",
                "sst2/rules-online",
                "sst2/hierarchical-nemotron",
                "sst2/hierarchical-redacted-nemotron",
            },
            180,
            set(range(42, 60)),
        ),
        (
            "ag-news",
            {
                "ag-news/no-hyperpriors",
                "ag-news/heuristic",
                "ag-news/hierarchical",
                "ag-news/hierarchical-glm",
                "ag-news/hierarchical-redacted",
                "ag-news/rules",
                "ag-news/rules-online",
                "ag-news/hierarchical-nemotron",
                "ag-news/hierarchical-redacted-nemotron",
            },
            162,
            set(range(42, 60)),
        ),
        (
            "liar",
            {
                "liar/no-hyperpriors",
                "liar/heuristic",
                "liar/hierarchical",
                "liar/hierarchical-glm",
                "liar/hierarchical-redacted",
                "liar/rules",
                "liar/rules-online",
                "liar/hierarchical-nemotron",
                "liar/hierarchical-redacted-nemotron",
            },
            162,
            set(range(42, 60)),
        ),
        (
            "trec-6",
            {
                "trec-6/no-hyperpriors",
                "trec-6/heuristic",
                "trec-6/hierarchical",
                "trec-6/hierarchical-glm",
                "trec-6/hierarchical-redacted",
                "trec-6/rules",
                "trec-6/rules-online",
                "trec-6/hierarchical-nemotron",
            },
            96,
            set(range(42, 54)),
        ),
        (
            "olid",
            {
                "olid/no-hyperpriors",
                "olid/heuristic",
                "olid/hierarchical",
                "olid/hierarchical-glm",
                "olid/hierarchical-redacted",
                "olid/rules",
                "olid/rules-online",
                "olid/hierarchical-nemotron",
            },
            96,
            set(range(42, 54)),
        ),
        (
            "twenty-newsgroups",
            {
                "twenty-newsgroups/no-hyperpriors",
                "twenty-newsgroups/heuristic",
                "twenty-newsgroups/hierarchical",
                "twenty-newsgroups/hierarchical-glm",
                "twenty-newsgroups/hierarchical-redacted",
                "twenty-newsgroups/rules",
                "twenty-newsgroups/rules-online",
                "twenty-newsgroups/hierarchical-nemotron",
            },
            96,
            set(range(42, 54)),
        ),
    ],
)
def test_plan_experiment_suite_local_dataset_families_expand_all_seeded_tasks(
    tmp_path: Path,
    selector: str,
    expected_leaves: set[str],
    expected_task_count: int,
    expected_seeds: set[int],
) -> None:
    tasks = plan_experiment_suite(
        selector,
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert len(tasks) == expected_task_count
    assert {task.selector_leaf for task in tasks} == expected_leaves
    assert {task.seed for task in tasks} == expected_seeds


def test_plan_sst2_hierarchical_20b_resolves_seed_paired_llm_tasks(
    tmp_path: Path,
) -> None:
    tasks = plan_experiment_suite(
        "sst2/hierarchical-20b",
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert {task.seed for task in tasks} == set(range(42, 60))
    assert {task.example_name for task in tasks} == {
        "sst2_experiment_hyperpriors_hierarchical_20b"
    }
    assert {task.profile_name for task in tasks} == {"benchmark-30m"}
    assert {task.required_env for task in tasks} == {
        ("FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B")
    }


@pytest.mark.parametrize(
    ("selector", "expected_profile"),
    [
        ("trec-6", "benchmark-15m"),
        ("olid", "benchmark-15m"),
        ("twenty-newsgroups", "benchmark-30m"),
    ],
)
def test_new_local_dataset_families_use_expected_profile_split(
    tmp_path: Path,
    selector: str,
    expected_profile: str,
) -> None:
    tasks = plan_experiment_suite(
        selector,
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert {
        task.profile_name
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    } == {expected_profile}
    assert {
        task.profile_name for task in tasks if task.approach in {"hierarchical"}
    } == {expected_profile}
    assert all(
        task.required_env == ()
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    )
    assert all(
        task.required_env == ("FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B")
        for task in tasks
        if task.approach in {"hierarchical"}
    )


@pytest.mark.parametrize(
    "selector",
    ["cnn-dailymail", "e2e-nlg"],
)
def test_plan_text_generation_finetune_suites_expand_seeded_tasks(
    tmp_path: Path,
    selector: str,
) -> None:
    tasks = plan_experiment_suite(
        selector,
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert len(tasks) == 6
    assert {task.selector_leaf for task in tasks} == {f"{selector}/finetune"}
    assert {task.seed for task in tasks} == set(range(42, 48))
    assert {task.profile_name for task in tasks} == {"text-generation-finetune"}


@pytest.mark.parametrize(
    ("selector", "expected_non_llm_profile", "expected_llm_profile"),
    [
        (
            "imdb-encoder-finetune",
            "text-classification-encoder-finetune",
            "text-classification-encoder-finetune-llm",
        ),
        (
            "sst2-encoder-finetune",
            "text-classification-encoder-finetune",
            "text-classification-encoder-finetune-llm",
        ),
        (
            "ag-news-encoder-finetune",
            "text-classification-encoder-finetune-ag-news",
            "text-classification-encoder-finetune-ag-news-llm",
        ),
        (
            "liar-encoder-finetune",
            "text-classification-encoder-finetune-liar",
            "text-classification-encoder-finetune-liar-llm",
        ),
    ],
)
def test_plan_encoder_finetune_suites_expand_seeded_tasks_with_profile_split(
    tmp_path: Path,
    selector: str,
    expected_non_llm_profile: str,
    expected_llm_profile: str,
) -> None:
    tasks = plan_experiment_suite(
        selector,
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert len(tasks) == 72
    assert {task.seed for task in tasks} == set(range(42, 54))
    assert {task.approach for task in tasks} == {
        "no-hyperpriors",
        "heuristic",
        "hierarchical",
        "hierarchical-glm",
        "hierarchical-nemotron",
        "hierarchical-redacted",
    }
    non_llm_profiles = {
        task.profile_name
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    }
    llm_profiles = {
        task.profile_name
        for task in tasks
        if task.approach
        in {
            "hierarchical",
            "hierarchical-glm",
            "hierarchical-nemotron",
            "hierarchical-redacted",
        }
    }
    assert non_llm_profiles == {expected_non_llm_profile}
    assert llm_profiles == {expected_llm_profile}
    assert all(
        task.required_env == ()
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    )
    assert all(
        task.required_env == ("FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B")
        for task in tasks
        if task.approach in {"hierarchical"}
    )


@pytest.mark.parametrize(
    ("selector", "expected_non_llm_profile", "expected_llm_profile"),
    [
        (
            "imdb-combined",
            "text-classification-combined",
            "text-classification-combined-llm",
        ),
        (
            "sst2-combined",
            "text-classification-combined",
            "text-classification-combined-llm",
        ),
        (
            "ag-news-combined",
            "text-classification-combined-ag-news",
            "text-classification-combined-ag-news-llm",
        ),
        (
            "liar-combined",
            "text-classification-combined-liar",
            "text-classification-combined-liar-llm",
        ),
        (
            "imdb-dilution",
            "text-classification-combined",
            "text-classification-combined-llm",
        ),
        (
            "sst2-dilution",
            "text-classification-combined",
            "text-classification-combined-llm",
        ),
        (
            "ag-news-dilution",
            "text-classification-combined-ag-news",
            "text-classification-combined-ag-news-llm",
        ),
        (
            "liar-dilution",
            "text-classification-combined-liar",
            "text-classification-combined-liar-llm",
        ),
    ],
)
def test_plan_combined_text_classification_suites_expand_seeded_tasks(
    tmp_path: Path,
    selector: str,
    expected_non_llm_profile: str,
    expected_llm_profile: str,
) -> None:
    tasks = plan_experiment_suite(
        selector,
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    family_suffix = selector.split("-")[-1]  # "combined" or "dilution"
    # Dilution suites use a 6-seed cohort (42..47) and four approaches
    # (no-hyperpriors, heuristic, hierarchical, hierarchical-nemotron). Combined
    # suites use 12 seeds and six approaches: the dilution four plus
    # `hierarchical-glm` and `hierarchical-redacted`. Neither family includes the
    # flat `llm` arm.
    if family_suffix == "dilution":
        expected_seed_range = set(range(42, 48))
        expected_approaches = {
            "no-hyperpriors",
            "heuristic",
            "hierarchical",
            "hierarchical-nemotron",
        }
        expected_task_count = 24
    else:
        expected_seed_range = set(range(42, 54))
        expected_approaches = {
            "no-hyperpriors",
            "heuristic",
            "hierarchical",
            "hierarchical-glm",
            "hierarchical-nemotron",
            "hierarchical-redacted",
        }
        expected_task_count = 72
    assert len(tasks) == expected_task_count
    assert {task.seed for task in tasks} == expected_seed_range
    assert {task.selector_leaf for task in tasks} == {
        f"{selector}/{approach}" for approach in expected_approaches
    }
    assert {
        task.profile_name
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    } == {expected_non_llm_profile}
    llm_approaches = expected_approaches & {
        "hierarchical",
        "hierarchical-glm",
        "hierarchical-nemotron",
        "hierarchical-redacted",
    }
    if llm_approaches:
        assert {
            task.profile_name for task in tasks if task.approach in llm_approaches
        } == {expected_llm_profile}
    assert all(
        task.example_name.endswith(f"{family_suffix}_experiment_no_hyperpriors")
        for task in tasks
        if task.approach == "no-hyperpriors"
    )
    assert all(
        task.required_env == ()
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    )
    assert all(
        task.required_env == ("FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B")
        for task in tasks
        if task.approach in llm_approaches
    )


@pytest.mark.parametrize("selector", ["xsum", "squad-v2"])
def test_plan_canonical_generation_suites_expand_seeded_tasks_with_profile_split(
    tmp_path: Path,
    selector: str,
) -> None:
    tasks = plan_experiment_suite(
        selector,
        ignore_seeds=frozenset(),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert len(tasks) == 32
    assert {task.seed for task in tasks} == set(range(42, 50))
    assert {task.approach for task in tasks} == {
        "no-hyperpriors",
        "heuristic",
        "hierarchical",
        "hierarchical-nemotron",
    }
    assert {
        task.profile_name
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    } == {"text-generation-finetune"}
    assert {
        task.profile_name
        for task in tasks
        if task.approach in {"hierarchical", "hierarchical-nemotron"}
    } == {"text-generation-finetune-llm"}
    assert all(
        task.required_env == ()
        for task in tasks
        if task.approach in {"no-hyperpriors", "heuristic"}
    )
    assert all(
        task.required_env == ("FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B")
        for task in tasks
        if task.approach in {"hierarchical", "hierarchical-nemotron"}
    )


def test_plan_experiment_suite_family_selector_respects_ignore_seeds(
    tmp_path: Path,
) -> None:
    tasks = plan_experiment_suite(
        "imdb/heuristic",
        ignore_seeds=frozenset({43, 44}),
        project_root=tmp_path,
        replace_existing=False,
    )

    assert [task.seed for task in tasks] == [42, 45, 46, 47, 48, 49, 50, 51, 52, 53]
    assert all(task.selector_leaf == "imdb/heuristic" for task in tasks)


def test_plan_experiment_suite_rejects_unknown_selector(tmp_path: Path) -> None:
    with pytest.raises(ExperimentSuiteValidationError, match="Unknown selector"):
        plan_experiment_suite(
            "imdb/unknown",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )


def test_plan_experiment_suite_rejects_unsupported_ignore_seed(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ExperimentSuiteValidationError, match="Unsupported ignored seed"
    ):
        plan_experiment_suite(
            "imdb",
            ignore_seeds=frozenset({99}),
            project_root=tmp_path,
            replace_existing=False,
        )


def test_plan_experiment_suite_rejects_empty_filtered_task_set(tmp_path: Path) -> None:
    with pytest.raises(
        ExperimentSuiteValidationError,
        match="No experiment tasks remain after applying --ignore-seeds",
    ):
        plan_experiment_suite(
            "imdb/hierarchical",
            ignore_seeds=frozenset(set(range(42, 54))),
            project_root=tmp_path,
            replace_existing=False,
        )


def test_plan_experiment_suite_rejects_existing_run_root_without_replace(
    tmp_path: Path,
) -> None:
    existing = tmp_path / ".hypergoal" / "runs" / "imdb" / "heuristic" / "seed-42"
    existing.mkdir(parents=True)

    with pytest.raises(ExperimentSuiteValidationError, match="Run root already exists"):
        plan_experiment_suite(
            "imdb/heuristic",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )


def test_plan_experiment_suite_rejects_unknown_registered_example(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suites_root = tmp_path / "fake_suites"
    (suites_root / "suites").mkdir(parents=True)
    (suites_root / "suites" / "custom.toml").write_text(
        "\n".join(
            [
                'schema_version = "v1"',
                "",
                "[suite]",
                'name = "custom"',
                "seeds = [42]",
                "",
                "[approaches.bad]",
                'example = "does_not_exist"',
                'profile = "default"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    catalog._load_suite_definition.cache_clear()
    monkeypatch.setattr(catalog, "files", lambda _package: suites_root)

    with pytest.raises(
        ExperimentSuiteValidationError,
        match="references unknown example 'does_not_exist'",
    ):
        plan_experiment_suite(
            "custom",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )

    catalog._load_suite_definition.cache_clear()


def test_plan_experiment_suite_rejects_empty_required_env_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suites_root = tmp_path / "fake_suites"
    (suites_root / "suites").mkdir(parents=True)
    (suites_root / "suites" / "custom.toml").write_text(
        "\n".join(
            [
                'schema_version = "v1"',
                "",
                "[suite]",
                'name = "custom"',
                "seeds = [42]",
                "",
                "[approaches.llm]",
                'example = "imdb_experiment_hyperpriors_llm"',
                'profile = "benchmark-15m"',
                "required_env = []",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    catalog._load_suite_definition.cache_clear()
    monkeypatch.setattr(catalog, "files", lambda _package: suites_root)

    with pytest.raises(
        ExperimentSuiteValidationError,
        match="required_env",
    ):
        plan_experiment_suite(
            "custom",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )

    catalog._load_suite_definition.cache_clear()
