from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")
    datasets_stub.Dataset = type("Dataset", (), {})
    datasets_stub.DatasetDict = dict
    datasets_stub.load_dataset = lambda *args, **kwargs: None
    sys.modules["datasets"] = datasets_stub

import hypergoal.cli.experiments as experiments_cli
from hypergoal.cli.main import main
from hypergoal.experiments.catalog import ExperimentSuiteTask
from hypergoal.examples.official_test_recovery import RecoveryPlan, RecoveryTask
from hypergoal.slurm.models import ResolvedSlurmSettings, SlurmSettings
from hypergoal.slurm.submit_ops import PreparedSlurmSubmit, SlurmSubmitResult


def _prepare_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='x'\n", encoding="utf-8"
    )
    monkeypatch.chdir(project_root)
    return project_root


def _task(
    project_root: Path, *, selector: str, approach: str, seed: int
) -> ExperimentSuiteTask:
    run_root = project_root / ".hypergoal" / "runs" / "imdb" / approach / f"seed-{seed}"
    slurm_run_dir = (
        project_root
        / ".hypergoal"
        / "runs"
        / "slurm"
        / "imdb"
        / approach
        / f"seed-{seed}"
    )
    example_name = {
        "no-hyperpriors": "imdb_experiment_no_hyperpriors",
        "heuristic": "imdb_experiment_hyperpriors_heuristic",
        "llm": "imdb_experiment_hyperpriors_llm",
        "hierarchical": "imdb_experiment_hyperpriors_hierarchical",
    }[approach]
    profile_name = "benchmark-15m"
    required_env = (
        ("FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B")
        if approach in {"llm", "hierarchical"}
        else ()
    )
    logical_run_id = f"imdb-{approach}-seed-{seed}"

    return ExperimentSuiteTask(
        selector_leaf=selector,
        suite="imdb",
        approach=approach,
        seed=seed,
        example_name=example_name,
        profile_name=profile_name,
        required_env=required_env,
        logical_run_id=logical_run_id,
        example_run_root=run_root,
        slurm_run_dir=slurm_run_dir,
        slurm_stdout_path=slurm_run_dir / "logs" / "%j.out",
        slurm_stderr_path=slurm_run_dir / "logs" / "%j.err",
        payload_command=(
            "hypergoal",
            "examples",
            "run",
            example_name,
            "--run-id",
            logical_run_id,
            "--run-root",
            str(run_root),
            "--",
            "--seed",
            str(seed),
        ),
    )


def _recovery_task(
    project_root: Path,
    *,
    selector: str,
    approach: str,
    seed: int,
    suite: str = "imdb",
    profile_name: str = "recovery-60m",
    example_name: str | None = None,
) -> RecoveryTask:
    logical_run_id = f"{suite}-{approach}-seed-{seed}"
    run_root = project_root / ".hypergoal" / "runs" / logical_run_id
    manifest_path = run_root / "official_test_recovery_manifest.json"
    slurm_run_dir = (
        project_root
        / ".hypergoal"
        / "runs"
        / "slurm"
        / suite
        / approach
        / f"seed-{seed}"
        / "recover-official-test"
    )
    return RecoveryTask(
        selector_leaf=selector,
        suite=suite,
        approach=approach,
        seed=seed,
        logical_run_id=logical_run_id,
        example_name=example_name
        or _recovery_example_name(suite=suite, approach=approach),
        run_root=run_root,
        manifest_path=manifest_path,
        slurm_run_dir=slurm_run_dir,
        slurm_stdout_path=slurm_run_dir / "logs" / "%j.out",
        slurm_stderr_path=slurm_run_dir / "logs" / "%j.err",
        profile_name=profile_name,
        payload_command=(
            "python3",
            "-m",
            "hypergoal.examples.official_test_recovery",
            str(manifest_path),
        ),
        recovery_kind="non_llm_completed_search",
    )


def _recovery_example_name(*, suite: str, approach: str) -> str:
    return {
        ("imdb", "no-hyperpriors"): "imdb_experiment_no_hyperpriors",
        ("imdb", "heuristic"): "imdb_experiment_hyperpriors_heuristic",
        ("imdb", "hierarchical"): "imdb_experiment_hyperpriors_hierarchical",
        ("sst2", "heuristic"): "sst2_experiment_hyperpriors_heuristic",
        ("sst2", "no-hyperpriors"): "sst2_experiment_no_hyperpriors",
        ("ag-news", "heuristic"): "ag_news_experiment_hyperpriors_heuristic",
        ("liar", "heuristic"): "liar_experiment_hyperpriors_heuristic",
        (
            "imdb-encoder-finetune",
            "heuristic",
        ): "imdb_encoder_finetune_experiment_hyperpriors_heuristic",
        (
            "imdb-encoder-finetune",
            "no-hyperpriors",
        ): "imdb_encoder_finetune_experiment_no_hyperpriors",
        (
            "liar-encoder-finetune",
            "heuristic",
        ): "liar_encoder_finetune_experiment_hyperpriors_heuristic",
    }[(suite, approach)]


def test_experiments_run_slurm_dry_run_json_reports_expanded_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    tasks = [
        _task(project_root, selector="imdb/heuristic", approach="heuristic", seed=42),
        _task(project_root, selector="imdb/heuristic", approach="heuristic", seed=43),
    ]
    monkeypatch.setattr(
        experiments_cli, "plan_experiment_suite", lambda *args, **kwargs: tasks
    )
    monkeypatch.setattr(
        experiments_cli,
        "prepare_slurm_submit",
        lambda _request: (_ for _ in ()).throw(
            AssertionError("dry run must not submit jobs")
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "execute_slurm_submit",
        lambda _prepared: (_ for _ in ()).throw(
            AssertionError("dry run must not submit jobs")
        ),
    )

    assert (
        main(["experiments", "run-slurm", "imdb/heuristic", "--dry-run", "--json"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["selector"] == "imdb/heuristic"
    assert payload["dry_run"] is True
    assert payload["task_count"] == 2
    assert payload["tasks"][0]["seed"] == 42
    assert payload["tasks"][0]["selector_leaf"] == "imdb/heuristic"
    assert payload["tasks"][0]["profile_name"] == "benchmark-15m"
    assert payload["tasks"][0]["required_env"] == []


def test_experiments_recover_official_test_dry_run_json_reports_recoverable_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    tasks = (
        _recovery_task(
            project_root, selector="imdb/heuristic", approach="heuristic", seed=42
        ),
        _recovery_task(
            project_root, selector="imdb/heuristic", approach="heuristic", seed=43
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "plan_official_test_recovery",
        lambda **kwargs: RecoveryPlan(tasks=tasks, excluded=tuple()),
    )

    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "imdb/heuristic",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["targeting_mode"] == "selector"
    assert payload["selector"] == "imdb/heuristic"
    assert payload["run_ids"] == []
    assert payload["dry_run"] is True
    assert payload["task_count"] == 2
    assert payload["tasks"][0]["recovery_kind"] == "non_llm_completed_search"
    assert payload["tasks"][0]["profile_name"] == "recovery-60m"
    assert payload["tasks"][0]["payload_command"][:3] == [
        "python3",
        "-m",
        "hypergoal.examples.official_test_recovery",
    ]


def test_experiments_recover_official_test_dry_run_json_reports_90m_profile_for_sst2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    tasks = (
        _recovery_task(
            project_root,
            selector="sst2/heuristic",
            suite="sst2",
            approach="heuristic",
            seed=42,
            profile_name="recovery-90m",
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "plan_official_test_recovery",
        lambda **kwargs: RecoveryPlan(tasks=tasks, excluded=tuple()),
    )

    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "sst2/heuristic",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["targeting_mode"] == "selector"
    assert payload["selector"] == "sst2/heuristic"
    assert payload["run_ids"] == []
    assert payload["task_count"] == 1
    assert payload["tasks"][0]["profile_name"] == "recovery-90m"


def test_experiments_recover_official_test_rejects_llm_selector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["experiments", "recover-official-test", "imdb/llm"]) == 10
    assert "out of scope for official-test recovery" in capsys.readouterr().err


def test_experiments_recover_official_test_dry_run_json_reports_exact_run_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_id = "imdb-encoder-finetune-heuristic-seed-50"
    tasks = (
        _recovery_task(
            project_root,
            selector="imdb-encoder-finetune/heuristic",
            suite="imdb-encoder-finetune",
            approach="heuristic",
            seed=50,
            profile_name="text-classification-encoder-finetune",
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "plan_official_test_recovery",
        lambda **kwargs: RecoveryPlan(tasks=tasks, excluded=tuple()),
    )

    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "--run-id",
                run_id,
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["targeting_mode"] == "run_ids"
    assert payload["selector"] is None
    assert payload["run_ids"] == [run_id]
    assert payload["task_count"] == 1
    assert payload["tasks"][0]["profile_name"] == "text-classification-encoder-finetune"
    assert payload["tasks"][0]["logical_run_id"] == run_id


def test_experiments_recover_official_test_dry_run_json_reports_hierarchical_exact_run_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_id = "imdb-encoder-finetune-hierarchical-seed-42"
    tasks = (
        _recovery_task(
            project_root,
            selector="imdb-encoder-finetune/hierarchical",
            suite="imdb-encoder-finetune",
            approach="hierarchical",
            seed=42,
            profile_name="text-classification-encoder-finetune-llm",
            example_name="imdb_encoder_finetune_experiment_hyperpriors_hierarchical",
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "plan_official_test_recovery",
        lambda **kwargs: RecoveryPlan(tasks=tasks, excluded=tuple()),
    )

    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "--run-id",
                run_id,
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["targeting_mode"] == "run_ids"
    assert payload["selector"] is None
    assert payload["run_ids"] == [run_id]
    assert payload["task_count"] == 1
    assert (
        payload["tasks"][0]["profile_name"]
        == "text-classification-encoder-finetune-llm"
    )
    assert payload["tasks"][0]["logical_run_id"] == run_id


def test_experiments_recover_official_test_dry_run_json_reports_multiple_exact_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    run_ids = [
        "imdb-encoder-finetune-heuristic-seed-50",
        "liar-encoder-finetune-heuristic-seed-48",
    ]
    tasks = (
        _recovery_task(
            project_root,
            selector="imdb-encoder-finetune/heuristic",
            suite="imdb-encoder-finetune",
            approach="heuristic",
            seed=50,
            profile_name="text-classification-encoder-finetune",
        ),
        _recovery_task(
            project_root,
            selector="liar-encoder-finetune/heuristic",
            suite="liar-encoder-finetune",
            approach="heuristic",
            seed=48,
            profile_name="text-classification-encoder-finetune-liar",
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "plan_official_test_recovery",
        lambda **kwargs: RecoveryPlan(tasks=tasks, excluded=tuple()),
    )

    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "--run-id",
                run_ids[0],
                "--run-id",
                run_ids[1],
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["targeting_mode"] == "run_ids"
    assert payload["run_ids"] == run_ids
    assert payload["task_count"] == 2


def test_experiments_recover_official_test_rejects_selector_and_run_id_together(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "imdb/heuristic",
                "--run-id",
                "imdb-heuristic-seed-42",
            ]
        )
        == 10
    )
    assert (
        "either <selector> or one or more `--run-id` values" in capsys.readouterr().err
    )


def test_experiments_recover_official_test_rejects_missing_targeting_mode(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["experiments", "recover-official-test"]) == 10
    assert (
        "requires either <selector> or at least one `--run-id`"
        in capsys.readouterr().err
    )


def test_experiments_recover_official_test_rejects_duplicate_run_ids(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "--run-id",
                "imdb-heuristic-seed-42",
                "--run-id",
                "imdb-heuristic-seed-42",
            ]
        )
        == 10
    )
    assert "Duplicate `--run-id` value" in capsys.readouterr().err


def test_experiments_recover_official_test_rejects_unknown_exact_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert (
        main(
            [
                "experiments",
                "recover-official-test",
                "--run-id",
                "imdb-encoder-finetune-heuristic-seed-999",
                "--dry-run",
            ]
        )
        == 10
    )
    assert "Unknown logical run id" in capsys.readouterr().err


def test_experiments_recover_official_test_submit_uses_manifest_executor_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    tasks = (
        _recovery_task(
            project_root, selector="imdb/heuristic", approach="heuristic", seed=42
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "plan_official_test_recovery",
        lambda **kwargs: RecoveryPlan(tasks=tasks, excluded=tuple()),
    )

    def _fake_prepare(request: object) -> PreparedSlurmSubmit:
        assert getattr(request, "payload_command") == tasks[0].payload_command
        return PreparedSlurmSubmit(
            request=getattr(experiments_cli, "_build_recovery_submit_request")(
                task=tasks[0],
                profile_dir=project_root / ".hypergoal" / "profiles",
                project_root=project_root,
            ),
            resolved=ResolvedSlurmSettings(
                profile_name="benchmark-15m",
                settings=SlurmSettings(
                    partition="debug",
                    time="00:10:00",
                    memory="8G",
                    gpus=0,
                    cpus_per_task=2,
                    nodes=1,
                    ntasks_per_node=1,
                    conda_executable="/usr/bin/conda",
                    conda_env="hypergoal",
                    conda_prefix=None,
                    output=str(tasks[0].slurm_stdout_path),
                    error=str(tasks[0].slurm_stderr_path),
                ),
                origins={"partition": "profile:default"},
            ),
            sbatch_tokens=["sbatch", tasks[0].logical_run_id],
        )

    monkeypatch.setattr(experiments_cli, "prepare_slurm_submit", _fake_prepare)
    monkeypatch.setattr(
        experiments_cli,
        "execute_slurm_submit",
        lambda prepared: SlurmSubmitResult(
            job_id="job-1",
            manifest_payload={
                "job_id": "job-1",
                "stream_paths": {
                    "out": str(tasks[0].slurm_stdout_path),
                    "err": str(tasks[0].slurm_stderr_path),
                },
            },
        ),
    )

    assert (
        main(["experiments", "recover-official-test", "imdb/heuristic", "--json"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert payload["targeting_mode"] == "selector"
    assert payload["submitted_count"] == 1
    assert payload["run_ids"] == []
    assert payload["tasks"][0]["manifest_path"] == str(tasks[0].manifest_path)
    assert payload["tasks"][0]["profile_name"] == "recovery-60m"
    assert payload["tasks"][0]["payload_command"][:3] == [
        "python3",
        "-m",
        "hypergoal.examples.official_test_recovery",
    ]


@pytest.mark.parametrize(
    ("selector", "task_count"),
    [
        ("imdb", 180),
        ("sst2", 180),
        ("ag-news", 162),
        ("liar", 162),
        ("trec-6", 96),
        ("olid", 96),
        ("twenty-newsgroups", 96),
        ("imdb-encoder-finetune", 72),
        ("sst2-encoder-finetune", 72),
        ("ag-news-encoder-finetune", 72),
        ("liar-encoder-finetune", 72),
        ("imdb-combined", 72),
        ("sst2-combined", 72),
        ("ag-news-combined", 72),
        ("liar-combined", 72),
        ("imdb-dilution", 24),
        ("sst2-dilution", 24),
        ("ag-news-dilution", 24),
        ("liar-dilution", 24),
        ("cnn-dailymail", 6),
        ("e2e-nlg", 6),
        ("xsum", 32),
        ("squad-v2", 32),
    ],
)
def test_experiments_run_slurm_dry_run_reports_real_main_suite_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    selector: str,
    task_count: int,
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["experiments", "run-slurm", selector, "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["selector"] == selector
    assert payload["task_count"] == task_count


@pytest.mark.parametrize(
    ("selector", "non_llm_profile", "llm_profile"),
    [
        (
            "imdb-encoder-finetune",
            "text-classification-encoder-finetune",
            "text-classification-encoder-finetune-llm",
        ),
        (
            "liar-encoder-finetune",
            "text-classification-encoder-finetune-liar",
            "text-classification-encoder-finetune-liar-llm",
        ),
        (
            "imdb-combined",
            "text-classification-combined",
            "text-classification-combined-llm",
        ),
        (
            "liar-combined",
            "text-classification-combined-liar",
            "text-classification-combined-liar-llm",
        ),
        ("xsum", "text-generation-finetune", "text-generation-finetune-llm"),
    ],
)
def test_experiments_run_slurm_dry_run_reports_profile_split_for_canonical_suites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    selector: str,
    non_llm_profile: str,
    llm_profile: str,
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["experiments", "run-slurm", selector, "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    non_llm_profiles = {
        task["profile_name"]
        for task in payload["tasks"]
        if task["approach"] in {"no-hyperpriors", "heuristic"}
    }
    llm_profiles = {
        task["profile_name"]
        for task in payload["tasks"]
        if task["approach"] in {"hierarchical"}
    }
    assert non_llm_profiles == {non_llm_profile}
    assert llm_profiles == {llm_profile}


def test_experiments_run_slurm_real_submit_fans_out_one_job_per_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    tasks = [
        _task(project_root, selector="imdb/heuristic", approach="heuristic", seed=42),
        _task(project_root, selector="imdb/heuristic", approach="heuristic", seed=45),
    ]
    monkeypatch.setattr(
        experiments_cli, "plan_experiment_suite", lambda *args, **kwargs: tasks
    )

    prepared_calls: list[str] = []
    execute_calls: list[str] = []
    call_order: list[str] = []

    def _prepared(task: ExperimentSuiteTask) -> PreparedSlurmSubmit:
        return PreparedSlurmSubmit(
            request=experiments_cli._build_submit_request(
                task=task,
                profile_dir=project_root / ".hypergoal" / "profiles",
                project_root=project_root,
            ),
            resolved=ResolvedSlurmSettings(
                profile_name=task.profile_name,
                settings=SlurmSettings(
                    partition="debug",
                    time="00:10:00",
                    memory="8G",
                    gpus=0,
                    cpus_per_task=2,
                    nodes=1,
                    ntasks_per_node=1,
                    conda_executable="/usr/bin/conda",
                    conda_env="hypergoal",
                    conda_prefix=None,
                    output=str(task.slurm_stdout_path),
                    error=str(task.slurm_stderr_path),
                ),
                origins={"partition": "profile:default"},
            ),
            sbatch_tokens=["sbatch", task.logical_run_id],
        )

    def _fake_prepare(request: object) -> PreparedSlurmSubmit:
        logical_run_id = getattr(request, "run_id")
        prepared_calls.append(logical_run_id)
        call_order.append(f"prepare:{logical_run_id}")
        task = next(item for item in tasks if item.logical_run_id == logical_run_id)
        return _prepared(task)

    def _fake_execute(prepared: PreparedSlurmSubmit) -> SlurmSubmitResult:
        execute_calls.append(prepared.request.run_id)
        call_order.append(f"execute:{prepared.request.run_id}")
        index = len(execute_calls)
        return SlurmSubmitResult(
            job_id=f"job-{index}",
            manifest_payload={
                "job_id": f"job-{index}",
                "seed": next(
                    item.seed
                    for item in tasks
                    if item.logical_run_id == prepared.request.run_id
                ),
                "stream_paths": {
                    "out": str(
                        next(
                            item.slurm_stdout_path
                            for item in tasks
                            if item.logical_run_id == prepared.request.run_id
                        )
                    ),
                    "err": str(
                        next(
                            item.slurm_stderr_path
                            for item in tasks
                            if item.logical_run_id == prepared.request.run_id
                        )
                    ),
                },
            },
        )

    monkeypatch.setattr(experiments_cli, "prepare_slurm_submit", _fake_prepare)
    monkeypatch.setattr(experiments_cli, "execute_slurm_submit", _fake_execute)

    assert main(["experiments", "run-slurm", "imdb/heuristic", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert prepared_calls == [task.logical_run_id for task in tasks]
    assert execute_calls == [task.logical_run_id for task in tasks]
    assert call_order == [
        f"prepare:{tasks[0].logical_run_id}",
        f"prepare:{tasks[1].logical_run_id}",
        f"execute:{tasks[0].logical_run_id}",
        f"execute:{tasks[1].logical_run_id}",
    ]
    assert payload["selector"] == "imdb/heuristic"
    assert payload["submitted_count"] == 2
    assert [item["job_id"] for item in payload["tasks"]] == ["job-1", "job-2"]
    assert payload["tasks"][0]["seed"] == 42
    assert payload["tasks"][1]["seed"] == 45


def test_experiments_run_slurm_rejects_malformed_ignore_seeds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "experiments",
                "run-slurm",
                "imdb",
                "--ignore-seeds=43,not-an-int",
                "--dry-run",
            ]
        )
        == 10
    )
    assert "Malformed --ignore-seeds" in capsys.readouterr().err


def test_experiments_run_slurm_prepare_failure_submits_zero_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    tasks = [
        _task(project_root, selector="imdb/heuristic", approach="heuristic", seed=42),
        _task(project_root, selector="imdb/heuristic", approach="heuristic", seed=45),
    ]
    monkeypatch.setattr(
        experiments_cli, "plan_experiment_suite", lambda *args, **kwargs: tasks
    )

    prepared_calls: list[str] = []
    execute_calls: list[str] = []

    def _fake_prepare(request: object) -> PreparedSlurmSubmit:
        logical_run_id = getattr(request, "run_id")
        prepared_calls.append(logical_run_id)
        if logical_run_id.endswith("seed-45"):
            raise RuntimeError("conda broken")
        return PreparedSlurmSubmit(
            request=getattr(
                experiments_cli,
                "_build_submit_request",
            )(
                task=tasks[0],
                profile_dir=project_root / ".hypergoal" / "profiles",
                project_root=project_root,
            ),
            resolved=ResolvedSlurmSettings(
                profile_name="benchmark-15m",
                settings=SlurmSettings(
                    partition="debug",
                    time="00:10:00",
                    memory="8G",
                    gpus=0,
                    cpus_per_task=2,
                    nodes=1,
                    ntasks_per_node=1,
                    conda_executable="/usr/bin/conda",
                    conda_env="hypergoal",
                    conda_prefix=None,
                ),
                origins={"partition": "profile:default"},
            ),
            sbatch_tokens=["sbatch"],
        )

    monkeypatch.setattr(experiments_cli, "prepare_slurm_submit", _fake_prepare)
    monkeypatch.setattr(
        experiments_cli,
        "execute_slurm_submit",
        lambda _prepared: execute_calls.append("executed"),
    )

    assert main(["experiments", "run-slurm", "imdb/heuristic"]) == 12
    captured = capsys.readouterr()

    assert (
        "Experiment suite preflight failed for imdb-heuristic-seed-45" in captured.err
    )
    assert prepared_calls == [task.logical_run_id for task in tasks]
    assert execute_calls == []
    for task in tasks:
        assert not (task.slurm_run_dir / "submission.json").exists()
        assert not (task.slurm_run_dir / "events.jsonl").exists()


def test_build_submit_request_forwards_required_env_as_cli_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    task = _task(project_root, selector="imdb/llm", approach="llm", seed=42)

    request = experiments_cli._build_submit_request(
        task=task,
        profile_dir=project_root / ".hypergoal" / "profiles",
        project_root=project_root,
    )

    assert request.profile_name == "benchmark-15m"
    assert request.cli_overrides == {
        "required_env": ["FIREWORKS_API_KEY_A", "FIREWORKS_API_KEY_B"]
    }


def test_experiments_run_slurm_rejects_unknown_example_before_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(
        experiments_cli,
        "plan_experiment_suite",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            experiments_cli.ExperimentSuiteValidationError(
                "Suite definition 'custom' references unknown example 'missing_example'"
            )
        ),
    )
    monkeypatch.setattr(
        experiments_cli,
        "prepare_slurm_submit",
        lambda _request: (_ for _ in ()).throw(
            AssertionError("unknown examples must fail before preflight")
        ),
    )

    assert main(["experiments", "run-slurm", "custom"]) == 10
    assert "references unknown example 'missing_example'" in capsys.readouterr().err
