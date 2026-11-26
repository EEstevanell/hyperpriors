from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import pytest

import hypergoal.cli.examples as examples_cli
from hypergoal.cli.common import RUNTIME_ERROR
from hypergoal.cli.main import main
from hypergoal.config.store import initialize_config_file, set_config_value
from hypergoal.examples.registry import list_example_specs
from hypergoal.examples.run_cli import (
    ENV_ENFORCE_SAFE_DELETE,
    ENV_REPLACE_EXISTING,
    ENV_RUN_ROOT_OVERRIDE,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsContextBudgetExceededError,
)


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


def test_examples_list_json_is_deterministic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["examples", "list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out.strip())

    assert payload["schema_version"] == "v1"
    names = [item["name"] for item in payload["items"]]
    assert names == sorted(names)
    assert len(names) == len(list_example_specs())
    assert "sst2_experiment_no_hyperpriors" in names
    assert "sst2_experiment_hyperpriors_heuristic" in names
    assert "sst2_experiment_hyperpriors_llm" in names
    assert "sst2_experiment_hyperpriors_hierarchical" in names
    assert "sst2_experiment_hyperpriors_hierarchical_redacted" in names
    assert "sst2_experiment_hyperpriors_hierarchical_20b" in names
    assert "ag_news_experiment_no_hyperpriors" in names
    assert "ag_news_experiment_hyperpriors_heuristic" in names
    assert "ag_news_experiment_hyperpriors_llm" in names
    assert "ag_news_experiment_hyperpriors_hierarchical" in names
    assert "ag_news_experiment_hyperpriors_hierarchical_redacted" in names
    assert "liar_experiment_no_hyperpriors" in names
    assert "liar_experiment_hyperpriors_heuristic" in names
    assert "liar_experiment_hyperpriors_llm" in names
    assert "liar_experiment_hyperpriors_hierarchical" in names
    assert "liar_experiment_hyperpriors_hierarchical_redacted" in names
    assert "imdb_encoder_finetune_experiment_no_hyperpriors" in names
    assert "sst2_encoder_finetune_experiment_hyperpriors_heuristic" in names
    assert "ag_news_encoder_finetune_experiment_hyperpriors_llm" in names
    assert "liar_encoder_finetune_experiment_hyperpriors_hierarchical" in names
    assert "imdb_combined_experiment_no_hyperpriors" in names
    assert "sst2_combined_experiment_hyperpriors_heuristic" in names
    assert "ag_news_combined_experiment_hyperpriors_llm" in names
    assert "liar_combined_experiment_hyperpriors_hierarchical" in names
    assert "olid_experiment_hyperpriors_hierarchical_redacted" in names
    assert "trec6_experiment_hyperpriors_hierarchical_redacted" in names
    assert "twenty_newsgroups_experiment_hyperpriors_hierarchical_redacted" in names
    assert (
        "ag_news_encoder_finetune_experiment_hyperpriors_hierarchical_redacted" in names
    )
    assert "imdb_encoder_finetune_experiment_hyperpriors_hierarchical_redacted" in names
    assert "liar_encoder_finetune_experiment_hyperpriors_hierarchical_redacted" in names
    assert "sst2_encoder_finetune_experiment_hyperpriors_hierarchical_redacted" in names
    assert "ag_news_combined_experiment_hyperpriors_hierarchical_redacted" in names
    assert "imdb_combined_experiment_hyperpriors_hierarchical_redacted" in names
    assert "liar_combined_experiment_hyperpriors_hierarchical_redacted" in names
    assert "sst2_combined_experiment_hyperpriors_hierarchical_redacted" in names
    assert "imdb_dilution_experiment_no_hyperpriors" in names
    assert "sst2_dilution_experiment_hyperpriors_heuristic" in names
    assert "liar_dilution_experiment_hyperpriors_hierarchical" in names
    # LLM approach is intentionally excluded from the dilution suites.
    assert "ag_news_dilution_experiment_hyperpriors_llm" not in names
    assert "imdb_dilution_experiment_hyperpriors_llm" not in names
    assert "sst2_dilution_experiment_hyperpriors_llm" not in names
    assert "liar_dilution_experiment_hyperpriors_llm" not in names
    assert "imdb_experiment_no_hyperpriors" in names
    assert "imdb_experiment_hyperpriors_heuristic" in names
    assert "imdb_experiment_hyperpriors_llm" in names
    assert "imdb_experiment_hyperpriors_hierarchical" in names
    assert "imdb_experiment_hyperpriors_hierarchical_redacted" in names
    assert "imdb_experiment_hyperpriors_hierarchical_no_verdicts" in names
    assert "imdb_experiment_hyperpriors_hierarchical_no_params" in names
    assert "imdb_experiment_hyperpriors_hierarchical_no_memory" in names
    assert "xsum_experiment_no_hyperpriors" in names
    assert "xsum_experiment_hyperpriors_heuristic" in names
    assert "xsum_experiment_hyperpriors_llm" in names
    assert "xsum_experiment_hyperpriors_hierarchical" in names
    assert "squad_v2_experiment_no_hyperpriors" in names
    assert "squad_v2_experiment_hyperpriors_heuristic" in names
    assert "squad_v2_experiment_hyperpriors_llm" in names
    assert "squad_v2_experiment_hyperpriors_hierarchical" in names
    assert "xsum_experiment_finetune" not in names
    assert "squad_v2_experiment_finetune" not in names


def test_examples_info_json_contains_install_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "examples",
                "info",
                "imdb_search_sklearn_nltk",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert payload["schema_version"] == "v1"
    assert item["name"] == "imdb_search_sklearn_nltk"
    assert item["supports_args_passthrough"] is True
    assert "install_hints" in item
    assert item["install_hints"]


def test_examples_info_imdb_experiment_llm_contains_runtime_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["examples", "info", "imdb_experiment_hyperpriors_llm", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert item["name"] == "imdb_experiment_hyperpriors_llm"
    assert "openai" in item["requires"]
    assert any("hypergoal[llm]" in hint for hint in item["install_hints"])


def test_examples_info_imdb_experiment_hierarchical_contains_runtime_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(["examples", "info", "imdb_experiment_hyperpriors_hierarchical", "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert item["name"] == "imdb_experiment_hyperpriors_hierarchical"
    assert "openai" in item["requires"]
    assert any("hypergoal[llm]" in hint for hint in item["install_hints"])


def test_examples_info_squad_generation_hierarchical_contains_runtime_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "examples",
                "info",
                "squad_v2_experiment_hyperpriors_hierarchical",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert item["name"] == "squad_v2_experiment_hyperpriors_hierarchical"
    assert "openai" in item["requires"]
    assert any("hypergoal[llm]" in hint for hint in item["install_hints"])


def test_examples_info_encoder_finetune_llm_contains_transformers_runtime_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "examples",
                "info",
                "imdb_encoder_finetune_experiment_hyperpriors_llm",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert item["name"] == "imdb_encoder_finetune_experiment_hyperpriors_llm"
    assert "hypergoal_transformers" in item["requires"]
    assert "openai" in item["requires"]
    assert any(
        "hypergoal_transformers[finetune]" in hint for hint in item["install_hints"]
    )


def test_examples_info_combined_llm_contains_all_runtime_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "examples",
                "info",
                "imdb_combined_experiment_hyperpriors_llm",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert item["name"] == "imdb_combined_experiment_hyperpriors_llm"
    assert "hypergoal_sklearn" in item["requires"]
    assert "hypergoal_nltk" in item["requires"]
    assert "hypergoal_transformers" in item["requires"]
    assert "datasets" in item["requires"]
    assert "openai" in item["requires"]
    assert any("hypergoal[llm]" in hint for hint in item["install_hints"])
    assert any(
        "hypergoal_transformers[finetune]" in hint for hint in item["install_hints"]
    )


def test_examples_info_dilution_hierarchical_contains_all_runtime_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Hierarchical is the dilution variant that needs the LLM runtime
    dependencies: it builds prompt context via the LLM backend even though the
    suite-level LLM-only approach is omitted."""

    assert (
        main(
            [
                "examples",
                "info",
                "imdb_dilution_experiment_hyperpriors_hierarchical",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    item = payload["item"]
    assert item["name"] == "imdb_dilution_experiment_hyperpriors_hierarchical"
    assert "hypergoal_sklearn" in item["requires"]
    assert "hypergoal_nltk" in item["requires"]
    assert "hypergoal_transformers" in item["requires"]
    assert "datasets" in item["requires"]
    assert "openai" in item["requires"]
    assert any("hypergoal[llm]" in hint for hint in item["install_hints"])
    assert any(
        "hypergoal_transformers[finetune]" in hint for hint in item["install_hints"]
    )


def test_examples_info_unknown_example_returns_validation_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["examples", "info", "unknown-example"]) == 10
    captured = capsys.readouterr()
    assert "Unknown example" in captured.err


def test_examples_run_json_requires_dry_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["examples", "run", "imdb_search_sklearn_nltk", "--json"]) == 10
    captured = capsys.readouterr()
    assert "--json" in captured.err
    assert "--dry-run" in captured.err


def test_examples_run_dry_run_json_uses_run_root_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    explicit_root = tmp_path / "explicit-root"

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--run-id",
                "demo-run",
                "--output-dir",
                "out",
                "--run-root",
                str(explicit_root),
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())

    assert payload["schema_version"] == "v1"
    assert payload["run_id"] == "demo-run"
    assert payload["run_root"] == str(explicit_root.resolve(strict=False))
    assert payload["example"]["name"] == "imdb_search_sklearn_nltk"
    assert isinstance(payload["config"]["values"], dict)
    assert isinstance(payload["config"]["origins"], dict)


def test_examples_run_dry_run_does_not_invoke_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _fail(*, spec: object, argv: Sequence[str]) -> int:
        _ = spec, argv
        raise AssertionError("entrypoint should not be invoked for --dry-run")

    monkeypatch.setattr(examples_cli, "_invoke_example_entry", _fail)
    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--dry-run",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "run_root:" in out


def test_examples_run_missing_dependency_returns_11(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        examples_cli, "_missing_requirements", lambda requirements: ["missing_pkg"]
    )
    assert main(["examples", "run", "imdb_search_sklearn_nltk"]) == 11
    captured = capsys.readouterr()
    assert "missing_pkg" in captured.err
    assert "Install hints" in captured.err


def test_examples_run_existing_root_requires_replace_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    run_root = tmp_path / "runs" / "existing-run"
    run_root.mkdir(parents=True)

    monkeypatch.setattr(examples_cli, "_missing_requirements", lambda _: [])

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--run-id",
                "existing-run",
                "--run-root",
                str(run_root),
            ]
        )
        == 10
    )
    captured = capsys.readouterr()
    assert "--replace-existing" in captured.err


def test_examples_run_replace_existing_sets_env_and_forwards_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    run_root = tmp_path / "runs" / "cli-run"
    run_root.mkdir(parents=True)
    (run_root / "stale.txt").write_text("stale", encoding="utf-8")

    monkeypatch.setattr(examples_cli, "_missing_requirements", lambda _: [])

    captured_call: dict[str, object] = {}

    def _fake_invoke(*, spec: object, argv: Sequence[str]) -> int:
        _ = spec
        captured_call["argv"] = list(argv)
        captured_call["env_run_root"] = os.environ.get(ENV_RUN_ROOT_OVERRIDE)
        captured_call["env_replace"] = os.environ.get(ENV_REPLACE_EXISTING)
        captured_call["env_safe_delete"] = os.environ.get(ENV_ENFORCE_SAFE_DELETE)
        meta_dir = Path(str(captured_call["env_run_root"])) / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "run_config.json").write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(examples_cli, "_invoke_example_entry", _fake_invoke)

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--run-id",
                "cli-run",
                "--run-root",
                str(run_root),
                "--replace-existing",
                "--",
                "--example-flag",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert captured_call["argv"] == ["--run-id", "cli-run", "--example-flag"]
    assert captured_call["env_run_root"] == str(run_root.resolve(strict=False))
    assert captured_call["env_replace"] == "1"
    assert captured_call["env_safe_delete"] == "1"


def test_examples_run_rejects_reserved_passthrough_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--",
                "--run-id",
                "bad",
            ]
        )
        == 10
    )
    captured = capsys.readouterr()
    assert "reserved" in captured.err


def test_examples_run_help_passthrough_keeps_example_defined_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_if_called(requirements: Sequence[str]) -> list[str]:
        _ = requirements
        raise AssertionError("missing-dependency checks should not run for --help")

    monkeypatch.setattr(examples_cli, "_missing_requirements", _raise_if_called)
    monkeypatch.setattr(examples_cli, "_invoke_example_entry", lambda spec, argv: 0)

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--",
                "--help",
            ]
        )
        == 0
    )
    capsys.readouterr()


def test_examples_run_missing_name_returns_validation_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["examples", "run", "--dry-run"]) == 10
    captured = capsys.readouterr()
    assert "Missing example name" in captured.err


def test_examples_run_replace_existing_rejects_dangerous_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)

    monkeypatch.setattr(examples_cli, "_missing_requirements", lambda _: [])

    def _fail_invoke(*, spec: object, argv: Sequence[str]) -> int:
        _ = spec, argv
        raise AssertionError("entrypoint should not be invoked for unsafe overwrite")

    monkeypatch.setattr(examples_cli, "_invoke_example_entry", _fail_invoke)

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--run-id",
                "cli-run",
                "--run-root",
                str(project_root),
                "--replace-existing",
            ]
        )
        == 10
    )
    captured = capsys.readouterr()
    assert "dangerous run_root target" in captured.err


def test_examples_run_dry_run_json_does_not_leak_secret_env_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    config_path = project_root / ".hypergoal" / "config.json"

    initialize_config_file(config_path)
    set_config_value(
        path=config_path,
        key="llm.api_key_envs",
        value=["API_KEY"],
    )

    secret_value = "supersecret"
    monkeypatch.setenv("API_KEY", secret_value)

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert secret_value not in captured.out

    payload = json.loads(captured.out.strip())
    assert payload["schema_version"] == "v1"
    assert payload["config"]["values"]["llm.api_key_envs"] == ["API_KEY"]


def test_examples_run_context_budget_failure_prints_full_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    run_root = tmp_path / "runs" / "budget-run"

    monkeypatch.setattr(examples_cli, "_missing_requirements", lambda _: [])

    budget_error = HyperpriorsContextBudgetExceededError(
        "Prompt size exceeds configured or endpoint context budget.",
        details={
            "prompt_chars": 120_000,
            "effective_max_prompt_chars": 96_000,
            "stage": "analysis",
            "generation": 3,
            "system_prompt_full_path": "llm_system_prompt.analysis.full.txt",
            "user_prompt_full_path": "llm_user_prompt.analysis.full.txt",
            "system_prompt_full": "SYSTEM-PROMPT-FULL",
            "user_prompt_full": "USER-PROMPT-FULL",
        },
    )

    def _raise_context_budget(*, spec: object, argv: Sequence[str]) -> int:
        _ = spec, argv
        raise budget_error

    monkeypatch.setattr(examples_cli, "_invoke_example_entry", _raise_context_budget)

    assert (
        main(
            [
                "examples",
                "run",
                "imdb_search_sklearn_nltk_single_chunk_llm",
                "--run-id",
                "budget-run",
                "--run-root",
                str(run_root),
            ]
        )
        == RUNTIME_ERROR
    )
    captured = capsys.readouterr()
    assert "Context budget diagnostics:" in captured.err
    assert "stage='analysis'" in captured.err
    assert "generation=3" in captured.err
    assert "llm_system_prompt.analysis.full.txt" in captured.err
    assert "llm_user_prompt.analysis.full.txt" in captured.err
    assert "Full system prompt follows:" in captured.err
    assert "SYSTEM-PROMPT-FULL" in captured.err
    assert "Full user prompt follows:" in captured.err
    assert "USER-PROMPT-FULL" in captured.err
