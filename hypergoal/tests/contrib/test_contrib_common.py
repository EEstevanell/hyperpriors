from pathlib import Path

from hypergoal.contrib_common.codegen import build_regeneration_commands
from hypergoal.contrib_common.deps import default_torch_index_url
from hypergoal.contrib_common.paths import generated_file_path


def test_build_regeneration_commands_for_all() -> None:
    commands = build_regeneration_commands(
        contrib="all",
        python_exe="python",
        repo_root=Path("/repo"),
        check=True,
        sklearn_discover=True,
        sklearn_max_wrappers=None,
        nltk_discover=True,
        nltk_max_wrappers=None,
    )

    assert len(commands) == 3
    assert commands[0][:2] == ["python", "/repo/hypergoal_sklearn/build.py"]
    assert "--check" in commands[0]
    assert "--discover" in commands[0]
    assert "--max-wrappers" not in commands[0]
    assert commands[1][:2] == ["python", "/repo/hypergoal_transformers/build.py"]
    assert commands[2][:2] == ["python", "/repo/hypergoal_nltk/build.py"]
    assert "--discover" in commands[2]


def test_build_regeneration_commands_for_sklearn_curated_only() -> None:
    commands = build_regeneration_commands(
        contrib="sklearn",
        python_exe="python",
        repo_root=Path("/repo"),
        check=False,
        sklearn_discover=False,
        sklearn_max_wrappers=12,
        nltk_discover=True,
        nltk_max_wrappers=None,
    )

    assert len(commands) == 1
    assert commands[0] == [
        "python",
        "/repo/hypergoal_sklearn/build.py",
        "--curated-only",
    ]


def test_build_regeneration_commands_for_nltk_curated_only() -> None:
    commands = build_regeneration_commands(
        contrib="nltk",
        python_exe="python",
        repo_root=Path("/repo"),
        check=True,
        sklearn_discover=True,
        sklearn_max_wrappers=None,
        nltk_discover=False,
        nltk_max_wrappers=32,
    )

    assert commands == [
        [
            "python",
            "/repo/hypergoal_nltk/build.py",
            "--check",
            "--curated-only",
        ]
    ]


def test_generated_file_path_resolves_target() -> None:
    target = generated_file_path("/repo/hypergoal_sklearn/_builder.py")
    assert target == Path("/repo/hypergoal_sklearn/_generated.py")


def test_default_torch_index_url_mapping() -> None:
    assert default_torch_index_url("cpu") == "https://download.pytorch.org/whl/cpu"
    assert default_torch_index_url("cuda") == "https://download.pytorch.org/whl/cu124"
    assert default_torch_index_url("mps") is None
