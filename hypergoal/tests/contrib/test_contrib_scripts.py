from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_install_contrib_dry_run_for_transformers_cpu() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/install_contrib.py",
            "--contrib",
            "transformers",
            "--manager",
            "pip",
            "--backend",
            "cpu",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Selected dependency manager: pip" in result.stdout
    assert "Selected transformers backend: cpu" in result.stdout
    assert "hypergoal_transformers" in result.stdout


def test_install_contrib_dry_run_for_nltk() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/install_contrib.py",
            "--contrib",
            "nltk",
            "--manager",
            "pip",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Selected dependency manager: pip" in result.stdout
    assert "nltk>=3.8" in result.stdout
    assert "hypergoal_nltk" in result.stdout


def test_install_contrib_dry_run_for_sklearn() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/install_contrib.py",
            "--contrib",
            "sklearn",
            "--manager",
            "pip",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Selected dependency manager: pip" in result.stdout
    assert "scikit-learn>=1.7,<1.8" in result.stdout
    assert "hypergoal_sklearn" in result.stdout


def test_install_contrib_dry_run_conda_manager_uses_conda_runtime_deps() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/install_contrib.py",
            "--contrib",
            "transformers",
            "--manager",
            "conda",
            "--backend",
            "cpu",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Selected dependency manager: conda" in result.stdout
    assert "conda install -y -c conda-forge pytorch transformers" in result.stdout
    assert "--no-deps" in result.stdout


@pytest.mark.parametrize(
    ("profile_path", "expected_dependency"),
    [
        ("environment.contrib.sklearn.yml", "scikit-learn>=1.7,<1.8"),
        ("environment.contrib.transformers.yml", "transformers>=4.39"),
        ("environment.contrib.nltk.yml", "nltk>=3.8"),
    ],
)
def test_contrib_conda_profiles_exist_and_declare_runtime_deps(
    profile_path: str, expected_dependency: str
) -> None:
    text = (REPO_ROOT / profile_path).read_text(encoding="utf-8")
    assert "name: hypergoal" in text
    assert expected_dependency in text


@pytest.mark.parametrize(
    ("profile_path", "requires_bitsandbytes", "expected_local_install"),
    [
        ("environment.yml", True, '-e "./hypergoal_transformers[finetune]"'),
        (
            "environment.contrib.transformers.yml",
            True,
            '-e "./hypergoal_transformers"',
        ),
    ],
)
def test_transformer_ready_conda_profiles_install_local_finetune_package(
    profile_path: str,
    requires_bitsandbytes: bool,
    expected_local_install: str,
) -> None:
    text = (REPO_ROOT / profile_path).read_text(encoding="utf-8")
    assert "einops" in text
    assert "transformers>=4.39" in text
    assert "peft" in text
    if requires_bitsandbytes:
        assert "bitsandbytes>=0.46.1" in text
    assert expected_local_install in text


def test_regenerate_contribs_transformers_check_passes() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/regenerate_contribs.py",
            "--contrib",
            "transformers",
            "--check",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_regenerate_contribs_nltk_check_passes() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/regenerate_contribs.py",
            "--contrib",
            "nltk",
            "--check",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_regenerate_contribs_sklearn_check_passes() -> None:
    pytest.importorskip("sklearn")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/regenerate_contribs.py",
            "--contrib",
            "sklearn",
            "--check",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_refresh_transformers_manifest_script_has_help() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/refresh_transformers_manifest.py",
            "--help",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Refresh transformers manifest" in result.stdout
