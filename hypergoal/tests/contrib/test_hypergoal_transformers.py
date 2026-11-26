from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_hypergoal_transformers_builder_check_passes() -> None:
    result = subprocess.run(
        [sys.executable, "hypergoal_transformers/build.py", "--check"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_hypergoal_transformers_registers_algorithms() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_transformers" or name.startswith(
            "hypergoal_transformers."
        ):
            sys.modules.pop(name, None)
    from hypergoal_transformers import list_wrappers

    assert get_algorithm("DistilBertBaseUncased") is not None
    assert get_algorithm("Gpt2") is not None
    assert get_algorithm("GoogleT5T5Small") is not None
    assert get_algorithm("HFTextClassifierDistilBertSST2") is None
    assert get_algorithm("HFTokenClassifierDslimBertBaseNER") is None

    default_names = {cls.__name__ for cls in list_wrappers()}
    heavy_names = {cls.__name__ for cls in list_wrappers(include_heavy=True)}
    embedding_names = {
        cls.__name__ for cls in list_wrappers(tasks={"embedding"}, include_heavy=True)
    }
    conditional_text_generation_names = {
        cls.__name__
        for cls in list_wrappers(
            tasks={"text-generation-conditional"},
            include_heavy=True,
        )
    }

    assert "Gpt2Xl" not in default_names
    assert "Gpt2Xl" in heavy_names
    assert "DistilBertBaseUncased" in embedding_names
    assert "GoogleT5T5Small" in conditional_text_generation_names


def test_hypergoal_transformers_raises_clear_import_error_without_deps() -> None:
    code = """
import builtins
import sys

real_import = builtins.__import__

def blocking_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split('.')[0] in {'torch', 'transformers'}:
        raise ImportError('blocked in test')
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = blocking_import

try:
    import hypergoal_transformers  # noqa: F401
except ImportError as exc:
    message = str(exc)
    if 'hypergoal_transformers requires optional dependencies' not in message:
        raise SystemExit(2)
    sys.exit(0)

raise SystemExit(3)
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
