from pathlib import Path
import subprocess
import sys

import pytest

from hypergoal.types import Seq, Target, Text, VectorCategorical

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_import_hypergoal_transformers_does_not_register_finetune_wrappers_by_default() -> (
    None
):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    # Import inference-only contrib.
    import hypergoal_transformers  # noqa: F401

    assert get_algorithm("HFTextClassifierFineTuneFull") is None
    assert get_algorithm("HFTextGeneratorFineTuneFull") is None
    assert get_algorithm("HFTextGeneratorConditionalFineTuneFull") is None


def test_register_finetune_wrappers_requires_peft_dependency() -> None:
    code = r"""
import builtins
import sys

real_import = builtins.__import__

def blocking_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split('.')[0] in {'peft'}:
        raise ImportError('blocked in test')
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = blocking_import

try:
    import hypergoal_transformers
    try:
        hypergoal_transformers.register_finetune_wrappers()
    except ImportError as exc:
        msg = str(exc)
        if 'fine-tuning wrappers require optional dependencies' not in msg:
            raise SystemExit(2)
        if 'peft' not in msg:
            raise SystemExit(3)
        raise SystemExit(0)
except ImportError:
    # If core transformers deps are missing in this environment, skip via exit 0.
    raise SystemExit(0)

raise SystemExit(4)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_register_finetune_wrappers_registers_algorithms_when_deps_available() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()

    assert get_algorithm("HFTextClassifierFineTuneFull") is not None
    assert get_algorithm("HFTextClassifierFineTunePartial") is not None
    assert get_algorithm("HFTextClassifierFineTuneLoRA") is not None
    assert get_algorithm("HFTextGeneratorFineTuneFull") is not None
    assert get_algorithm("HFTextGeneratorConditionalFineTuneFull") is not None


def test_register_finetune_wrappers_reregisters_after_registry_reset() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    assert get_algorithm("HFTextClassifierFineTuneFull") is not None

    clear_registry()
    hypergoal_transformers.register_finetune_wrappers()

    assert get_algorithm("HFTextClassifierFineTuneFull") is not None
    assert get_algorithm("HFTextGeneratorFineTuneFull") is not None
    assert get_algorithm("HFTextGeneratorConditionalFineTuneFull") is not None


def test_encoder_finetune_wrappers_advertise_text_level_inputs() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    assert HFTextClassifierFineTuneFull.input_types() == (
        Seq[Text],
        Target[VectorCategorical],
    )
