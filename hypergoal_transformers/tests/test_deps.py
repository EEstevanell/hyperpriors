from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest


def _load_deps_module():
    deps_path = Path(__file__).resolve().parents[1] / "_deps.py"
    spec = importlib.util.spec_from_file_location(
        "hypergoal_transformers_test_deps_module",
        deps_path,
    )
    if spec is None or spec.loader is None:
        raise AssertionError("Failed to load hypergoal_transformers._deps module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_require_dependencies():
    return _load_deps_module().require_dependencies


def test_require_dependencies_reports_sentencepiece_when_missing() -> None:
    require_dependencies = _load_require_dependencies()

    def fake_importer(module_name: str) -> object:
        if module_name == "sentencepiece":
            raise ModuleNotFoundError("No module named 'sentencepiece'")
        return importlib.import_module(module_name)

    with pytest.raises(ImportError, match="sentencepiece"):
        require_dependencies(importer=fake_importer)


def test_require_dependencies_reports_einops_when_missing() -> None:
    require_dependencies = _load_require_dependencies()

    def fake_importer(module_name: str) -> object:
        if module_name == "einops":
            raise ModuleNotFoundError("No module named 'einops'")
        return importlib.import_module(module_name)

    with pytest.raises(ImportError, match="einops"):
        require_dependencies(importer=fake_importer)


def test_require_dependencies_reports_protobuf_when_missing() -> None:
    require_dependencies = _load_require_dependencies()

    def fake_importer(module_name: str) -> object:
        if module_name == "google.protobuf":
            raise ModuleNotFoundError("No module named 'google'")
        return importlib.import_module(module_name)

    with pytest.raises(ImportError, match="protobuf"):
        require_dependencies(importer=fake_importer)


def test_require_finetune_dependencies_reports_peft_install_extra() -> None:
    require_finetune_dependencies = _load_deps_module().require_finetune_dependencies

    def fake_importer(module_name: str) -> object:
        if module_name == "peft":
            raise ModuleNotFoundError("No module named 'peft'")
        return importlib.import_module(module_name)

    with pytest.raises(ImportError, match=r"hypergoal_transformers\[finetune\]"):
        require_finetune_dependencies(importer=fake_importer)
