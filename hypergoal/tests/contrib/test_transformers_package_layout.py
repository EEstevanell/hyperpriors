from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_transformers_internal_packages_exist_at_new_locations() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    required = [
        "hypergoal_transformers.catalog.builder",
        "hypergoal_transformers.catalog.manifest",
        "hypergoal_transformers.catalog.generated.aggregate",
        "hypergoal_transformers.inference.embedding",
        "hypergoal_transformers.inference.generation",
        "hypergoal_transformers.shared.loading",
        "hypergoal_transformers.shared.cache",
        "hypergoal_transformers.finetune.base",
        "hypergoal_transformers.finetune.classifier",
        "hypergoal_transformers.finetune.causal_lm",
        "hypergoal_transformers.finetune.seq2seq",
    ]

    for module_name in required:
        assert import_module(module_name) is not None


def test_transformers_old_private_root_modules_are_retired() -> None:
    retired = [
        "_builder.py",
        "_utils.py",
        "_manual.py",
        "_finetune.py",
        "_generated.py",
        "_generated_embedding.py",
        "_generated_text_generation.py",
        "_generated_text_generation_conditional.py",
    ]

    for filename in retired:
        assert not (REPO_ROOT / "hypergoal_transformers" / filename).exists()


def test_transformers_manifest_data_lives_under_catalog_data() -> None:
    data_dir = REPO_ROOT / "hypergoal_transformers" / "catalog" / "data"
    for filename in [
        "models_curated.json",
        "models_manifest.json",
        "models_manifest_report.md",
        "heavy_overrides.json",
        "models_metadata_overrides.json",
    ]:
        assert (data_dir / filename).exists(), filename
