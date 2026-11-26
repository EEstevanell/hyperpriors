from __future__ import annotations

import importlib
import os


def _reload_hypergoal_package() -> None:
    import hypergoal

    importlib.reload(hypergoal)


def test_import_sets_hf_hub_disable_xet_default(monkeypatch) -> None:
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)

    _reload_hypergoal_package()

    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def test_import_keeps_user_hf_hub_disable_xet_preference(monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")

    _reload_hypergoal_package()

    assert os.environ["HF_HUB_DISABLE_XET"] == "0"
