from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.api import (
    AutoML,
    RunConfig,
    RunHyperpriorsConfig,
    RunIOConfig,
    RunLLMConfig,
)
import hypergoal.config.resolver as config_resolver
from hypergoal.metrics import metric
from hypergoal.types import Vector


@metric(maximize=True)
def hg_test_run_config_metric(x: Vector) -> float:
    _ = x
    return 0.0


def test_automl_search_applies_run_config_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=[hg_test_run_config_metric])

    captured: dict[str, object] = {}

    def _fake_resolve_config(  # noqa: ANN001
        *, scope="all", flag_overrides=None, environ=None, start_path=None
    ):
        captured["scope"] = scope
        captured["flag_overrides"] = flag_overrides
        raise RuntimeError("stop-after-config-resolution")

    monkeypatch.setattr(config_resolver, "resolve_config", _fake_resolve_config)

    run = RunConfig(
        io=RunIOConfig(run_id="test-run", run_root=tmp_path / "runs" / "test-run"),
        hyperpriors=RunHyperpriorsConfig(enabled=True, backend="noop"),
        llm=RunLLMConfig(model="local-model"),
    )

    with pytest.raises(RuntimeError, match="stop-after-config-resolution"):
        automl.search(prepared, run=run)

    assert captured["scope"] == "all"
    assert captured["flag_overrides"] == {
        "hyperpriors.enabled": True,
        "hyperpriors.backend": "noop",
        "llm.model": "local-model",
    }
