from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.api import (
    AutoML,
    RunConfig,
    RunIOConfig,
    RunLoggingConfig,
    RunSearchConfig,
)
import hypergoal.api.runtime.bootstrap as runtime_bootstrap
from hypergoal.api.search_space import SearchSpace
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.metrics import metric
from hypergoal.types import Vector


class _DummyAlgorithm(AlgorithmBase):
    def run(self, x: Vector) -> Vector:
        raise NotImplementedError


@metric(maximize=True)
def hg_test_runtime_workflow_metric(x: Vector) -> float:
    _ = x
    return 0.0


def test_search_workflow_resolves_population_size_before_building_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare(
        [1, 2, 3],
        objectives=[hg_test_runtime_workflow_metric],
    )
    captured: dict[str, object] = {}

    def _fake_build_search_state(**kwargs: object) -> object:
        captured["population_size"] = kwargs["population_size"]
        raise RuntimeError("stop-after-build-search-state")

    monkeypatch.setattr(
        runtime_bootstrap, "build_search_state", _fake_build_search_state
    )

    run = RunConfig(
        io=RunIOConfig(run_id="search-workflow-test", run_root=tmp_path / "run"),
        search=RunSearchConfig(
            search_space=SearchSpace(algorithms=[_DummyAlgorithm]),
            population_size=7,
            max_generations=1,
        ),
        logging=RunLoggingConfig(search_log_mode="off"),
    )

    with pytest.raises(RuntimeError, match="stop-after-build-search-state"):
        automl.search(prepared, run=run)

    assert captured["population_size"] == 7
