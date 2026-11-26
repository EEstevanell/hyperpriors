"""Fixed holdout split (`RunEvaluationConfig.validation_start`) wiring tests."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from hypergoal.api import (
    AutoML,
    RunConfig,
    RunEvaluationConfig,
    RunIOConfig,
    RunSearchConfig,
    SearchSpace,
)
import hypergoal.api.automl as automl_module
from hypergoal.api.run_config import EvaluationMode
from hypergoal.api.runtime.factories import resolve_evaluator
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.pipeline import Pipeline
from hypergoal.optimization.search import SearchResult, SearchState
from hypergoal.runtime.evaluation import (
    EvaluationIOConfig,
    EvaluationSuccess,
    Evaluator,
    HoldoutEvaluator,
    InlineExecutor,
)
from hypergoal.runtime.evaluation.stratification import StratifyMode
from hypergoal.types import MatrixContinuousDense, Target, VectorContinuous

N_ROWS = 10


class RowRecordingRegressor(AlgorithmBase):
    """Records the input rows seen per mode and predicts them back."""

    def __init__(self) -> None:
        self._mode = "eval"
        self.rows_by_mode: dict[str, list[float]] = {}

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self.rows_by_mode = {}

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorContinuous]
    ) -> VectorContinuous:
        rows = [float(row[0]) for row in cast(Sequence[Sequence[float]], X)]
        self.rows_by_mode[self._mode] = rows
        return rows


def _search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    evaluation: RunEvaluationConfig,
    recorder: RowRecordingRegressor,
) -> dict[str, object]:
    """Run `AutoML.search` with one stub evaluation of `recorder` on the run data."""

    def _fake_run_search_algorithm(
        *, state: SearchState, evaluator: Evaluator, **kwargs: object
    ) -> list[SearchResult]:
        _ = kwargs
        result = evaluator.evaluate(
            Pipeline(steps=[recorder]), state.data_ref, objectives=["mse"]
        )
        assert isinstance(result, EvaluationSuccess)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _fake_run_search_algorithm,
    )
    automl = AutoML(input_types=[MatrixContinuousDense], output_type=VectorContinuous)
    prepared = automl.prepare(
        X=[[float(i)] for i in range(N_ROWS)],
        y=[float(i) for i in range(N_ROWS)],
        objectives=["mse"],
    )
    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "run", run_id="run"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[RowRecordingRegressor]),
                max_generations=1,
            ),
            evaluation=evaluation,
        ),
    )
    return cast(dict[str, object], run.run_config_metadata["evaluation"])


def test_search_fixed_split_trains_on_prefix_and_scores_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = RowRecordingRegressor()
    metadata = _search(
        tmp_path,
        monkeypatch,
        evaluation=RunEvaluationConfig(
            evaluation_mode="holdout",
            validation_start=7,
            executor=InlineExecutor(),
        ),
        recorder=recorder,
    )

    # Rows reach the worker in AutoML.prepare order, so the split is positional.
    assert recorder.rows_by_mode == {
        "train": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "eval": [7.0, 8.0, 9.0],
    }
    assert metadata["mode"] == "holdout"
    assert metadata["validation_start"] == 7
    assert metadata["test_size"] is None
    assert metadata["stratify"] is None


def test_search_random_holdout_metadata_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = RowRecordingRegressor()
    metadata = _search(
        tmp_path,
        monkeypatch,
        evaluation=RunEvaluationConfig(
            evaluation_mode="holdout", executor=InlineExecutor()
        ),
        recorder=recorder,
    )

    assert len(recorder.rows_by_mode["train"]) == 8
    assert len(recorder.rows_by_mode["eval"]) == 2
    assert metadata["validation_start"] is None
    assert metadata["test_size"] == 0.2
    assert metadata["stratify"] == "auto"


def _resolve(
    *,
    validation_start: int | None,
    evaluation_mode: EvaluationMode | None = "holdout",
    test_size: float | None = None,
    stratify: StratifyMode | None = None,
    evaluator: Evaluator | None = None,
) -> dict[str, object]:
    _, metadata = resolve_evaluator(
        default_evaluator=None,
        default_executor=InlineExecutor(),
        default_evaluation_mode="cv",
        default_n_folds=3,
        default_test_size=0.2,
        default_evaluation_stratify="auto",
        default_evaluation_timeout_s=None,
        default_evaluation_memory_limit_bytes=None,
        default_evaluation_log_artifacts=False,
        evaluator=evaluator,
        executor=None,
        evaluation_mode=evaluation_mode,
        n_folds=None,
        test_size=test_size,
        stratify=stratify,
        validation_start=validation_start,
        evaluation_timeout_s=None,
        evaluation_memory_limit_bytes=None,
        evaluation_log_artifacts=None,
        random_state=None,
        metric_modules=(),
        io=EvaluationIOConfig(),
        num_rows=N_ROWS,
    )
    return metadata


@pytest.mark.parametrize("evaluation_mode", ["cv", None])
def test_resolve_evaluator_rejects_validation_start_for_cv(
    evaluation_mode: EvaluationMode | None,
) -> None:
    with pytest.raises(ValueError, match="only supported for holdout"):
        _resolve(validation_start=5, evaluation_mode=evaluation_mode)


@pytest.mark.parametrize(
    ("test_size", "stratify"), [(0.2, None), (None, False), (None, "auto")]
)
def test_resolve_evaluator_rejects_validation_start_with_random_split_args(
    test_size: float | None, stratify: StratifyMode | None
) -> None:
    with pytest.raises(ValueError, match="test_size and stratify must not be set"):
        _resolve(validation_start=5, test_size=test_size, stratify=stratify)


def test_resolve_evaluator_rejects_validation_start_with_custom_evaluator() -> None:
    with pytest.raises(ValueError, match="conflicting arguments: validation_start"):
        _resolve(
            validation_start=5,
            evaluation_mode=None,
            evaluator=HoldoutEvaluator(executor=InlineExecutor()),
        )


@pytest.mark.parametrize("validation_start", [-1, 0, N_ROWS, N_ROWS + 1])
def test_resolve_evaluator_rejects_out_of_range_validation_start(
    validation_start: int,
) -> None:
    with pytest.raises(ValueError, match="at least one training and one validation"):
        _resolve(validation_start=validation_start)


def test_resolve_evaluator_rejects_non_int_validation_start() -> None:
    with pytest.raises(TypeError, match="validation_start must be an int"):
        _resolve(validation_start=True)


@pytest.mark.parametrize(
    ("evaluation_mode", "evaluator"),
    [
        ("cv", None),
        ("holdout", None),
        (None, HoldoutEvaluator(executor=InlineExecutor())),
    ],
)
def test_resolve_evaluator_records_validation_start_none_by_default(
    evaluation_mode: EvaluationMode | None, evaluator: Evaluator | None
) -> None:
    metadata = _resolve(
        validation_start=None, evaluation_mode=evaluation_mode, evaluator=evaluator
    )

    assert metadata["validation_start"] is None
