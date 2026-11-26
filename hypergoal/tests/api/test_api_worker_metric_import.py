from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import cast

from hypergoal.api import AutoML
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.pipeline import Pipeline
from hypergoal.runtime.evaluation import (
    EvaluationFailure,
    EvaluationSuccess,
    ExecutionStatus,
    HoldoutEvaluator,
    ProcessExecutor,
)
from hypergoal.types import MatrixContinuousDense, Target, VectorCategorical


class MajorityClassifier(AlgorithmBase):
    def __init__(self) -> None:
        self._mode = "eval"
        self._majority: object | None = None

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._majority = None

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        if self._mode == "train":
            labels = list(cast(Sequence[object], y))
            if not labels:
                raise ValueError("Cannot train MajorityClassifier on empty labels.")
            self._majority = Counter(labels).most_common(1)[0][0]

        if self._majority is None:
            raise RuntimeError("MajorityClassifier is not trained.")

        n = len(cast(Sequence[object], X))
        return [self._majority] * n


def test_api_normalized_data_supports_worker_metric_modules() -> None:
    automl = AutoML(input_types=[MatrixContinuousDense], output_type=VectorCategorical)
    prepared = automl.prepare(
        X=[[float(i)] for i in range(10)],
        y=[0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        objectives=["accuracy"],
    )

    pipeline = Pipeline(steps=[MajorityClassifier()])

    no_module = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        executor=ProcessExecutor(),
    )
    res1 = no_module.evaluate(
        pipeline, prepared.data, objectives=["api_worker_accuracy"]
    )
    assert isinstance(res1, EvaluationFailure)
    assert res1.status is ExecutionStatus.ERROR

    with_module = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        executor=ProcessExecutor(),
        metric_modules=["hypergoal.tests.api._metrics_for_worker"],
    )
    res2 = with_module.evaluate(
        pipeline, prepared.data, objectives=["api_worker_accuracy"]
    )
    assert isinstance(res2, EvaluationSuccess)
    assert 0.0 <= res2.fitness[0] <= 1.0
