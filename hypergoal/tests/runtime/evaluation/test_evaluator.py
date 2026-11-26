from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import logging
import os
from pathlib import Path
import random
import sys
from typing import cast
import warnings

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
from hypergoal.core.pipeline import Pipeline
from hypergoal.runtime.evaluation import (
    CrossValidationEvaluator,
    EvaluationFailure,
    EvaluationIOConfig,
    EvaluationSuccess,
    ExecutionStatus,
    HoldoutEvaluator,
    InlineExecutor,
    ProcessExecutor,
)
from hypergoal.types import (
    Document,
    MatrixContinuousDense,
    Seq,
    Target,
    VectorCategorical,
    VectorContinuous,
    VectorDiscrete,
)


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


class MeanRegressor(AlgorithmBase):
    def __init__(self) -> None:
        self._mode = "eval"
        self._mean: float | None = None

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._mean = None

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorContinuous]
    ) -> VectorContinuous:
        if self._mode == "train":
            ys = [float(v) for v in cast(Sequence[object], y)]
            if not ys:
                raise ValueError("Cannot train MeanRegressor on empty targets.")
            self._mean = sum(ys) / len(ys)

        if self._mean is None:
            raise RuntimeError("MeanRegressor is not trained.")

        n = len(cast(Sequence[object], X))
        return [self._mean] * n


class RandomConstantRegressor(AlgorithmBase):
    def __init__(self) -> None:
        self._mode = "eval"
        self._sample: float | None = None

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._sample = None

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorContinuous]
    ) -> VectorContinuous:
        _ = y
        if self._mode == "train":
            self._sample = random.random()

        if self._sample is None:
            raise RuntimeError("RandomConstantRegressor is not trained.")

        n = len(cast(Sequence[object], X))
        return [self._sample] * n


class WrongTypeClassifier(AlgorithmBase):
    def __init__(self) -> None:
        self._mode = "eval"

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        return None

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorDiscrete:
        n = len(cast(Sequence[object], X))
        return [0] * n


class NoResetClassifier(AlgorithmBase):
    """Classifier that leaks state across folds unless the pipeline is reconstructed."""

    def __init__(self) -> None:
        self._mode = "eval"
        self._trained_once = False

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = y
        if self._mode == "train":
            if self._trained_once:
                raise RuntimeError("NoResetClassifier was trained twice without reset.")
            self._trained_once = True

        n = len(cast(Sequence[object], X))
        return [0] * n


class DocumentLowerer(AlgorithmBase):
    def run(self, input: Seq[Document]) -> Seq[Document]:
        docs = cast(Sequence[object], input)
        return [str(doc).lower() for doc in docs]


class EchoLabelClassifier(AlgorithmBase):
    def run(self, X: Seq[Document], y: Target[VectorCategorical]) -> VectorCategorical:
        _ = X
        return list(cast(Sequence[object], y))


class DocumentMajorityClassifier(AlgorithmBase):
    def __init__(self) -> None:
        self._mode = "eval"
        self._majority: object | None = None

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._majority = None

    def run(self, X: Seq[Document], y: Target[VectorCategorical]) -> VectorCategorical:
        if self._mode == "train":
            labels = list(cast(Sequence[object], y))
            if not labels:
                raise ValueError(
                    "Cannot train DocumentMajorityClassifier on empty labels."
                )
            self._majority = Counter(labels).most_common(1)[0][0]

        if self._majority is None:
            raise RuntimeError("DocumentMajorityClassifier is not trained.")

        n = len(cast(Sequence[object], X))
        return [self._majority] * n


class EvalConsumesLabelsClassifier(AlgorithmBase):
    def __init__(self) -> None:
        self._mode = "eval"

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        return None

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = X
        if self._mode == "eval":
            # If evaluators ever pass real labels in eval, this becomes label leakage.
            # The leakage guard should cause this to fail loudly.
            _ = len(list(cast(Sequence[object], y)))
        return [0] * len(cast(Sequence[object], X))


class NoisyMajorityClassifier(AlgorithmBase):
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
            print("worker-noise-stdout")
            print("worker-noise-stderr", file=sys.stderr)
            warnings.warn("worker-noise-warning", stacklevel=1)
            logging.getLogger("sklearn").error("worker-noise-sklearn-log")
            labels = list(cast(Sequence[object], y))
            if not labels:
                raise ValueError(
                    "Cannot train NoisyMajorityClassifier on empty labels."
                )
            self._majority = Counter(labels).most_common(1)[0][0]

        if self._majority is None:
            raise RuntimeError("NoisyMajorityClassifier is not trained.")

        n = len(cast(Sequence[object], X))
        return [self._majority] * n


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


def _classification_data() -> ArrowDataSource:
    X = [[float(i)] for i in range(10)]
    y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=MatrixContinuousDense),
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
        }
    )
    return ArrowDataSource.from_dict({"input": X, "target": y}, schema=schema)


def _regression_data() -> ArrowDataSource:
    X = [[float(i)] for i in range(10)]
    y = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=MatrixContinuousDense),
            "target": FieldSpec(name="target", semantic_type=Target[VectorContinuous]),
        }
    )
    return ArrowDataSource.from_dict({"input": X, "target": y}, schema=schema)


def _document_classification_data() -> ArrowDataSource:
    docs = ["GREAT MOVIE", "BAD MOVIE", "LOVED IT", "HATED IT", "GOOD", "AWFUL"]
    y = [1, 0, 1, 0, 1, 0]

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=Seq[Document]),
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
        }
    )
    return ArrowDataSource.from_dict({"input": docs, "target": y}, schema=schema)


def _discrete_target_data() -> ArrowDataSource:
    X = [[float(i)] for i in range(10)]
    y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=MatrixContinuousDense),
            "target": FieldSpec(name="target", semantic_type=Target[VectorDiscrete]),
        }
    )
    return ArrowDataSource.from_dict({"input": X, "target": y}, schema=schema)


def _multi_target_classification_data() -> ArrowDataSource:
    X = [[float(i)] for i in range(10)]
    y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    y_aux = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=MatrixContinuousDense),
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
            "target_aux": FieldSpec(
                name="target_aux", semantic_type=Target[VectorCategorical]
            ),
        }
    )
    return ArrowDataSource.from_dict(
        {"input": X, "target": y, "target_aux": y_aux},
        schema=schema,
    )


def test_cv_evaluator_aggregates_objectives() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[MajorityClassifier()])

    evaluator = CrossValidationEvaluator(
        n_folds=2,
        shuffle=False,
        aggregation="median",
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)
    assert result.fitness == (0.8,)


def test_resolve_stratification_labels_auto_targets_exact_vector_categorical() -> None:
    from hypergoal.runtime.evaluation.stratification import (
        resolve_stratification_labels,
    )

    assert (
        resolve_stratification_labels(
            _classification_data(),
            stratify="auto",
            context="cv",
        )
        is not None
    )
    assert (
        resolve_stratification_labels(
            _regression_data(),
            stratify="auto",
            context="cv",
        )
        is None
    )
    assert (
        resolve_stratification_labels(
            _discrete_target_data(),
            stratify="auto",
            context="cv",
        )
        is None
    )
    assert (
        resolve_stratification_labels(
            _multi_target_classification_data(),
            stratify="auto",
            context="cv",
        )
        is None
    )


def test_resolve_stratification_labels_force_rejects_non_stratifiable_targets() -> None:
    from hypergoal.runtime.evaluation.stratification import (
        resolve_stratification_labels,
    )

    with pytest.raises(
        ValueError,
        match=r"requires exactly one Target\[VectorCategorical\] column",
    ):
        resolve_stratification_labels(
            _regression_data(),
            stratify=True,
            context="cv",
        )

    with pytest.raises(
        ValueError,
        match=r"requires exactly one Target\[VectorCategorical\] column",
    ):
        resolve_stratification_labels(
            _multi_target_classification_data(),
            stratify=True,
            context="cv",
        )


def test_stratified_kfold_indices_preserve_label_coverage_per_fold() -> None:
    from hypergoal.runtime.evaluation.stratification import stratified_kfold_indices

    labels = [0] * 8 + [1] * 2
    indices = list(range(len(labels)))
    splits = stratified_kfold_indices(
        indices,
        labels=labels,
        n_folds=2,
        shuffle=False,
        random_state=None,
    )
    assert len(splits) == 2

    all_val: set[int] = set()
    for train_idx, val_idx in splits:
        assert set(train_idx).isdisjoint(val_idx)
        assert set(train_idx).union(val_idx) == set(indices)

        val_labels = {labels[i] for i in val_idx}
        assert val_labels == {0, 1}
        all_val.update(val_idx)

    assert all_val == set(indices)


def test_stratified_kfold_indices_raise_when_class_count_too_small() -> None:
    from hypergoal.runtime.evaluation.stratification import stratified_kfold_indices

    labels = [0] * 8 + [1] * 2
    indices = list(range(len(labels)))
    with pytest.raises(ValueError, match="at least 3 samples"):
        stratified_kfold_indices(
            indices,
            labels=labels,
            n_folds=3,
            shuffle=False,
            random_state=None,
        )


def test_stratified_holdout_indices_preserve_label_coverage() -> None:
    from hypergoal.runtime.evaluation.stratification import stratified_holdout_indices

    labels = [0] * 8 + [1] * 2
    indices = list(range(len(labels)))
    train_idx, val_idx = stratified_holdout_indices(
        indices,
        labels=labels,
        n_test=2,
        shuffle=False,
        random_state=None,
    )

    assert set(train_idx).isdisjoint(val_idx)
    assert set(train_idx).union(val_idx) == set(indices)
    assert len(val_idx) == 2
    assert {labels[i] for i in val_idx} == {0, 1}
    assert {labels[i] for i in train_idx} == {0, 1}


def test_stratified_holdout_indices_raise_when_validation_cannot_cover_all_classes() -> (
    None
):
    from hypergoal.runtime.evaluation.stratification import stratified_holdout_indices

    labels = [0] * 8 + [1] * 2
    indices = list(range(len(labels)))
    with pytest.raises(ValueError, match="at least one validation sample per class"):
        stratified_holdout_indices(
            indices,
            labels=labels,
            n_test=1,
            shuffle=False,
            random_state=None,
        )


def test_holdout_evaluator_regression_metric() -> None:
    data = _regression_data()
    pipeline = Pipeline(steps=[MeanRegressor()])

    evaluator = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["mse"])
    assert isinstance(result, EvaluationSuccess)
    assert result.fitness == (0.0625,)


def test_holdout_evaluator_reuses_root_seed_for_stochastic_training() -> None:
    data = _regression_data()
    pipeline = Pipeline(steps=[RandomConstantRegressor()])

    evaluator = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        random_state=123,
        executor=InlineExecutor(),
    )
    result1 = evaluator.evaluate(pipeline, data, objectives=["mse"])
    result2 = evaluator.evaluate(pipeline, data, objectives=["mse"])

    assert isinstance(result1, EvaluationSuccess)
    assert isinstance(result2, EvaluationSuccess)
    assert result1.fitness == result2.fitness


def test_holdout_evaluator_auto_stratifies_classification_targets() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[MajorityClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        stratify="auto",
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)
    assert result.fitness == (0.5,)


def test_holdout_evaluator_stratify_false_uses_plain_split() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[MajorityClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        stratify=False,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)
    assert result.fitness == (1.0,)


def test_holdout_evaluator_fixed_split_trains_on_prefix_and_scores_suffix() -> None:
    data = _regression_data()
    recorder = RowRecordingRegressor()

    # Shuffling and forced stratification (which rejects regression targets) would
    # both apply to a random split; the fixed split must ignore them.
    evaluator = HoldoutEvaluator(
        shuffle=True,
        stratify=True,
        random_state=0,
        validation_start=7,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(Pipeline(steps=[recorder]), data, objectives=["mse"])

    assert isinstance(result, EvaluationSuccess)
    assert recorder.rows_by_mode == {
        "train": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "eval": [7.0, 8.0, 9.0],
    }


@pytest.mark.parametrize("validation_start", [0, 10, 11])
def test_holdout_evaluator_fixed_split_rejects_out_of_range_start(
    validation_start: int,
) -> None:
    evaluator = HoldoutEvaluator(
        validation_start=validation_start, executor=InlineExecutor()
    )
    result = evaluator.evaluate(
        Pipeline(steps=[MeanRegressor()]), _regression_data(), objectives=["mse"]
    )

    assert isinstance(result, EvaluationFailure)
    assert result.error_message is not None
    assert "validation_start must leave at least one" in result.error_message


def test_cv_evaluator_force_stratify_rejects_regression_target() -> None:
    data = _regression_data()
    pipeline = Pipeline(steps=[MeanRegressor()])

    evaluator = CrossValidationEvaluator(
        n_folds=2,
        shuffle=False,
        stratify=True,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["mse"])
    assert isinstance(result, EvaluationFailure)
    assert result.error_message is not None
    assert "Target[VectorCategorical]" in result.error_message


def test_cv_evaluator_reuses_root_seed_for_stochastic_training() -> None:
    data = _regression_data()
    pipeline = Pipeline(steps=[RandomConstantRegressor()])

    evaluator = CrossValidationEvaluator(
        n_folds=2,
        shuffle=False,
        random_state=123,
        executor=InlineExecutor(),
    )
    result1 = evaluator.evaluate(pipeline, data, objectives=["mse"])
    result2 = evaluator.evaluate(pipeline, data, objectives=["mse"])

    assert isinstance(result1, EvaluationSuccess)
    assert isinstance(result2, EvaluationSuccess)
    assert result1.fitness == result2.fitness


def test_cv_evaluator_reseeds_each_fold_from_root_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.runtime.evaluation import cv as cv_module
    from hypergoal.runtime.seeding import derive_seed

    calls: list[int | None] = []

    def _record_seed(seed: int | None) -> None:
        calls.append(seed)

    monkeypatch.setattr(cv_module, "seed_process", _record_seed)

    data = _classification_data()
    pipeline = Pipeline(steps=[MajorityClassifier()])
    evaluator = CrossValidationEvaluator(
        n_folds=2,
        shuffle=False,
        random_state=123,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])

    assert isinstance(result, EvaluationSuccess)
    assert calls == [
        derive_seed(123, "cv", "fold", 0),
        derive_seed(123, "cv", "fold", 1),
    ]


def test_holdout_evaluator_force_stratify_rejects_infeasible_validation_size() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[MajorityClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.1,
        shuffle=False,
        stratify=True,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationFailure)
    assert result.error_message is not None
    assert "validation sample per class" in result.error_message


def test_isolated_evaluator_imports_metric_modules_in_worker() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[MajorityClassifier()])

    no_module = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        executor=ProcessExecutor(),
    )
    res1 = no_module.evaluate(pipeline, data, objectives=["toy_worker_accuracy"])
    assert isinstance(res1, EvaluationFailure)
    assert res1.status is ExecutionStatus.ERROR
    assert res1.error_message is not None and "Unknown metric" in res1.error_message

    with_module = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        executor=ProcessExecutor(),
        metric_modules=["hypergoal.tests.runtime.evaluation._metrics_for_worker"],
    )
    res2 = with_module.evaluate(pipeline, data, objectives=["toy_worker_accuracy"])
    assert isinstance(res2, EvaluationSuccess)
    assert res2.fitness[0] >= 0.0


def test_metric_target_unification_failure_returns_evaluation_failure() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[WrongTypeClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.2, shuffle=False, executor=InlineExecutor()
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationFailure)
    assert result.status is ExecutionStatus.ERROR


def test_cv_reconstructs_pipeline_per_fold_to_prevent_leakage() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[NoResetClassifier()])

    evaluator = CrossValidationEvaluator(
        n_folds=2,
        shuffle=False,
        aggregation="median",
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)


def test_holdout_process_executor_handles_seq_document_pipeline() -> None:
    data = _document_classification_data()
    pipeline = Pipeline(steps=[DocumentLowerer(), DocumentMajorityClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.5,
        shuffle=False,
        executor=ProcessExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)
    assert 0.0 <= result.fitness[0] <= 1.0


def test_holdout_process_executor_force_stratify_accepts_classification_target() -> (
    None
):
    data = _document_classification_data()
    pipeline = Pipeline(steps=[DocumentLowerer(), DocumentMajorityClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.5,
        shuffle=False,
        stratify=True,
        executor=ProcessExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)
    assert 0.0 <= result.fitness[0] <= 1.0


def test_holdout_evaluator_blocks_eval_time_label_consumption() -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[EvalConsumesLabelsClassifier()])

    evaluator = HoldoutEvaluator(
        test_size=0.5,
        shuffle=False,
        executor=InlineExecutor(),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationFailure)
    assert result.error_message is not None
    assert "leakage guard" in result.error_message.lower()


def _first_eval_artifact_dir(run_root: Path) -> Path:
    dirs = sorted((run_root / "artifacts").glob("eval-*"))
    assert dirs
    return dirs[0]


def test_holdout_worker_environment_disables_nested_joblib_multiprocessing(
    monkeypatch,
) -> None:
    from hypergoal.runtime.evaluation.holdout import _configure_worker_environment

    monkeypatch.delenv("JOBLIB_MULTIPROCESSING", raising=False)
    _configure_worker_environment(
        evaluation_id="eval-1",
        scratch_dir="/tmp/scratch",
        artifacts_dir=None,
    )

    assert os.environ["JOBLIB_MULTIPROCESSING"] == "0"


def test_cv_worker_environment_preserves_explicit_joblib_override(monkeypatch) -> None:
    from hypergoal.runtime.evaluation.cv import _configure_worker_environment

    monkeypatch.setenv("JOBLIB_MULTIPROCESSING", "1")
    _configure_worker_environment(
        evaluation_id="eval-2",
        scratch_dir="/tmp/scratch",
        artifacts_dir=None,
    )

    assert os.environ["JOBLIB_MULTIPROCESSING"] == "1"


def test_holdout_worker_output_redirect_default_discards_artifacts(
    tmp_path: Path, capsys
) -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[NoisyMajorityClassifier()])
    run_root = tmp_path / "worker-output-default"

    evaluator = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        executor=ProcessExecutor(),
        io=EvaluationIOConfig(run_root=run_root),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)

    captured = capsys.readouterr()
    assert "worker-noise-stdout" not in captured.out
    assert "worker-noise-stderr" not in captured.err
    artifacts_root = run_root / "artifacts"
    if artifacts_root.exists():
        assert list(artifacts_root.glob("eval-*")) == []


def test_holdout_worker_output_redirect_opt_in_writes_artifacts(tmp_path: Path) -> None:
    data = _classification_data()
    pipeline = Pipeline(steps=[NoisyMajorityClassifier()])
    run_root = tmp_path / "worker-output-captured"

    evaluator = HoldoutEvaluator(
        test_size=0.2,
        shuffle=False,
        log_artifacts=True,
        executor=ProcessExecutor(),
        io=EvaluationIOConfig(run_root=run_root),
    )
    result = evaluator.evaluate(pipeline, data, objectives=["accuracy"])
    assert isinstance(result, EvaluationSuccess)

    eval_dir = _first_eval_artifact_dir(run_root)
    stdout_log = eval_dir / "worker.stdout.log"
    stderr_log = eval_dir / "worker.stderr.log"
    assert stdout_log.exists()
    assert stderr_log.exists()
    assert "worker-noise-stdout" in stdout_log.read_text(encoding="utf-8")
    assert "worker-noise-stderr" in stderr_log.read_text(encoding="utf-8")
    assert "worker-noise-warning" in stderr_log.read_text(encoding="utf-8")
