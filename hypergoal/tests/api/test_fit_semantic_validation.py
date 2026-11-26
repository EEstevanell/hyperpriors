from __future__ import annotations

import pytest

from hypergoal.core.typesystem.base import SemanticType, ValidationMismatch
from hypergoal.metrics import metric
from hypergoal.types import (
    MatrixContinuousDense,
    Sentence,
    Seq,
    VectorCategorical,
    VectorContinuous,
    VectorDiscrete,
)


@metric(maximize=True)
def api_semantic_input_metric(x: Seq[Sentence]) -> float:
    _ = x
    return 0.0


@metric(maximize=True)
def api_semantic_matrix_metric(X: MatrixContinuousDense) -> float:
    _ = X
    return 0.0


@metric(maximize=True)
def api_semantic_discrete_metric(x: VectorDiscrete) -> float:
    _ = x
    return 0.0


class _AlwaysValid(SemanticType):
    @classmethod
    def validate(
        cls, value: object, *, sample_k: int = 32
    ) -> ValidationMismatch | None:
        _ = (value, sample_k)
        return None


@metric(maximize=True)
def api_custom_validate_metric(x: _AlwaysValid) -> float:
    _ = x
    return 0.0


def test_prepare_rejects_seq_sentence_input_mismatch() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Seq[Sentence]], output_type=VectorCategorical)
    with pytest.raises(TypeError, match=r"prepare\(\): input 'input' expected"):
        automl.prepare([1, 2, 3], objectives=[api_semantic_input_metric])


def test_prepare_rejects_multi_input_mismatch_and_identifies_column() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(
        input_types=[Seq[Sentence], MatrixContinuousDense],
        output_type=VectorCategorical,
    )
    with pytest.raises(TypeError, match=r"input 'input_1' expected"):
        automl.prepare(
            ["Hello.", "World."],
            ["not a matrix", "still not a matrix"],
            objectives=[api_semantic_input_metric],
        )


def test_prepare_rejects_target_mismatch_against_output_type() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[MatrixContinuousDense], output_type=VectorContinuous)
    with pytest.raises(TypeError, match=r"prepare\(\): target expected"):
        automl.prepare(
            X=[[0.0], [1.0], [2.0]],
            y=["a", "b", "c"],
            objectives=[api_semantic_matrix_metric],
        )


def test_prepare_bounded_sampling_does_not_scan_past_sample_k() -> None:
    from hypergoal.api import AutoML
    from hypergoal.api.data.validate import DEFAULT_SAMPLE_K

    # Validation is bounded: first-k (and possibly last) elements are sampled.
    # Put a mismatch just after the first-k window, but keep the last element valid so the
    # mismatch is not sampled.
    xs: list[object] = ["Ok."] * DEFAULT_SAMPLE_K + ["Too.many.dots.", "Ok."]

    automl = AutoML(input_types=[Seq[Sentence]], output_type=VectorCategorical)
    automl.prepare(xs, objectives=[api_semantic_input_metric])


def test_prepare_accepts_numpy_scalar_ints_for_discrete_vectors() -> None:
    np = pytest.importorskip("numpy")
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[VectorDiscrete], output_type=VectorCategorical)
    xs = [np.int64(1), np.int64(2), np.int64(3)]
    automl.prepare(xs, objectives=[api_semantic_discrete_metric])


def test_prepare_uses_custom_semantictype_validate_override() -> None:
    from hypergoal.api import AutoML

    # `_AlwaysValid._match` is still False by default, so `isinstance(value, _AlwaysValid)` fails.
    # This test ensures `AutoML.prepare` uses `SemanticType.validate(...)`, not `isinstance(...)`.
    automl = AutoML(input_types=[_AlwaysValid], output_type=VectorCategorical)
    automl.prepare([["nested", "lists", "ok"]], objectives=[api_custom_validate_metric])
