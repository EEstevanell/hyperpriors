from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from hypergoal.core.typesystem.base import SemanticType, ValidationMismatch
from hypergoal.types import (
    Document,
    GeneratedText,
    Matrix,
    MatrixContinuous,
    MatrixContinuousDense,
    MatrixContinuousSparse,
    Prompt,
    Sentence,
    Seq,
    Target,
    Tensor,
    Text,
    Vector,
    VectorCategorical,
    VectorContinuous,
    VectorDiscrete,
    Word,
)


def _ok(mismatch: ValidationMismatch | None) -> bool:
    return mismatch is None


def test_validate_text_hierarchy_accepts_strings() -> None:
    assert _ok(Text.validate("hello"))
    assert _ok(Document.validate("hello"))
    assert _ok(GeneratedText.validate("hello"))
    assert _ok(Prompt.validate("hello"))

    assert _ok(Sentence.validate("Hi."))
    assert not _ok(Sentence.validate("Too. many. dots."))

    assert _ok(Word.validate("hello"))
    assert not _ok(Word.validate("hello world"))


def test_validate_target_role_wrapper_rejects_values() -> None:
    mismatch = Target[VectorDiscrete].validate([1, 2, 3])
    assert mismatch is not None


def test_validate_seq_accepts_sequence_like_and_is_bounded() -> None:
    internal = Sentence
    seq_type = Seq[internal]

    @dataclass(frozen=True, slots=True)
    class Guarded(Sequence[object]):
        data: list[object]
        allowed: frozenset[int]

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, idx: int) -> object:
            if idx not in self.allowed:
                raise AssertionError(f"Unexpected index access: {idx}")
            return self.data[idx]

    n = 100
    sample_k = 3
    allowed = frozenset({0, 1, 2, n - 1})

    data: list[object] = ["Ok."] * n
    data[50] = "Too. many. dots."
    guarded = Guarded(data=data, allowed=allowed)

    assert _ok(seq_type.validate(guarded, sample_k=sample_k))

    data_last_bad: list[object] = ["Ok."] * n
    data_last_bad[-1] = "Too. many. dots."
    guarded_last_bad = Guarded(data=data_last_bad, allowed=allowed)
    assert not _ok(seq_type.validate(guarded_last_bad, sample_k=sample_k))


def test_validate_tensor_base_accepts_numpy_arrays_when_available() -> None:
    np = pytest.importorskip("numpy")
    x = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    assert _ok(Tensor.validate(x))
    assert _ok(Matrix.validate(x))
    assert _ok(MatrixContinuousDense.validate(x))


def test_validate_vector_modality_and_numeric_policies() -> None:
    assert not _ok(Vector.validate(1))
    assert _ok(Vector.validate([1, 2, 3]))
    assert not _ok(Vector.validate([[1], [2], [3]]))

    assert _ok(VectorContinuous.validate([1, 2.0, 3]))
    assert not _ok(VectorContinuous.validate([True, 1.0]))

    assert _ok(VectorDiscrete.validate([1, 2, 3]))
    assert not _ok(VectorDiscrete.validate([1.0, 2.0]))


def test_validate_vector_categorical_is_semantically_permissive_but_not_matrix_like() -> (
    None
):
    assert _ok(VectorCategorical.validate(["a", 1, object(), {"k": "v"}]))
    assert not _ok(VectorCategorical.validate([[1], [2]]))


def test_validate_matrix_modality_and_numeric_policies() -> None:
    assert not _ok(Matrix.validate(1))
    assert not _ok(Matrix.validate([1, 2, 3]))
    assert _ok(Matrix.validate([[1], [2], [3]]))

    assert _ok(MatrixContinuous.validate([[1, 2.0], [3, 4]]))
    assert not _ok(MatrixContinuous.validate([[True], [1.0]]))


def test_validate_matrix_continuous_sparse_accepts_scipy_spmatrix_when_available() -> (
    None
):
    np = pytest.importorskip("numpy")
    scipy_sparse = pytest.importorskip("scipy.sparse")

    x = scipy_sparse.csr_matrix(np.asarray([[0.0, 1.0], [2.0, 0.0]]))
    assert _ok(MatrixContinuousSparse.validate(x))


def test_validate_custom_semantic_type_override_works_without_match() -> None:
    class AlwaysValid(SemanticType):
        @classmethod
        def validate(
            cls, value: object, *, sample_k: int = 32
        ) -> ValidationMismatch | None:
            _ = (value, sample_k)
            return None

    assert _ok(AlwaysValid.validate(object()))
    assert not isinstance(object(), AlwaysValid)  # `_match` stays False by default
