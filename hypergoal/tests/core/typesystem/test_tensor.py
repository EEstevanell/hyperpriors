import pytest


def test_tensor_aliases_and_specialization_singleton() -> None:
    from hypergoal.core.typesystem.base import (
        Categorical,
        Continuous,
        DenseMatrix,
        Discrete,
        Dense,
        Matrix,
        MatrixContinuousDense,
        SparseMatrix,
        Sparse,
        Tensor,
        Vector,
        VectorCategorical,
        VectorContinuous,
        VectorDiscrete,
    )

    assert Vector is Tensor[1, None, None]
    assert Matrix is Tensor[2, None, None]
    assert VectorContinuous is Tensor[1, Continuous, None]
    assert VectorDiscrete is Tensor[1, Discrete, None]
    assert VectorCategorical is Tensor[1, Categorical, Dense]
    assert MatrixContinuousDense is Tensor[2, Continuous, Dense]
    assert DenseMatrix[Continuous] is Tensor[2, Continuous, Dense]
    assert SparseMatrix[Continuous] is Tensor[2, Continuous, Sparse]

    assert Tensor[2, Continuous, Sparse] is Tensor[2, Continuous, Sparse]


def test_tensor_subtyping_with_wildcards() -> None:
    from hypergoal.core.typesystem.base import Continuous, Dense, Sparse, Tensor

    assert issubclass(Tensor[2, Continuous, Sparse], Tensor[2, None, None])
    assert issubclass(Tensor[2, Continuous, Sparse], Tensor[2, Continuous, None])
    assert not issubclass(Tensor[2, Continuous, Sparse], Tensor[2, None, Dense])
    assert not issubclass(Tensor[2, Continuous, Sparse], Tensor[3, None, None])


def test_tensor_matching_numpy_and_scipy() -> None:
    np = pytest.importorskip("numpy")
    scipy_sparse = pytest.importorskip("scipy.sparse")

    from hypergoal.core.typesystem.base import Continuous, Dense, Sparse, Tensor

    a = np.ones((2, 2))
    assert isinstance(a, Tensor)
    assert isinstance(a, Tensor[2, None, None])
    assert isinstance(a, Tensor[2, Continuous, Dense])
    assert not isinstance(a, Tensor[1, None, None])

    s = scipy_sparse.csr_matrix(a)
    assert isinstance(s, Tensor)
    assert isinstance(s, Tensor[2, Continuous, Sparse])
    assert not isinstance(s, Tensor[2, Continuous, Dense])


def test_refined_matrix_and_seq_types_conform_to_base_types() -> None:
    from hypergoal.types import (
        Document,
        ExpandedFeatureMatrix,
        FeatureSet,
        MatrixContinuousDense,
        NormalizedDocumentSeq,
        NormalizedTokenSeq,
        ReducedDimensionalityMatrix,
        SelectedFeatureMatrix,
        Seq,
        TokenSeq,
        TokenFeatureSeq,
        Word,
    )

    assert issubclass(ReducedDimensionalityMatrix, MatrixContinuousDense)
    assert issubclass(SelectedFeatureMatrix, MatrixContinuousDense)
    assert issubclass(ExpandedFeatureMatrix, MatrixContinuousDense)
    assert issubclass(TokenSeq, Seq[Word])
    assert issubclass(NormalizedTokenSeq, Seq[Word])
    assert issubclass(NormalizedDocumentSeq, Seq[Document])
    assert issubclass(TokenFeatureSeq, Seq[FeatureSet])


def test_refined_matrix_types_do_not_semantically_match_sibling_or_reverse() -> None:
    from hypergoal.types import (
        ExpandedFeatureMatrix,
        MatrixContinuousDense,
        ReducedDimensionalityMatrix,
        SelectedFeatureMatrix,
    )

    assert not issubclass(MatrixContinuousDense, ReducedDimensionalityMatrix)
    assert not issubclass(ReducedDimensionalityMatrix, SelectedFeatureMatrix)
    assert not issubclass(SelectedFeatureMatrix, ExpandedFeatureMatrix)


def test_tensor_repr_prefers_bound_alias_and_falls_back_when_unbound() -> None:
    from hypergoal.core.typesystem.base import (
        Categorical,
        Continuous,
        Dense,
        MatrixContinuousDense,
    )
    from hypergoal.core.typesystem.base import Tensor, VectorCategorical

    assert repr(MatrixContinuousDense) == "MatrixContinuousDense"
    assert repr(VectorCategorical) == "VectorCategorical"
    assert repr(Tensor[2, Continuous, Dense]) == "MatrixContinuousDense"
    assert repr(Tensor[1, Categorical, Dense]) == "VectorCategorical"
    assert repr(Tensor[2, Categorical, None]) == "Tensor[2, Categorical, None]"


def test_first_bound_tensor_alias_wins_for_shared_specialization() -> None:
    from hypergoal.core.typesystem.base import (
        Continuous,
        DenseMatrix,
        MatrixContinuousDense,
    )

    assert DenseMatrix[Continuous] is MatrixContinuousDense
    assert repr(DenseMatrix[Continuous]) == "MatrixContinuousDense"
