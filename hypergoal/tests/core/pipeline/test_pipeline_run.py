import pytest
from typing import cast


def test_pipeline_run_resolves_exact_and_subtype_matches() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.pipeline import Pipeline
    from hypergoal.types import (
        MatrixContinuous,
        MatrixContinuousDense,
        VectorCategorical,
    )

    class ProduceDense(AlgorithmBase):
        def run(self, X: MatrixContinuous) -> MatrixContinuousDense:
            return X  # type: ignore[return-value]

    class ConsumeDense(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            return [0]  # type: ignore[return-value]

    pipe = Pipeline([ProduceDense(), ConsumeDense()])
    data = pipe.run(root_values={MatrixContinuousDense: [[1.0]]})
    assert data[VectorCategorical] == [0]


def test_pipeline_run_raises_on_missing_required_input() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.pipeline import Pipeline
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    class NeedsX(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            return [0]  # type: ignore[return-value]

    pipe = Pipeline([NeedsX()])
    with pytest.raises(TypeError, match="Cannot find compatible input value"):
        pipe.run(root_values={})


def test_pipeline_run_raises_on_ambiguous_resolution() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.pipeline import Pipeline
    from hypergoal.types import (
        MatrixContinuous,
        MatrixContinuousDense,
        MatrixContinuousSparse,
    )

    class NeedsGeneral(AlgorithmBase):
        def run(self, X: MatrixContinuous) -> MatrixContinuous:
            return X  # type: ignore[return-value]

    pipe = Pipeline([NeedsGeneral()])

    # Both candidates satisfy MatrixContinuous, but are incomparable -> ambiguous.
    with pytest.raises(TypeError, match="Ambiguous input resolution"):
        pipe.run(
            root_values={
                MatrixContinuousDense: object(),
                MatrixContinuousSparse: object(),
            }
        )


def test_pipeline_run_collapses_refined_tensor_family_candidates() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.pipeline import Pipeline
    from hypergoal.types import (
        ExpandedFeatureMatrix,
        MatrixContinuousDense,
        ReducedDimensionalityMatrix,
    )

    class NeedsDense(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
            return X  # type: ignore[return-value]

    from_base = object()
    from_reduced = object()
    from_expanded = object()

    pipe = Pipeline([NeedsDense()])
    out = pipe.run(
        root_values={
            MatrixContinuousDense: from_base,
            ReducedDimensionalityMatrix: from_reduced,
            ExpandedFeatureMatrix: from_expanded,
        }
    )
    assert out[MatrixContinuousDense] is from_expanded


def test_pipeline_target_values_do_not_satisfy_non_target_inputs() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.pipeline import Pipeline
    from hypergoal.types import Target, VectorCategorical

    class NeedsPred(AlgorithmBase):
        def run(self, y: VectorCategorical) -> VectorCategorical:
            return y

    pipe = Pipeline([NeedsPred()])
    with pytest.raises(TypeError, match="Cannot find compatible input value"):
        pipe.run(root_values={Target[VectorCategorical]: [1, 0, 1]})


def test_pipeline_run_collapses_equivalent_semantic_candidates() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.pipeline import Pipeline
    from hypergoal.types import Document, Seq

    class DuplicateSeqDocument(Seq):
        __internal_type__ = Document

        @classmethod
        def _match(cls, x: object) -> bool:
            if not isinstance(x, (list, tuple)):
                return False
            return all(isinstance(elem, Document) for elem in x)

        @classmethod
        def _conforms(cls, other: type) -> bool:
            if not issubclass(other, Seq):
                return False
            if other is Seq:
                return True
            other_seq = cast(type[Seq], other)
            return issubclass(cls.__internal_type__, other_seq.__internal_type__)

    class NeedsDocs(AlgorithmBase):
        def run(self, X: Seq[Document]) -> Seq[Document]:
            return X

    pipe = Pipeline([NeedsDocs()])
    roots = {
        Seq[Document]: ["from_root"],
        DuplicateSeqDocument: ["from_equivalent_duplicate"],
    }
    out = pipe.run(root_values=roots)
    assert out[Seq[Document]] == ["from_equivalent_duplicate"]
