import inspect

import pytest


from hypergoal.types import MatrixContinuousDense, VectorCategorical


def test_algorithm_base_introspection_input_and_output_types() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.types import MatrixContinuousDense, Target, VectorCategorical

    class MyAlg(AlgorithmBase):
        def run(
            self,
            X: MatrixContinuousDense,
            y: Target[VectorCategorical],
        ) -> VectorCategorical:
            raise NotImplementedError

    assert MyAlg.input_types() == (MatrixContinuousDense, Target[VectorCategorical])
    assert MyAlg.input_args() == ("X", "y")
    assert MyAlg.output_type() is VectorCategorical


def test_algorithm_base_resolves_string_annotations() -> None:
    from hypergoal.core.algorithms import AlgorithmBase

    class MyAlg(AlgorithmBase):
        def run(self, X: "MatrixContinuousDense") -> "VectorCategorical":
            raise NotImplementedError

    assert MyAlg.input_types() == (MatrixContinuousDense,)
    assert MyAlg.output_type() is VectorCategorical


def test_algorithm_base_output_type_requires_return_annotation() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.types import MatrixContinuousDense

    class NoReturn(AlgorithmBase):
        def run(self, X: MatrixContinuousDense):  # noqa: ANN201
            raise NotImplementedError

    with pytest.raises(TypeError, match="return annotation"):
        NoReturn.output_type()


def test_algorithm_base_requires_parameter_annotations() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.types import MatrixContinuousDense

    class MissingParamAnn(AlgorithmBase):
        def run(self, X) -> MatrixContinuousDense:  # noqa: ANN001
            raise NotImplementedError

    with pytest.raises(TypeError, match="must declare a type annotation"):
        MissingParamAnn.input_types()


def test_algorithm_base_is_compatible_with_semantic_subtyping() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.types import (
        MatrixContinuous,
        MatrixContinuousDense,
        VectorCategorical,
    )

    class NeedsMatrixContinuous(AlgorithmBase):
        def run(self, X: MatrixContinuous) -> VectorCategorical:
            raise NotImplementedError

    assert NeedsMatrixContinuous.is_compatible_with([MatrixContinuousDense])
    assert not NeedsMatrixContinuous.is_compatible_with([])


def test_algorithm_base_is_compatible_with_requires_all_inputs() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.types import (
        MatrixContinuousDense,
        VectorCategorical,
        VectorContinuous,
    )

    class NeedsTwoInputs(AlgorithmBase):
        def run(
            self,
            X: MatrixContinuousDense,
            z: VectorContinuous,
        ) -> VectorCategorical:
            raise NotImplementedError

    assert NeedsTwoInputs.is_compatible_with([MatrixContinuousDense, VectorContinuous])
    assert not NeedsTwoInputs.is_compatible_with([MatrixContinuousDense])


def test_algorithm_base_input_types_excludes_self() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    class MyAlg(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    sig = inspect.signature(MyAlg.run)
    assert "self" in sig.parameters
    assert MyAlg.input_args() == ("X",)
