import pickle

import pytest


def test_infer_text_types() -> None:
    from hypergoal.core.typesystem.base import Document, SemanticType, Sentence, Word

    assert SemanticType.infer("hello") is Word
    assert SemanticType.infer("hello world") is Sentence
    assert SemanticType.infer("Hello. World.") is Document


def test_pickle_roundtrip_seq_and_target() -> None:
    from hypergoal.core.typesystem.base import Seq, Target, Text, Word

    assert pickle.loads(pickle.dumps(Seq[Word])) is Seq[Word]
    assert pickle.loads(pickle.dumps(Target[Text])) is Target[Text]


def test_cloudpickle_roundtrip_seq_and_target() -> None:
    cloudpickle = pytest.importorskip("cloudpickle")

    from hypergoal.core.typesystem.base import Seq, Target, Text, Word

    assert cloudpickle.loads(cloudpickle.dumps(Seq[Word])) is Seq[Word]
    assert cloudpickle.loads(cloudpickle.dumps(Target[Text])) is Target[Text]


def test_pickle_roundtrip_tensor() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("scipy.sparse")

    from hypergoal.core.typesystem.base import Continuous, Dense, Tensor

    assert (
        pickle.loads(pickle.dumps(Tensor[2, Continuous, Dense]))
        is Tensor[2, Continuous, Dense]
    )


def test_cloudpickle_roundtrip_tensor() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("scipy.sparse")
    cloudpickle = pytest.importorskip("cloudpickle")

    from hypergoal.core.typesystem.base import Continuous, Dense, Tensor

    assert (
        cloudpickle.loads(cloudpickle.dumps(Tensor[2, Continuous, Dense]))
        is Tensor[2, Continuous, Dense]
    )
