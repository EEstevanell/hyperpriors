from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import pytest

from hypergoal.api.pipeline_codec import (
    PIPELINE_SPEC_SCHEMA_VERSION,
    PipelineCodec,
    PipelineSpec,
    PipelineStepSpec,
)
from hypergoal.core.algorithms import Algorithm, AlgorithmBase
from hypergoal.core.pipeline import Pipeline
from hypergoal.types import Vector


class ScaleVector(AlgorithmBase):
    def __init__(self, factor: float = 1.0) -> None:
        self.factor = float(factor)

    def run(self, x: Vector) -> Vector:
        return [float(value) * self.factor for value in cast(Sequence[float], x)]


class ShiftVector(AlgorithmBase):
    def __init__(self, offset: float = 0.0) -> None:
        self.offset = float(offset)

    def run(self, x: Vector) -> Vector:
        return [float(value) + self.offset for value in cast(Sequence[float], x)]


class WrappedVectorOp(AlgorithmBase):
    def __init__(self, inner: Algorithm) -> None:
        self.inner = inner

    def run(self, x: Vector) -> Vector:
        return cast(Vector, self.inner.run(x))


def _run_pipeline(pipeline: Pipeline, values: list[float]) -> list[float]:
    payload = pipeline.eval().run(root_values={Vector: values})
    return [float(v) for v in cast(Sequence[float], payload[Vector])]


def test_pipeline_codec_round_trip_preserves_behavior() -> None:
    pipeline = Pipeline(steps=[ScaleVector(factor=2.0), ShiftVector(offset=1.5)])

    spec = PipelineCodec.to_spec(pipeline)

    assert spec.schema_version == PIPELINE_SPEC_SCHEMA_VERSION
    assert [step.name for step in spec.steps] == ["ScaleVector", "ShiftVector"]

    restored = PipelineCodec.from_spec(spec)
    assert _run_pipeline(restored, [1.0, 2.0, 3.0]) == [3.5, 5.5, 7.5]


def test_pipeline_codec_round_trip_supports_nested_algorithm_params() -> None:
    pipeline = Pipeline(steps=[WrappedVectorOp(inner=ScaleVector(factor=3.0))])

    spec = PipelineCodec.to_spec(pipeline)
    restored = PipelineCodec.from_spec(spec)

    assert _run_pipeline(restored, [1.0, 2.0]) == [3.0, 6.0]


def test_pipeline_codec_rejects_unknown_algorithms() -> None:
    spec = PipelineSpec(
        schema_version=PIPELINE_SPEC_SCHEMA_VERSION,
        steps=[
            PipelineStepSpec(
                module="hypergoal.tests.api.does_not_exist",
                name="Nope",
                params={},
            )
        ],
    )

    with pytest.raises(ValueError, match="Unknown algorithm"):
        PipelineCodec.from_spec(spec)


def test_pipeline_codec_rejects_invalid_schema_version() -> None:
    spec = PipelineSpec(
        schema_version="hypergoal.pipeline_spec.v0",
        steps=[
            PipelineStepSpec(
                module=ScaleVector.__module__,
                name=ScaleVector.__qualname__,
                params={"factor": 1.0},
            )
        ],
    )

    with pytest.raises(ValueError, match="schema_version"):
        PipelineCodec.from_spec(spec)


def test_pipeline_codec_rejects_invalid_constructor_parameters() -> None:
    spec = PipelineSpec(
        schema_version=PIPELINE_SPEC_SCHEMA_VERSION,
        steps=[
            PipelineStepSpec(
                module=ScaleVector.__module__,
                name=ScaleVector.__qualname__,
                params={"unknown_param": 1.0},
            )
        ],
    )

    with pytest.raises(ValueError, match="Invalid constructor parameters"):
        PipelineCodec.from_spec(spec)


def test_pipeline_codec_rejects_malformed_pipeline_json_payload() -> None:
    with pytest.raises(ValueError, match="pipeline_json.algorithms"):
        PipelineCodec.spec_from_pipeline_json({})


def test_pipeline_codec_preserves_constructor_domain_tfidf_ngram_label() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._generated import TfidfVectorizer

    pipeline = Pipeline(steps=[TfidfVectorizer(ngram_range="bigram")])

    spec = PipelineCodec.to_spec(pipeline)

    assert spec.steps[0].params["ngram_range"] == "bigram"

    restored = PipelineCodec.from_spec(spec)
    restored_step = restored.steps[0]
    assert isinstance(restored_step, TfidfVectorizer)
    assert restored_step._constructor_kwargs["ngram_range"] == "bigram"
    assert restored_step._model_kwargs["ngram_range"] == (1, 2)


def test_pipeline_codec_preserves_constructor_domain_count_ngram_label() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._generated import CountVectorizer

    pipeline = Pipeline(steps=[CountVectorizer(ngram_range="trigram")])

    spec = PipelineCodec.to_spec(pipeline)

    assert spec.steps[0].params["ngram_range"] == "trigram"

    restored = PipelineCodec.from_spec(spec)
    restored_step = restored.steps[0]
    assert isinstance(restored_step, CountVectorizer)
    assert restored_step._constructor_kwargs["ngram_range"] == "trigram"
    assert restored_step._model_kwargs["ngram_range"] == (1, 3)


def test_pipeline_codec_normalizes_legacy_vectorizer_ngram_range_lists() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._generated import TfidfVectorizer

    spec = PipelineSpec(
        schema_version=PIPELINE_SPEC_SCHEMA_VERSION,
        steps=[
            PipelineStepSpec(
                module="hypergoal_sklearn._generated",
                name="TfidfVectorizer",
                params={"ngram_range": [1, 2]},
            )
        ],
    )

    restored = PipelineCodec.from_spec(spec)
    restored_step = restored.steps[0]

    assert isinstance(restored_step, TfidfVectorizer)
    assert restored_step._constructor_kwargs["ngram_range"] == "bigram"
    assert restored_step._model_kwargs["ngram_range"] == (1, 2)
    assert PipelineCodec.to_spec(restored).steps[0].params["ngram_range"] == "bigram"


def test_pipeline_codec_rejects_unsupported_legacy_vectorizer_ngram_range_lists() -> (
    None
):
    pytest.importorskip("sklearn")

    spec = PipelineSpec(
        schema_version=PIPELINE_SPEC_SCHEMA_VERSION,
        steps=[
            PipelineStepSpec(
                module="hypergoal_sklearn._generated",
                name="CountVectorizer",
                params={"ngram_range": [2, 4]},
            )
        ],
    )

    with pytest.raises(ValueError, match="Unsupported legacy ngram_range"):
        PipelineCodec.from_spec(spec)


def test_pipeline_codec_normalizes_nested_legacy_tfidf_vectorizer_ngram_range_lists() -> (
    None
):
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._generated import TfidfVectorizer

    spec = PipelineSpec(
        schema_version=PIPELINE_SPEC_SCHEMA_VERSION,
        steps=[
            PipelineStepSpec(
                module=WrappedVectorOp.__module__,
                name=WrappedVectorOp.__qualname__,
                params={
                    "inner": {
                        "algorithm": "hypergoal_sklearn._generated.TfidfVectorizer",
                        "params": {"ngram_range": [1, 3]},
                    }
                },
            )
        ],
    )

    restored = PipelineCodec.from_spec(spec)
    restored_step = cast(WrappedVectorOp, restored.steps[0])

    assert isinstance(restored_step.inner, TfidfVectorizer)
    assert restored_step.inner._constructor_kwargs["ngram_range"] == "trigram"
    assert restored_step.inner._model_kwargs["ngram_range"] == (1, 3)


def test_pipeline_codec_spec_from_pipeline_json_normalizes_nested_legacy_vectorizer_lists() -> (
    None
):
    pytest.importorskip("sklearn")

    payload = {
        "algorithms": [
            {
                "module": WrappedVectorOp.__module__,
                "name": WrappedVectorOp.__qualname__,
                "params": {
                    "inner": {
                        "algorithm": "hypergoal_sklearn._generated.CountVectorizer",
                        "params": {"ngram_range": [1, 2]},
                    }
                },
            }
        ]
    }

    spec = PipelineCodec.spec_from_pipeline_json(payload)
    nested = cast(dict[str, object], spec.steps[0].params["inner"])
    nested_params = cast(dict[str, object], nested["params"])

    assert nested_params["ngram_range"] == "bigram"

    restored = PipelineCodec.from_spec(spec)
    restored_step = cast(WrappedVectorOp, restored.steps[0])

    assert restored_step.inner._constructor_kwargs["ngram_range"] == "bigram"
    assert restored_step.inner._model_kwargs["ngram_range"] == (1, 2)


def test_pipeline_codec_rejects_unsupported_nested_legacy_vectorizer_ngram_range_lists() -> (
    None
):
    pytest.importorskip("sklearn")

    spec = PipelineSpec(
        schema_version=PIPELINE_SPEC_SCHEMA_VERSION,
        steps=[
            PipelineStepSpec(
                module=WrappedVectorOp.__module__,
                name=WrappedVectorOp.__qualname__,
                params={
                    "inner": {
                        "algorithm": "hypergoal_sklearn._generated.CountVectorizer",
                        "params": {"ngram_range": [2, 4]},
                    }
                },
            )
        ],
    )

    with pytest.raises(ValueError, match="Unsupported legacy ngram_range"):
        PipelineCodec.from_spec(spec)
