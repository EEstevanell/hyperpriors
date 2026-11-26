import pytest


def test_data_schema_require_returns_field_spec() -> None:
    from hypergoal.core.data import DataSchema, FieldSpec
    from hypergoal.types import Target, Vector, VectorCategorical

    schema = DataSchema(
        fields={
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
            "pred": FieldSpec(name="pred", semantic_type=Vector),
        }
    )

    spec = schema.require("target")
    assert spec.name == "target"
    assert spec.semantic_type is Target[VectorCategorical]


def test_data_schema_require_unknown_field_raises_actionable_error() -> None:
    from hypergoal.core.data import DataSchema, FieldSpec
    from hypergoal.types import Vector

    schema = DataSchema(fields={"x": FieldSpec(name="x", semantic_type=Vector)})
    with pytest.raises(KeyError, match="Unknown field 'y'"):
        schema.require("y")


def test_field_spec_requires_semantic_type() -> None:
    from hypergoal.core.data import FieldSpec

    with pytest.raises(TypeError, match="SemanticType"):
        FieldSpec(name="x", semantic_type=int)  # type: ignore[arg-type]
