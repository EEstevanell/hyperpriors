from __future__ import annotations

import pytest


def test_arrow_datasource_requires_schema_to_match_columns() -> None:
    from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
    from hypergoal.types import Vector

    schema = DataSchema(fields={"x": FieldSpec(name="x", semantic_type=Vector)})
    with pytest.raises(ValueError, match="schema/dataset column mismatch"):
        ArrowDataSource.from_dict({"not_x": [1, 2, 3]}, schema=schema)


def test_arrow_datasource_select_is_deterministic_and_preserves_schema() -> None:
    from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
    from hypergoal.types import Target, Vector, VectorCategorical

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=Vector),
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
        }
    )
    ds = ArrowDataSource.from_dict(
        {"input": [10, 11, 12, 13, 14], "target": [0, 1, 0, 1, 0]},
        schema=schema,
    )

    sub = ds.select([3, 1, 4])
    assert len(sub) == 3
    assert sub.schema is ds.schema
    assert sub[0]["input"] == 13
    assert sub[1]["input"] == 11
    assert list(sub.column("target")) == [1, 1, 0]


def test_arrow_datasource_save_and_load_roundtrip(tmp_path) -> None:
    from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
    from hypergoal.types import Target, Vector, VectorCategorical

    schema = DataSchema(
        fields={
            "input": FieldSpec(name="input", semantic_type=Vector),
            "target": FieldSpec(name="target", semantic_type=Target[VectorCategorical]),
        }
    )
    ds = ArrowDataSource.from_dict(
        {"input": [1, 2, 3], "target": [0, 1, 0]},
        schema=schema,
    )

    path = tmp_path / "ds"
    ds.save(path)

    loaded = ArrowDataSource.load(path, schema=schema)
    assert len(loaded) == len(ds)
    assert loaded.schema is schema
    assert loaded[0]["input"] == 1
    assert list(loaded.column("target")) == [0, 1, 0]


def test_in_memory_datasource_is_arrow_compatible() -> None:
    from hypergoal.core.data import DataSchema, FieldSpec, InMemoryDataSource
    from hypergoal.types import Vector

    schema = DataSchema(fields={"x": FieldSpec(name="x", semantic_type=Vector)})
    ds = InMemoryDataSource.from_dict({"x": [1, 2]}, schema=schema)
    assert ds.num_rows == 2
    assert ds.column_names == ["x"]
    assert list(ds.column("x")) == [1, 2]


def test_arrow_datasource_iter_yields_row_mappings_with_str_keys() -> None:
    from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
    from hypergoal.types import Vector

    schema = DataSchema(fields={"x": FieldSpec(name="x", semantic_type=Vector)})
    ds = ArrowDataSource.from_dict({"x": [1, 2]}, schema=schema)

    rows = list(ds)
    assert rows == [{"x": 1}, {"x": 2}]
    assert isinstance(ds[0], dict)
