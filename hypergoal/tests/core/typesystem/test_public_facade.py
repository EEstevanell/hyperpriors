def test_public_facade_exports_and_list_types() -> None:
    from hypergoal import types as hg_types

    names = hg_types.list_types()
    assert names == sorted(names)

    # Minimal contract used by API examples.
    required = {
        "Text",
        "Document",
        "Sentence",
        "Word",
        "Token",
        "NormalizedToken",
        "Seq",
        "Tensor",
        "Vector",
        "VectorContinuous",
        "VectorCategorical",
        "Matrix",
        "MatrixContinuous",
        "MatrixContinuousDense",
        "MatrixContinuousSparse",
        "DenseMatrix",
        "SparseMatrix",
        "ReducedDimensionalityMatrix",
        "SelectedFeatureMatrix",
        "ExpandedFeatureMatrix",
        "TokenSeq",
        "NormalizedTokenSeq",
        "NormalizedDocumentSeq",
        "TokenFeatureSeq",
    }
    assert required.issubset(set(names))
