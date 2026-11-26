"""Public semantic type imports.

This is the stable user-facing facade.
"""

from __future__ import annotations

from hypergoal.core.typesystem.base import (  # noqa: F401
    Chunktag,
    Categorical,
    Continuous,
    DenseMatrix,
    Discrete,
    Document,
    FeatureSet,
    GeneratedText,
    Matrix,
    MatrixContinuous,
    MatrixContinuousDense,
    MatrixContinuousSparse,
    NormalizedDocumentSeq,
    NormalizedToken,
    NormalizedTokenSeq,
    Postag,
    Prompt,
    ReducedDimensionalityMatrix,
    Sentence,
    SelectedFeatureMatrix,
    Seq,
    Sentiment,
    Sparse,
    SparseMatrix,
    Stem,
    Synset,
    Tensor,
    Token,
    TokenSeq,
    Target,
    Text,
    Vector,
    VectorCategorical,
    VectorContinuous,
    VectorDiscrete,
    Word,
    ExpandedFeatureMatrix,
    TokenFeatureSeq,
)

__all__ = [
    # Text hierarchy
    "Text",
    "Document",
    "Sentence",
    "Word",
    "Token",
    "NormalizedToken",
    "Stem",
    "Synset",
    "Postag",
    "Chunktag",
    "Sentiment",
    "FeatureSet",
    "Prompt",
    "GeneratedText",
    # Tensor types + aliases
    "Tensor",
    "Vector",
    "VectorContinuous",
    "VectorDiscrete",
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
    # Generic wrappers
    "Seq",
    "Target",
    # Flags (advanced; still part of core contract)
    "Continuous",
    "Categorical",
    "Discrete",
    "Sparse",
]


def list_types() -> list[str]:
    """Return a stable, sorted list of public semantic type names."""

    return sorted(__all__)
