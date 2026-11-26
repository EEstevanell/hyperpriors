"""Built-in clustering metrics.

These metrics require scikit-learn at execution time, but import it lazily so the registry can be
populated without the dependency installed.
"""

from __future__ import annotations

from hypergoal.metrics.decorator import metric
from hypergoal.types import MatrixContinuous, VectorCategorical


def _require_sklearn() -> None:
    try:
        import sklearn  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Clustering metrics require scikit-learn. Install it (e.g., `pip install scikit-learn`)."
        ) from e


@metric(maximize=True)
def silhouette(X: MatrixContinuous, labels: VectorCategorical) -> float:
    _require_sklearn()
    from sklearn.metrics import silhouette_score  # type: ignore[import-not-found]

    return float(silhouette_score(X, labels))


@metric(maximize=True)
def calinski_harabasz(X: MatrixContinuous, labels: VectorCategorical) -> float:
    _require_sklearn()
    from sklearn.metrics import calinski_harabasz_score  # type: ignore[import-not-found]

    return float(calinski_harabasz_score(X, labels))


@metric(maximize=False)
def davies_bouldin(X: MatrixContinuous, labels: VectorCategorical) -> float:
    _require_sklearn()
    from sklearn.metrics import davies_bouldin_score  # type: ignore[import-not-found]

    return float(davies_bouldin_score(X, labels))
