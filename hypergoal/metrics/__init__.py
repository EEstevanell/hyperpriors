"""Metrics public API.

This package implements the metric registry/resolution system.
"""

from __future__ import annotations

from hypergoal.metrics.decorator import metric
from hypergoal.metrics.exceptions import (
    MetricError,
    MetricMismatchError,
    MetricTypeMismatchError,
    UnknownMetricError,
    UnregisteredMetricError,
)
from hypergoal.metrics.registry import METRIC_REGISTRY, MetricRegistry
from hypergoal.metrics.resolver import MetricResolver
from hypergoal.metrics.spec import MetricSpec
from hypergoal.metrics.validation import can_satisfy_type, validate_metric_satisfiable

# Built-in metrics (registered on import; implementations are dependency-light and lazy-import
# sklearn where needed).
from hypergoal.metrics.classification import (  # noqa: F401
    accuracy,
    f1_macro,
    f1_weighted,
    precision,
    recall,
)
from hypergoal.metrics.clustering import (  # noqa: F401
    calinski_harabasz,
    davies_bouldin,
    silhouette,
)
from hypergoal.metrics.regression import (  # noqa: F401
    mae,
    mse,
    r2,
    rmse,
)
from hypergoal.metrics.generation import (  # noqa: F401
    rouge1_f1,
    rouge2_f1,
    rouge_lsum_f1,
    sacrebleu,
    squad_exact_match,
    squad_token_f1,
)


def get_metric(name: str) -> MetricSpec:
    """Return a registered metric spec by name."""

    spec = METRIC_REGISTRY.get(name)
    if spec is None:
        raise UnknownMetricError(f"Unknown metric '{name}'.")
    return spec


__all__ = [
    # Core API
    "metric",
    "MetricSpec",
    "MetricRegistry",
    "METRIC_REGISTRY",
    "MetricResolver",
    "get_metric",
    # Validation helpers
    "can_satisfy_type",
    "validate_metric_satisfiable",
    # Exceptions
    "MetricError",
    "UnknownMetricError",
    "UnregisteredMetricError",
    "MetricMismatchError",
    "MetricTypeMismatchError",
    # Built-ins
    "accuracy",
    "f1_macro",
    "f1_weighted",
    "precision",
    "recall",
    "mse",
    "mae",
    "rmse",
    "r2",
    "silhouette",
    "calinski_harabasz",
    "davies_bouldin",
    "rouge1_f1",
    "rouge2_f1",
    "rouge_lsum_f1",
    "sacrebleu",
    "squad_exact_match",
    "squad_token_f1",
]
