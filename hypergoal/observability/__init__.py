"""Observability interfaces and default implementations.

This package provides:
- `SearchObserver`: coarse-grained search lifecycle events.
- `EvaluationCallback`: fine-grained training/CV events inside an evaluation worker.

Both interfaces are designed to be injected and composed without polluting core logic.
"""

from __future__ import annotations

from hypergoal.observability.callbacks import (
    EvaluationCallback,
    EvaluationCallbackConfig,
    NullCallback,
    NullCallbackConfig,
    TrainingLoggingCallback,
    TrainingLoggingCallbackConfig,
    build_callback,
    combine_callbacks,
)
from hypergoal.observability.events import RunEvent
from hypergoal.observability.model_probabilities_observer import (
    ModelProbabilitiesArtifactObserver,
)
from hypergoal.observability.sampling_summary_observer import (
    SamplingSummaryArtifactObserver,
)
from hypergoal.observability.observers import (
    LoggingObserver,
    NullObserver,
    SearchObserver,
    combine_observers,
)

__all__ = [
    # Protocols
    "SearchObserver",
    "RunEvent",
    "EvaluationCallback",
    # Observers
    "LoggingObserver",
    "NullObserver",
    "ModelProbabilitiesArtifactObserver",
    "SamplingSummaryArtifactObserver",
    "combine_observers",
    # Callbacks
    "TrainingLoggingCallback",
    "NullCallback",
    "EvaluationCallbackConfig",
    "TrainingLoggingCallbackConfig",
    "NullCallbackConfig",
    "build_callback",
    "combine_callbacks",
]
