"""Public user-facing API.

The API layer is responsible for wiring and data normalization. We expose a minimal `AutoML`
entry point that can parse `fit()` inputs and normalize them into the internal `DataSource`
representation.
"""

from __future__ import annotations

from hypergoal.api.automl import AutoML, PreparedRun, SearchRun, SearchRunFailedError
from hypergoal.api.inference import PipelineCandidate, TrainedPipeline
from hypergoal.api.pipeline_codec import (
    PIPELINE_SPEC_SCHEMA_VERSION,
    PipelineCodec,
    PipelineSpec,
    PipelineStepSpec,
)
from hypergoal.api.run_config import (
    RunConfig,
    RunEvaluationConfig,
    RunHyperpriorsConfig,
    RunIOConfig,
    RunLLMConfig,
    RunLoggingConfig,
    RunSearchConfig,
)
from hypergoal.api.search_space import SearchSpace

__all__ = [
    "AutoML",
    "PreparedRun",
    "SearchRun",
    "SearchRunFailedError",
    "PipelineCandidate",
    "TrainedPipeline",
    "PipelineCodec",
    "PipelineSpec",
    "PipelineStepSpec",
    "PIPELINE_SPEC_SCHEMA_VERSION",
    "RunConfig",
    "RunEvaluationConfig",
    "RunHyperpriorsConfig",
    "RunIOConfig",
    "RunLLMConfig",
    "RunLoggingConfig",
    "RunSearchConfig",
    "SearchSpace",
]
