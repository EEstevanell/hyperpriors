"""Search telemetry primitives."""

from hypergoal.observability.telemetry.aggregator import (
    SearchTelemetryAggregator,
    TelemetryIngestResult,
)
from hypergoal.observability.telemetry.config import (
    TelemetryConfig,
    TelemetryMode,
    TelemetrySink,
)
from hypergoal.observability.telemetry.dispatcher import (
    TelemetryDispatcher,
    TelemetrySinkError,
    build_telemetry_dispatcher,
)
from hypergoal.observability.telemetry.schema import TELEMETRY_SCHEMA_VERSION

__all__ = [
    "SearchTelemetryAggregator",
    "TELEMETRY_SCHEMA_VERSION",
    "TelemetryDispatcher",
    "TelemetryConfig",
    "TelemetryIngestResult",
    "TelemetryMode",
    "TelemetrySinkError",
    "TelemetrySink",
    "build_telemetry_dispatcher",
]
