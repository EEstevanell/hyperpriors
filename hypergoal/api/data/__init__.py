"""API-layer data normalization utilities.

The API layer owns user-facing data adapters and normalizes raw user inputs into HyperGOAL's
internal `DataSource` representation.
"""

from __future__ import annotations

from hypergoal.api.data.normalize import (  # noqa: F401
    ColumnFitData,
    DatasetFitData,
    ParsedFitData,
    parse_fit_data,
    to_arrow_datasource,
)

__all__ = [
    "ColumnFitData",
    "DatasetFitData",
    "ParsedFitData",
    "parse_fit_data",
    "to_arrow_datasource",
]
