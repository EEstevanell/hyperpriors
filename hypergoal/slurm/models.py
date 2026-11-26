"""Typed data models for SLURM profile resolution and command execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class SlurmSettings:
    """Fully-resolved SLURM settings used by runtime operations."""

    partition: str
    time: str
    memory: str
    gpus: int
    cpus_per_task: int
    nodes: int
    ntasks_per_node: int
    conda_executable: str
    conda_env: str | None
    conda_prefix: str | None
    qos: str | None = None
    account: str | None = None
    constraint: str | None = None
    nodelist: str | None = None
    output: str | None = None
    error: str | None = None
    device_policy: str | None = None
    visible_devices: tuple[int, ...] | None = None
    enforce_visible_devices: bool = False
    required_env: tuple[str, ...] = ()
    status_interval_s: int = 10

    def to_dict(self) -> dict[str, object]:
        """Return deterministic dictionary representation."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResolvedSlurmSettings:
    """Resolved settings plus per-key source provenance."""

    profile_name: str
    settings: SlurmSettings
    origins: Mapping[str, str]
