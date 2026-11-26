"""SLURM command/profile integration package for HyperGOAL."""

from hypergoal.slurm.models import ResolvedSlurmSettings, SlurmSettings
from hypergoal.slurm.resolver import SlurmResolutionError, resolve_slurm_settings

__all__ = [
    "ResolvedSlurmSettings",
    "SlurmResolutionError",
    "SlurmSettings",
    "resolve_slurm_settings",
]
