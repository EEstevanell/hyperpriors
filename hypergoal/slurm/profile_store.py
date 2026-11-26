"""Filesystem loaders for repository and user SLURM profile files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tomllib

from hypergoal.slurm.schema import SlurmSchemaError, normalize_profile_payload


class SlurmProfileStoreError(ValueError):
    """Raised when profile files cannot be loaded."""


def load_base_profile(path: Path) -> Mapping[str, object]:
    """Load the repository base profile TOML file."""

    profile = _load_profile_file(path)
    return normalize_profile_payload(payload=profile, source_name=str(path))


def load_user_profiles(profile_dir: Path) -> Mapping[str, Mapping[str, object]]:
    """Load user profile TOML files from a profile directory."""

    if not profile_dir.exists():
        return {}
    if not profile_dir.is_dir():
        raise SlurmProfileStoreError(
            f"Profile directory is not a directory: {profile_dir}."
        )

    loaded: dict[str, Mapping[str, object]] = {}
    for path in sorted(profile_dir.glob("*.toml")):
        profile_name = path.stem
        payload = _load_profile_file(path)
        try:
            normalized = normalize_profile_payload(
                payload=payload,
                source_name=f"profile:{profile_name}",
            )
        except SlurmSchemaError as exc:
            raise SlurmProfileStoreError(str(exc)) from exc
        loaded[profile_name] = normalized

    return loaded


def _load_profile_file(path: Path) -> dict[str, object]:
    if not path.exists():
        raise SlurmProfileStoreError(f"Profile file does not exist: {path}.")

    try:
        with path.open("rb") as fh:
            payload = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise SlurmProfileStoreError(f"Invalid TOML at {path}: {exc}.") from exc

    if not isinstance(payload, dict):
        raise SlurmProfileStoreError(f"Profile payload must be a TOML object: {path}.")

    normalized: dict[str, object] = {}
    for key, value in payload.items():
        normalized[key] = value
    return normalized
