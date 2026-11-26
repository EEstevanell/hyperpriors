"""Catalog and planner for experiment-suite fanout workflows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
import tomllib

from hypergoal.examples.registry import get_example_spec
from hypergoal.examples.run_cli import validate_safe_replace_target

_SUITE_SCHEMA_VERSION = "v1"
_SUITES_PACKAGE = "hypergoal.experiments"


class ExperimentSuiteValidationError(ValueError):
    """Raised when an experiment selector or suite definition is invalid."""


@dataclass(frozen=True, slots=True)
class ExperimentSuiteTask:
    """One fully-expanded experiment task."""

    selector_leaf: str
    suite: str
    approach: str
    seed: int
    example_name: str
    profile_name: str
    required_env: tuple[str, ...]
    logical_run_id: str
    example_run_root: Path
    slurm_run_dir: Path
    slurm_stdout_path: Path
    slurm_stderr_path: Path
    payload_command: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize one planned task for CLI output."""

        return {
            "selector_leaf": self.selector_leaf,
            "suite": self.suite,
            "approach": self.approach,
            "seed": self.seed,
            "example_name": self.example_name,
            "profile_name": self.profile_name,
            "required_env": list(self.required_env),
            "logical_run_id": self.logical_run_id,
            "example_run_root": str(self.example_run_root),
            "slurm_run_dir": str(self.slurm_run_dir),
            "slurm_stdout_path": str(self.slurm_stdout_path),
            "slurm_stderr_path": str(self.slurm_stderr_path),
            "payload_command": list(self.payload_command),
        }


@dataclass(frozen=True, slots=True)
class _SuiteApproach:
    name: str
    example_name: str
    profile_name: str
    required_env: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _SuiteDefinition:
    name: str
    seeds: tuple[int, ...]
    approaches: tuple[_SuiteApproach, ...]


def plan_experiment_suite(
    selector: str,
    *,
    ignore_seeds: frozenset[int],
    project_root: Path,
    replace_existing: bool,
) -> list[ExperimentSuiteTask]:
    """Expand one selector into deterministic suite tasks."""

    suite_name, selected_approach = _parse_selector(selector)
    suite = _load_suite_definition(suite_name)
    _validate_ignored_seeds(ignore_seeds=ignore_seeds, supported_seeds=suite.seeds)

    selected_approaches = _select_approaches(
        suite=suite,
        requested_approach=selected_approach,
    )
    resolved_project_root = project_root.resolve(strict=False)

    tasks: list[ExperimentSuiteTask] = []
    for approach in selected_approaches:
        for seed in suite.seeds:
            if seed in ignore_seeds:
                continue

            task = _build_experiment_suite_task(
                suite=suite,
                approach=approach,
                seed=seed,
                project_root=resolved_project_root,
                replace_existing=replace_existing,
            )
            tasks.append(task)

    if not tasks:
        raise ExperimentSuiteValidationError(
            "No experiment tasks remain after applying --ignore-seeds."
        )
    return tasks


def resolve_experiment_run_id(
    logical_run_id: str,
    *,
    project_root: Path,
) -> ExperimentSuiteTask:
    """Resolve one canonical logical run id into its suite task metadata."""

    normalized_run_id = logical_run_id.strip()
    if not normalized_run_id:
        raise ExperimentSuiteValidationError("Unknown logical run id ''.")

    resolved_project_root = project_root.resolve(strict=False)
    for suite_name in _known_suite_names():
        suite = _load_suite_definition(suite_name)
        for approach in suite.approaches:
            for seed in suite.seeds:
                candidate_run_id = f"{suite.name}-{approach.name}-seed-{seed}"
                if candidate_run_id != normalized_run_id:
                    continue
                return _build_experiment_suite_task(
                    suite=suite,
                    approach=approach,
                    seed=seed,
                    project_root=resolved_project_root,
                    replace_existing=True,
                    validate_run_root=False,
                )

    raise ExperimentSuiteValidationError(f"Unknown logical run id {logical_run_id!r}.")


def _parse_selector(selector: str) -> tuple[str, str | None]:
    normalized_selector = selector.strip().strip("/")
    if not normalized_selector:
        raise ExperimentSuiteValidationError("Unknown selector ''.")

    parts = normalized_selector.split("/")
    if len(parts) == 1:
        return parts[0], None
    if len(parts) == 2 and all(part.strip() for part in parts):
        return parts[0], parts[1]

    raise ExperimentSuiteValidationError(
        f"Unknown selector {selector!r}. Select either <suite> or <suite>/<approach>."
    )


def _select_approaches(
    *,
    suite: _SuiteDefinition,
    requested_approach: str | None,
) -> tuple[_SuiteApproach, ...]:
    if requested_approach is None:
        return suite.approaches

    for approach in suite.approaches:
        if approach.name == requested_approach:
            return (approach,)

    known = ", ".join(f"{suite.name}/{approach.name}" for approach in suite.approaches)
    raise ExperimentSuiteValidationError(
        f"Unknown selector {suite.name}/{requested_approach!r}. Known selectors: {known}"
    )


def _build_payload_command(
    *,
    example_name: str,
    logical_run_id: str,
    example_run_root: Path,
    seed: int,
    replace_existing: bool,
) -> tuple[str, ...]:
    tokens = [
        "hypergoal",
        "examples",
        "run",
        example_name,
        "--run-id",
        logical_run_id,
        "--run-root",
        str(example_run_root),
    ]
    if replace_existing:
        tokens.append("--replace-existing")
    tokens.extend(["--", "--seed", str(seed)])
    return tuple(tokens)


def _validate_example_run_root(*, run_root: Path, replace_existing: bool) -> None:
    if not run_root.exists():
        return
    if not replace_existing:
        raise ExperimentSuiteValidationError(
            f"Run root already exists: {run_root}. Use --replace-existing to overwrite it."
        )
    try:
        validate_safe_replace_target(run_root)
    except ValueError as exc:
        raise ExperimentSuiteValidationError(str(exc)) from exc


def _build_experiment_suite_task(
    *,
    suite: _SuiteDefinition,
    approach: _SuiteApproach,
    seed: int,
    project_root: Path,
    replace_existing: bool,
    validate_run_root: bool = True,
) -> ExperimentSuiteTask:
    selector_leaf = f"{suite.name}/{approach.name}"
    example_run_root = (
        project_root
        / ".hypergoal"
        / "runs"
        / suite.name
        / approach.name
        / f"seed-{seed}"
    )
    if validate_run_root:
        _validate_example_run_root(
            run_root=example_run_root,
            replace_existing=replace_existing,
        )

    slurm_run_dir = (
        project_root
        / ".hypergoal"
        / "runs"
        / "slurm"
        / suite.name
        / approach.name
        / f"seed-{seed}"
    )
    logical_run_id = f"{suite.name}-{approach.name}-seed-{seed}"
    payload_command = _build_payload_command(
        example_name=approach.example_name,
        logical_run_id=logical_run_id,
        example_run_root=example_run_root,
        seed=seed,
        replace_existing=replace_existing,
    )
    return ExperimentSuiteTask(
        selector_leaf=selector_leaf,
        suite=suite.name,
        approach=approach.name,
        seed=seed,
        example_name=approach.example_name,
        profile_name=approach.profile_name,
        required_env=approach.required_env,
        logical_run_id=logical_run_id,
        example_run_root=example_run_root,
        slurm_run_dir=slurm_run_dir,
        slurm_stdout_path=slurm_run_dir / "logs" / "%j.out",
        slurm_stderr_path=slurm_run_dir / "logs" / "%j.err",
        payload_command=payload_command,
    )


def _validate_ignored_seeds(
    *,
    ignore_seeds: frozenset[int],
    supported_seeds: tuple[int, ...],
) -> None:
    unsupported = sorted(seed for seed in ignore_seeds if seed not in supported_seeds)
    if unsupported:
        joined = ", ".join(str(seed) for seed in unsupported)
        raise ExperimentSuiteValidationError(
            f"Unsupported ignored seed value(s): {joined}. "
            f"Supported seeds: {', '.join(str(seed) for seed in supported_seeds)}"
        )


@lru_cache(maxsize=None)
def _load_suite_definition(suite_name: str) -> _SuiteDefinition:
    suite_path = files(_SUITES_PACKAGE).joinpath("suites", f"{suite_name}.toml")
    try:
        raw_text = suite_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        known = ", ".join(_known_suite_names()) or "(none)"
        raise ExperimentSuiteValidationError(
            f"Unknown selector {suite_name!r}. Known suites: {known}"
        ) from exc

    data = tomllib.loads(raw_text)
    if not isinstance(data, dict):
        raise ExperimentSuiteValidationError(
            f"Suite definition for {suite_name!r} must be a TOML table."
        )

    schema_version = data.get("schema_version")
    if schema_version != _SUITE_SCHEMA_VERSION:
        raise ExperimentSuiteValidationError(
            f"Suite definition {suite_name!r} must declare "
            f"schema_version={_SUITE_SCHEMA_VERSION!r}."
        )

    suite_table = _require_mapping(data, "suite", suite_name=suite_name)
    actual_name = _require_string(suite_table, "name", suite_name=suite_name)
    if actual_name != suite_name:
        raise ExperimentSuiteValidationError(
            f"Suite definition file {suite_name!r} declared mismatched suite name "
            f"{actual_name!r}."
        )

    seeds = _parse_seed_list(suite_table.get("seeds"), suite_name=suite_name)
    approaches_table = _require_mapping(data, "approaches", suite_name=suite_name)
    approaches = tuple(
        _parse_approach(name=approach_name, raw=approach_raw, suite_name=suite_name)
        for approach_name, approach_raw in approaches_table.items()
    )
    if not approaches:
        raise ExperimentSuiteValidationError(
            f"Suite definition {suite_name!r} must declare at least one approach."
        )

    return _SuiteDefinition(name=actual_name, seeds=seeds, approaches=approaches)


def _parse_approach(
    *,
    name: str,
    raw: object,
    suite_name: str,
) -> _SuiteApproach:
    if not isinstance(raw, Mapping):
        raise ExperimentSuiteValidationError(
            f"Approach {suite_name}/{name} must be a TOML table."
        )
    example_name = _require_string(raw, "example", suite_name=suite_name)
    _validate_registered_example(
        suite_name=suite_name,
        approach_name=name,
        example_name=example_name,
    )
    return _SuiteApproach(
        name=name,
        example_name=example_name,
        profile_name=_require_string(raw, "profile", suite_name=suite_name),
        required_env=_parse_optional_string_list(
            raw.get("required_env"),
            suite_name=suite_name,
            approach_name=name,
            field_name="required_env",
        ),
    )


def _parse_seed_list(raw: object, *, suite_name: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise ExperimentSuiteValidationError(
            f"Suite definition {suite_name!r} must declare a non-empty seeds list."
        )

    seeds: list[int] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, int):
            raise ExperimentSuiteValidationError(
                f"Suite definition {suite_name!r} contains non-integer seed {item!r}."
            )
        if item in seen:
            raise ExperimentSuiteValidationError(
                f"Suite definition {suite_name!r} contains duplicate seed {item}."
            )
        seen.add(item)
        seeds.append(item)
    return tuple(seeds)


def _parse_optional_string_list(
    raw: object,
    *,
    suite_name: str,
    approach_name: str,
    field_name: str,
) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw:
        raise ExperimentSuiteValidationError(
            f"Approach {suite_name}/{approach_name} must declare {field_name!r} "
            "as a non-empty list of strings."
        )

    values: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ExperimentSuiteValidationError(
                f"Approach {suite_name}/{approach_name} must declare {field_name!r} "
                "as a non-empty list of strings."
            )
        values.append(item.strip())
    return tuple(values)


def _require_mapping(
    raw: Mapping[str, object],
    key: str,
    *,
    suite_name: str,
) -> Mapping[str, object]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise ExperimentSuiteValidationError(
            f"Suite definition {suite_name!r} must declare table [{key}]."
        )
    return value


def _require_string(
    raw: Mapping[str, object],
    key: str,
    *,
    suite_name: str,
) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ExperimentSuiteValidationError(
            f"Suite definition {suite_name!r} must declare non-empty string {key!r}."
        )
    return value.strip()


def _known_suite_names() -> tuple[str, ...]:
    suites_dir = files(_SUITES_PACKAGE).joinpath("suites")
    names: list[str] = []
    for candidate in suites_dir.iterdir():
        if candidate.name.endswith(".toml"):
            names.append(Path(candidate.name).stem)
    return tuple(sorted(names))


def _validate_registered_example(
    *,
    suite_name: str,
    approach_name: str,
    example_name: str,
) -> None:
    if get_example_spec(example_name) is not None:
        return

    raise ExperimentSuiteValidationError(
        "Suite definition "
        f"{suite_name!r} references unknown example {example_name!r} "
        f"for approach {approach_name!r}."
    )


__all__ = [
    "ExperimentSuiteTask",
    "ExperimentSuiteValidationError",
    "plan_experiment_suite",
    "resolve_experiment_run_id",
]
