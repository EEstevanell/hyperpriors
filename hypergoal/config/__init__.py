"""Project/user configuration and secret-reference resolution helpers."""

from hypergoal.config.paths import (
    ConfigPaths,
    build_config_paths,
    discover_project_root,
)
from hypergoal.config.resolver import (
    ConfigOrigin,
    ResolvedConfig,
    ResolvedConfigEntry,
    ResolutionScope,
    resolve_config,
    resolved_config_export_payload,
)
from hypergoal.config.schema import (
    CONFIG_SCHEMA_VERSION,
    ConfigKeySpec,
    ConfigValidationError,
    VIRTUAL_API_KEY,
    cli_config_keys,
    coerce_config_value,
    default_config_values,
    environment_variable_for_key,
    is_secret_reference_key,
    is_virtual_config_key,
    known_config_keys,
)
from hypergoal.config.store import (
    initialize_config_file,
    load_config_values,
    set_config_value,
    unset_config_key,
    write_config_values,
)

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "ConfigKeySpec",
    "ConfigOrigin",
    "ConfigPaths",
    "ConfigValidationError",
    "ResolutionScope",
    "ResolvedConfig",
    "ResolvedConfigEntry",
    "VIRTUAL_API_KEY",
    "build_config_paths",
    "cli_config_keys",
    "coerce_config_value",
    "default_config_values",
    "discover_project_root",
    "environment_variable_for_key",
    "initialize_config_file",
    "is_secret_reference_key",
    "is_virtual_config_key",
    "known_config_keys",
    "load_config_values",
    "resolve_config",
    "resolved_config_export_payload",
    "set_config_value",
    "unset_config_key",
    "write_config_values",
]
