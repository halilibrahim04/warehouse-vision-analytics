"""YAML loader and Pydantic validator for Warehouse Vision Analytics configs."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from warehouse_vision.contracts.models import PipelineConfig

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when a YAML configuration file cannot be read or fails validation."""


def expand_env_vars(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand `${VAR}` and `${VAR:-default}` placeholders in config structures."""
    lookup = os.environ if env is None else env

    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_value = match.group(2)
            if var_name in lookup:
                return lookup[var_name]
            if default_value is not None:
                return default_value
            raise ConfigError(f"Environment variable '{var_name}' is not set and has no default")

        return _ENV_VAR_PATTERN.sub(_replace, value)

    if isinstance(value, list):
        return [expand_env_vars(item, env=lookup) for item in value]

    if isinstance(value, dict):
        return {key: expand_env_vars(val, env=lookup) for key, val in value.items()}

    return value


def resolve_config_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a potentially relative path against `base_dir` without mutating absolute paths."""
    candidate = Path(raw_path)
    if candidate.is_absolute() or base_dir is None:
        return candidate
    return (base_dir / candidate).resolve()


def validate_config_dict(
    data: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> PipelineConfig:
    """Validate an in-memory configuration dictionary into a `PipelineConfig`."""
    if not isinstance(data, Mapping):
        raise ConfigError("Configuration payload must be a YAML mapping at the root level")

    expanded = expand_env_vars(dict(data), env=env)
    try:
        return PipelineConfig.model_validate(expanded)
    except ValidationError as exc:
        raise ConfigError(f"Invalid pipeline configuration:\n{exc}") from exc


def load_config(
    config_path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
) -> PipelineConfig:
    """Load and validate a `PipelineConfig` from a YAML file on disk."""
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read configuration file '{path}': {exc}") from exc

    try:
        loaded = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in '{path}': {exc}") from exc

    if not isinstance(loaded, Mapping):
        raise ConfigError(
            f"Configuration file '{path}' must contain a YAML mapping, got {type(loaded).__name__}"
        )

    return validate_config_dict(loaded, env=env)
