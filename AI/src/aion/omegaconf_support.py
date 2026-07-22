"""Compose Aion model configs with OmegaConf YAML and dotlist overrides."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from aion.config import ModelConfig, validate_model_config_data

__all__ = [
    "OMEGACONF_DISTRIBUTION_NAME",
    "OMEGACONF_FEATURES",
    "OmegaConfRuntimeInfo",
    "compose_model_config_with_omegaconf",
    "format_omegaconf_config_summary",
    "omegaconf_runtime_info",
]

OMEGACONF_DISTRIBUTION_NAME = "omegaconf"
OMEGACONF_FEATURES = (
    "YAML hierarchy",
    "dotlist CLI overrides",
    "multi-source merge",
    "variable interpolation",
    "missing mandatory values",
    "Pydantic validation boundary",
)
MODEL_CONFIG_FIELD_NAMES = frozenset(model_field.name for model_field in fields(ModelConfig))


@dataclass(frozen=True, slots=True)
class OmegaConfRuntimeInfo:
    """Describe OmegaConf availability and Aion's config bridge."""

    version: str | None
    features: tuple[str, ...]
    compose_command: str


def omegaconf_runtime_info() -> OmegaConfRuntimeInfo:
    """Return OmegaConf package status and Aion's config command."""

    return OmegaConfRuntimeInfo(
        version=_installed_distribution_version(OMEGACONF_DISTRIBUTION_NAME),
        features=OMEGACONF_FEATURES,
        compose_command=(
            "aion compose-model-config --config configs/model.yaml "
            "--override model.experts_per_token=2"
        ),
    )


def format_omegaconf_config_summary(info: OmegaConfRuntimeInfo | None = None) -> str:
    """Format OmegaConf YAML and dotlist readiness for doctor and GUI."""

    current = info or omegaconf_runtime_info()
    return "\n".join(
        [
            "OmegaConf ModelConfig Composition:",
            f"Distribution: {OMEGACONF_DISTRIBUTION_NAME}",
            f"Installiert: {'ja' if current.version else 'nein'}",
            f"Version: {current.version or 'nicht gefunden'}",
            f"Features: {', '.join(current.features)}",
            f"ModelConfig-Compose: {current.compose_command}",
            "Aion-Umsetzung: YAML-Datei + dotlist Overrides werden mit OmegaConf "
            "gemerged, Interpolationen aufgeloest und anschliessend ueber die "
            "strikte Pydantic ModelConfig validiert.",
        ]
    )


def compose_model_config_with_omegaconf(
    *,
    config_path: Path | None = None,
    overrides: Sequence[str] = (),
) -> ModelConfig:
    """Compose a ModelConfig from OmegaConf YAML plus dotlist overrides."""

    try:
        configs: list[Any] = [OmegaConf.create({"model": asdict(ModelConfig())})]
        if config_path is not None:
            configs.append(_load_model_config_yaml(config_path))
        if overrides:
            override_config = OmegaConf.from_dotlist(_normalize_model_dotlist(overrides))
            _raise_for_missing_values(override_config, "Overrides")
            configs.append(override_config)

        merged = OmegaConf.merge(*configs)
        container = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    except (OSError, OmegaConfBaseException) as exc:
        raise ValueError(f"OmegaConf ModelConfig ungueltig: {exc}") from exc

    if not isinstance(container, Mapping):
        raise ValueError("OmegaConf ModelConfig muss ein Mapping ergeben.")

    model_section = container.get("model", container)
    if not isinstance(model_section, Mapping):
        raise ValueError("OmegaConf ModelConfig braucht einen Mapping-Abschnitt `model`.")

    return validate_model_config_data(_string_key_mapping(model_section))


def _load_model_config_yaml(config_path: Path) -> Any:
    loaded = OmegaConf.load(str(config_path))
    _raise_for_missing_values(loaded, str(config_path))
    raw = OmegaConf.to_container(loaded, resolve=False)
    if isinstance(raw, Mapping) and "model" not in raw and _looks_like_model_config(raw):
        return OmegaConf.create({"model": raw})
    return loaded


def _raise_for_missing_values(config: Any, context: str) -> None:
    missing_keys = sorted(OmegaConf.missing_keys(config))
    if missing_keys:
        missing = ", ".join(missing_keys)
        raise ValueError(f"OmegaConf ModelConfig enthaelt Pflichtwerte in {context}: {missing}")


def _normalize_model_dotlist(overrides: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    for override in overrides:
        key, separator, raw_value = override.partition("=")
        if not separator:
            raise ValueError(f"OmegaConf-Override braucht key=value: {override!r}")
        stripped_key = key.strip()
        if stripped_key in MODEL_CONFIG_FIELD_NAMES:
            normalized.append(f"model.{stripped_key}={raw_value}")
        else:
            normalized.append(override)
    return normalized


def _looks_like_model_config(raw: Mapping[Any, Any]) -> bool:
    return any(isinstance(key, str) and key in MODEL_CONFIG_FIELD_NAMES for key in raw)


def _string_key_mapping(raw: Mapping[Any, Any]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"OmegaConf ModelConfig nutzt keinen String-Schluessel: {key!r}")
        result[key] = value
    return result


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
