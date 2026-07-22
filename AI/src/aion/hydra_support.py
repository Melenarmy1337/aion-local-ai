"""Hydra-inspired configuration composition helpers for Aion."""

from __future__ import annotations

import ast
import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata

from aion.config import ModelConfig, validate_model_config_data

__all__ = [
    "HYDRA_DISTRIBUTION_NAME",
    "HYDRA_STYLE_FEATURES",
    "HydraRuntimeInfo",
    "HydraStyleOverride",
    "apply_model_config_overrides",
    "expand_hydra_multirun_overrides",
    "format_hydra_config_summary",
    "hydra_runtime_info",
    "parse_hydra_override",
]

HYDRA_DISTRIBUTION_NAME = "hydra-core"
HYDRA_STYLE_FEATURES = (
    "hierarchical configuration",
    "command-line overrides",
    "config composition",
    "config groups",
    "multirun sweeps",
)


@dataclass(frozen=True, slots=True)
class HydraRuntimeInfo:
    """Describe Hydra availability and Aion's compatible config surface."""

    version: str | None
    features: tuple[str, ...]
    model_config_command: str


@dataclass(frozen=True, slots=True)
class HydraStyleOverride:
    """Represent one Hydra-style key=value override."""

    key_path: tuple[str, ...]
    value: object
    raw: str


def hydra_runtime_info() -> HydraRuntimeInfo:
    """Return Hydra package status and Aion's config-composition command."""

    return HydraRuntimeInfo(
        version=_installed_distribution_version(HYDRA_DISTRIBUTION_NAME),
        features=HYDRA_STYLE_FEATURES,
        model_config_command=(
            "aion compose-model-config --override model.embed_dim=384 --override model.num_heads=6"
        ),
    )


def format_hydra_config_summary(info: HydraRuntimeInfo | None = None) -> str:
    """Format Hydra-style config composition readiness for doctor and GUI."""

    current = info or hydra_runtime_info()
    return "\n".join(
        [
            "Hydra Config Composition:",
            f"Distribution: {HYDRA_DISTRIBUTION_NAME}",
            f"Installiert: {'ja' if current.version else 'nein'}",
            f"Version: {current.version or 'nicht gefunden'}",
            f"Features: {', '.join(current.features)}",
            f"ModelConfig-Compose: {current.model_config_command}",
            "Aion-Umsetzung: Hydra-artige dotlist Overrides und einfache "
            "Multirun-Sweeps, validiert ueber die strikte Pydantic ModelConfig.",
        ]
    )


def parse_hydra_override(override: str) -> HydraStyleOverride:
    """Parse one Hydra-style key=value override."""

    key, separator, raw_value = override.partition("=")
    if not separator:
        raise ValueError(f"Hydra-Override braucht key=value: {override!r}")
    key_path = tuple(part.strip() for part in key.split(".") if part.strip())
    if not key_path:
        raise ValueError(f"Hydra-Override hat keinen Schluessel: {override!r}")
    return HydraStyleOverride(
        key_path=key_path,
        value=_parse_override_value(raw_value.strip()),
        raw=override,
    )


def apply_model_config_overrides(
    base: ModelConfig | Mapping[str, object] | None = None,
    overrides: Iterable[str] = (),
) -> ModelConfig:
    """Compose a ModelConfig from a base config and Hydra-style overrides."""

    if base is None:
        data: dict[str, object] = asdict(ModelConfig())
    elif isinstance(base, ModelConfig):
        data = asdict(base)
    else:
        data = dict(base)

    for override in overrides:
        parsed = parse_hydra_override(override)
        key_path = parsed.key_path
        if key_path[0] == "model":
            key_path = key_path[1:]
        if len(key_path) != 1:
            raise ValueError(
                "Aion ModelConfig unterstuetzt nur flache model.<feld>=wert Overrides."
            )
        data[key_path[0]] = parsed.value
    return validate_model_config_data(data)


def expand_hydra_multirun_overrides(overrides: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Expand comma sweeps into Hydra-style multirun override combinations."""

    if not overrides:
        return ((),)
    groups: list[tuple[str, ...]] = []
    for override in overrides:
        key, separator, raw_value = override.partition("=")
        if not separator:
            raise ValueError(f"Hydra-Override braucht key=value: {override!r}")
        values = _split_sweep_values(raw_value.strip())
        groups.append(tuple(f"{key}={value}" for value in values))
    return tuple(tuple(items) for items in itertools.product(*groups))


def _parse_override_value(raw_value: str) -> object:
    if raw_value.lower() == "true":
        return True
    if raw_value.lower() == "false":
        return False
    if raw_value.lower() in {"null", "none"}:
        return None
    try:
        return ast.literal_eval(raw_value)
    except SyntaxError, ValueError:
        pass
    try:
        return int(raw_value)
    except ValueError:
        pass
    try:
        return float(raw_value)
    except ValueError:
        return raw_value


def _split_sweep_values(raw_value: str) -> tuple[str, ...]:
    if not raw_value:
        raise ValueError("Hydra-Multirun-Sweep braucht mindestens einen Wert.")
    if raw_value[0] in {"[", "{", "(", '"', "'"}:
        return (raw_value,)

    values: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(raw_value):
        if character in "[{(":
            depth += 1
        elif character in "]})":
            depth = max(0, depth - 1)
        elif character == "," and depth == 0:
            values.append(raw_value[start:index].strip())
            start = index + 1
    values.append(raw_value[start:].strip())
    if not all(values):
        raise ValueError("Hydra-Multirun-Sweep enthaelt einen leeren Wert.")
    return tuple(values)


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
