"""Twelve-Factor inspired runtime configuration helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

AION_ENV_PREFIX = "AION_"
AION_ACTIVITY_LOG_DIR_ENV = "AION_ACTIVITY_LOG_DIR"
AION_OPENAI_CHECKPOINT_ENV = "AION_OPENAI_CHECKPOINT"
AION_OPENAI_MODEL_NAME_ENV = "AION_OPENAI_MODEL_NAME"
AION_OPENAI_HOST_ENV = "AION_OPENAI_HOST"
AION_OPENAI_PORT_ENV = "AION_OPENAI_PORT"
AION_OPENAI_DEVICE_ENV = "AION_OPENAI_DEVICE"
AION_OPENAI_CPU_OFFLOAD_LAYERS_ENV = "AION_OPENAI_CPU_OFFLOAD_LAYERS"
AION_OPENAI_BACKEND_ENV = "AION_OPENAI_BACKEND"
AION_OPENAI_OPENVINO_DEVICE_ENV = "AION_OPENAI_OPENVINO_DEVICE"
AION_OPENAI_OPENVINO_MODEL_ENV = "AION_OPENAI_OPENVINO_MODEL"
AION_OPENAI_API_KEY_ENV = "AION_OPENAI_API_KEY"
AION_OPENAI_MAX_REQUEST_BYTES_ENV = "AION_OPENAI_MAX_REQUEST_BYTES"
HF_TOKEN_ENV = "HF_TOKEN"


@dataclass(frozen=True, slots=True)
class EnvironmentVariableSetting:
    """Describe one supported runtime environment variable."""

    name: str
    description: str
    redacted: bool = False


class EnvironmentConfigError(ValueError):
    """Report an invalid environment supplied runtime configuration."""


SERVE_OPENAI_ENV_SETTINGS: tuple[EnvironmentVariableSetting, ...] = (
    EnvironmentVariableSetting(
        AION_OPENAI_CHECKPOINT_ENV,
        "Default-Checkpoint fuer den OpenAI-kompatiblen Server.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_MODEL_NAME_ENV,
        "Extern sichtbarer Modellname fuer Serverantworten.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_HOST_ENV,
        "Host/IP, an die der lokale Server bindet.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_PORT_ENV,
        "Port fuer den lokalen Server.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_DEVICE_ENV,
        "Inference-Device, z.B. auto, cpu, cuda:0 oder xpu:0.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_CPU_OFFLOAD_LAYERS_ENV,
        "Anzahl finaler Hybrid-Offload-Layer.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_BACKEND_ENV,
        "Inference-Backend torch oder openvino.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_OPENVINO_DEVICE_ENV,
        "OpenVINO-Zielgeraet, z.B. AUTO, CPU, GPU oder NPU.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_OPENVINO_MODEL_ENV,
        "Optionaler OpenVINO-IR-Pfad.",
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_API_KEY_ENV,
        "Optionaler Bearer-Token fuer den OpenAI-kompatiblen Server.",
        redacted=True,
    ),
    EnvironmentVariableSetting(
        AION_OPENAI_MAX_REQUEST_BYTES_ENV,
        "Maximale JSON-Request-Groesse des OpenAI-kompatiblen Servers.",
    ),
)

TWELVE_FACTOR_ENV_SETTINGS: tuple[EnvironmentVariableSetting, ...] = (
    EnvironmentVariableSetting(
        AION_ACTIVITY_LOG_DIR_ENV,
        "Zielordner fuer strukturierte Aion-Activity-Logs.",
    ),
    *SERVE_OPENAI_ENV_SETTINGS,
    EnvironmentVariableSetting(
        HF_TOKEN_ENV,
        "Hugging-Face-Token fuer Downloads mit hoeheren Limits.",
        redacted=True,
    ),
)

__all__ = [
    "AION_ACTIVITY_LOG_DIR_ENV",
    "AION_ENV_PREFIX",
    "AION_OPENAI_API_KEY_ENV",
    "AION_OPENAI_BACKEND_ENV",
    "AION_OPENAI_CHECKPOINT_ENV",
    "AION_OPENAI_CPU_OFFLOAD_LAYERS_ENV",
    "AION_OPENAI_DEVICE_ENV",
    "AION_OPENAI_HOST_ENV",
    "AION_OPENAI_MAX_REQUEST_BYTES_ENV",
    "AION_OPENAI_MODEL_NAME_ENV",
    "AION_OPENAI_OPENVINO_DEVICE_ENV",
    "AION_OPENAI_OPENVINO_MODEL_ENV",
    "AION_OPENAI_PORT_ENV",
    "EnvironmentConfigError",
    "EnvironmentVariableSetting",
    "HF_TOKEN_ENV",
    "SERVE_OPENAI_ENV_SETTINGS",
    "TWELVE_FACTOR_ENV_SETTINGS",
    "env_choice",
    "env_int",
    "env_optional_text",
    "env_text",
    "format_twelve_factor_config_summary",
]


def _effective_environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def env_text(
    name: str,
    explicit: str | None,
    default: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve text config from CLI, environment, or default in that order."""

    if explicit is not None:
        return explicit
    value = _effective_environ(environ).get(name)
    if value:
        return value
    return default


def env_optional_text(
    name: str,
    explicit: str | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve an optional text value from CLI or environment."""

    if explicit:
        return explicit
    value = _effective_environ(environ).get(name)
    if value:
        return value
    return None


def env_int(
    name: str,
    explicit: int | None,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Resolve and validate an integer config value."""

    if explicit is not None:
        value = explicit
    else:
        raw = _effective_environ(environ).get(name)
        if raw is None or not raw.strip():
            value = default
        else:
            try:
                value = int(raw)
            except ValueError as exc:
                raise EnvironmentConfigError(f"{name} muss eine ganze Zahl sein.") from exc

    if minimum is not None and value < minimum:
        raise EnvironmentConfigError(f"{name} muss mindestens {minimum} sein.")
    if maximum is not None and value > maximum:
        raise EnvironmentConfigError(f"{name} darf hoechstens {maximum} sein.")
    return value


def env_choice(
    name: str,
    explicit: str | None,
    default: str,
    *,
    choices: Sequence[str],
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve a text config value and validate it against known choices."""

    value = env_text(name, explicit, default, environ=environ)
    for choice in choices:
        if value.lower() == choice.lower():
            return choice
    valid = ", ".join(choices)
    raise EnvironmentConfigError(f"{name} muss einer dieser Werte sein: {valid}.")


def _format_setting_status(
    setting: EnvironmentVariableSetting,
    environ: Mapping[str, str],
) -> str:
    value = environ.get(setting.name)
    if value is None:
        return "nicht gesetzt"
    if value == "":
        return "leer (ignoriert)"
    if setting.redacted:
        return "gesetzt=[redacted]"
    if len(value) > 80:
        value = value[:77] + "..."
    return f"gesetzt={value}"


def format_twelve_factor_config_summary(
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Format a compact Twelve-Factor runtime configuration summary."""

    active_environ = _effective_environ(environ)
    lines = [
        "Twelve-Factor Config:",
        f"  Env-Prefix: {AION_ENV_PREFIX}",
        "  Prinzip: CLI-Argumente haben Vorrang; Env liefert deploybare Defaults.",
    ]
    for setting in TWELVE_FACTOR_ENV_SETTINGS:
        lines.append(f"  {setting.name}: {_format_setting_status(setting, active_environ)}")
    return "\n".join(lines)
