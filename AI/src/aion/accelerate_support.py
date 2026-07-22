from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path

ACCELERATE_CONFIG_FILE_ENV = "ACCELERATE_CONFIG_FILE"
HF_HOME_ENV = "HF_HOME"
ACCELERATE_CONFIG_KEYS = (
    "compute_environment",
    "distributed_type",
    "mixed_precision",
    "use_cpu",
    "debug",
    "num_processes",
    "num_machines",
    "machine_rank",
    "gpu_ids",
    "rdzv_backend",
    "same_network",
)


def accelerate_available() -> bool:
    return importlib.util.find_spec("accelerate") is not None


def accelerate_version() -> str:
    try:
        return importlib.metadata.version("accelerate")
    except importlib.metadata.PackageNotFoundError:
        return "unbekannt"


def accelerate_default_config_path() -> Path:
    explicit_config = os.environ.get(ACCELERATE_CONFIG_FILE_ENV)
    if explicit_config:
        return Path(explicit_config).expanduser()

    hf_home = os.environ.get(HF_HOME_ENV)
    if hf_home:
        return Path(hf_home).expanduser() / "accelerate" / "default_config.yaml"

    return Path.home() / ".cache" / "huggingface" / "accelerate" / "default_config.yaml"


def parse_accelerate_config_text(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    wanted = set(ACCELERATE_CONFIG_KEYS)
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, raw_value = stripped.split(":", 1)
        normalized_key = key.strip()
        if normalized_key not in wanted:
            continue
        values[normalized_key] = raw_value.strip().strip("'\"")
    return values


def accelerate_config_summary(path: Path | None = None) -> tuple[Path, dict[str, str]]:
    config_path = path or accelerate_default_config_path()
    if not config_path.exists():
        return config_path, {}

    try:
        text = config_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return config_path, {}

    return config_path, parse_accelerate_config_text(text)


def _quoted_current_python() -> str:
    return f'"{Path(sys.executable)}"'


def accelerate_install_command() -> str:
    return f"{_quoted_current_python()} -m pip install accelerate"


def accelerate_basic_config_command() -> str:
    return (
        f"{_quoted_current_python()} -c "
        '"from accelerate.utils import write_basic_config; '
        "write_basic_config(mixed_precision='fp16')\""
    )


def accelerate_runtime_summary() -> str:
    lines = ["HF Accelerate"]
    if not accelerate_available():
        lines.extend(
            [
                "Accelerate installiert: nein",
                f"Install-Hinweis: {accelerate_install_command()}",
                "Konfiguration: accelerate config",
                f"Minimal-Config: {accelerate_basic_config_command()}",
                "Pruefung: accelerate env",
                (
                    "Aion-Status: Readiness wird vorbereitet; echtes Accelerate-Launch-Training "
                    "bleibt bis zum rank-sicheren Distributed-Pfad deaktiviert."
                ),
            ]
        )
        return "\n".join(lines)

    config_path, config_values = accelerate_config_summary()
    lines.extend(
        [
            f"Accelerate installiert: ja ({accelerate_version()})",
            f"Config-Datei: {config_path}",
            f"Config vorhanden: {'ja' if config_path.exists() else 'nein'}",
        ]
    )
    if config_values:
        lines.append("Config-Werte:")
        for key in ACCELERATE_CONFIG_KEYS:
            if key in config_values:
                lines.append(f"  {key}: {config_values[key]}")
    else:
        lines.append("Config-Werte: -")
        lines.append("Konfiguration: accelerate config")

    lines.extend(
        [
            "Pruefung: accelerate env",
            (
                "Aion-Status: Doctor zeigt Accelerate-Readiness; Training startet aktuell "
                "weiterhin ueber den Single-Process-Pfad."
            ),
        ]
    )
    return "\n".join(lines)
