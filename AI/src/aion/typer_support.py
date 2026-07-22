"""Report Typer CLI readiness for Aion diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata

__all__ = [
    "CLICK_DISTRIBUTION_NAME",
    "RICH_DISTRIBUTION_NAME",
    "TYPER_COMMAND_NAMES",
    "TYPER_CONSOLE_SCRIPT",
    "TYPER_DISTRIBUTION_NAME",
    "TyperRuntimeInfo",
    "format_typer_runtime_summary",
    "typer_runtime_info",
]

TYPER_DISTRIBUTION_NAME = "typer"
CLICK_DISTRIBUTION_NAME = "click"
RICH_DISTRIBUTION_NAME = "rich"
TYPER_CONSOLE_SCRIPT = "aion-typer"
TYPER_COMMAND_NAMES = (
    "version",
    "doctor",
    "typer-status",
    "rich-status",
    "schema model-config",
)


@dataclass(frozen=True, slots=True)
class TyperRuntimeInfo:
    """Describe the typed Typer CLI runtime and exposed commands."""

    typer_version: str | None
    click_version: str | None
    rich_version: str | None
    console_script: str
    command_names: tuple[str, ...]
    completion_enabled: bool


def typer_runtime_info() -> TyperRuntimeInfo:
    """Return Typer, Click, Rich, command, and completion diagnostics."""

    return TyperRuntimeInfo(
        typer_version=_installed_distribution_version(TYPER_DISTRIBUTION_NAME),
        click_version=_installed_distribution_version(CLICK_DISTRIBUTION_NAME),
        rich_version=_installed_distribution_version(RICH_DISTRIBUTION_NAME),
        console_script=TYPER_CONSOLE_SCRIPT,
        command_names=TYPER_COMMAND_NAMES,
        completion_enabled=True,
    )


def format_typer_runtime_summary(info: TyperRuntimeInfo | None = None) -> str:
    """Format Typer CLI readiness for doctor and GUI output."""

    current = info or typer_runtime_info()
    commands = ", ".join(current.command_names)
    return "\n".join(
        [
            "Typer CLI:",
            f"Console-Script: {current.console_script}",
            f"Typer installiert: {'ja' if current.typer_version else 'nein'}",
            f"Typer-Version: {current.typer_version or 'nicht gefunden'}",
            f"Click-Version: {current.click_version or 'nicht gefunden'}",
            f"Rich-Version: {current.rich_version or 'nicht gefunden'}",
            f"Completion: {'ja' if current.completion_enabled else 'nein'}",
            f"Typed Commands: {commands}",
            "Konzept: Typer nutzt Python-Type-Hints, Click-Unterbau, "
            "automatische Help-Ausgabe und Shell-Completion.",
        ]
    )


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
