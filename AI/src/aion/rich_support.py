"""Report Rich terminal rendering readiness for Aion diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from io import StringIO

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

__all__ = [
    "RICH_COMPONENTS",
    "RICH_DISTRIBUTION_NAME",
    "RichRuntimeInfo",
    "format_rich_runtime_summary",
    "render_rich_runtime_table",
    "rich_runtime_info",
]

RICH_DISTRIBUTION_NAME = "rich"
RICH_COMPONENTS = (
    "Console",
    "Table",
    "Panel",
    "Progress",
    "Traceback",
    "Logging",
    "Markdown",
    "Syntax",
    "Pretty",
)


@dataclass(frozen=True, slots=True)
class RichRuntimeInfo:
    """Describe Rich availability and the terminal features Aion uses."""

    version: str | None
    components: tuple[str, ...]
    console_recording_enabled: bool


def rich_runtime_info() -> RichRuntimeInfo:
    """Return Rich installation and component readiness diagnostics."""

    return RichRuntimeInfo(
        version=_installed_distribution_version(RICH_DISTRIBUTION_NAME),
        components=RICH_COMPONENTS,
        console_recording_enabled=True,
    )


def format_rich_runtime_summary(info: RichRuntimeInfo | None = None) -> str:
    """Format Rich readiness for doctor and GUI output."""

    current = info or rich_runtime_info()
    components = ", ".join(current.components)
    return "\n".join(
        [
            "Rich Terminal:",
            f"Rich installiert: {'ja' if current.version else 'nein'}",
            f"Rich-Version: {current.version or 'nicht gefunden'}",
            f"Console Recording: {'ja' if current.console_recording_enabled else 'nein'}",
            f"Genutzte Bausteine: {components}",
            "Konzept: Rich rendert strukturierte Terminalausgaben ueber Console, "
            "Tabellen, Panels, Fortschritt, Tracebacks, Logging, Markdown und Syntax.",
        ]
    )


def render_rich_runtime_table(
    info: RichRuntimeInfo | None = None,
    *,
    width: int = 100,
) -> str:
    """Render Rich readiness as a Rich table and return plain terminal text."""

    current = info or rich_runtime_info()
    console = Console(
        record=True,
        file=StringIO(),
        force_terminal=False,
        color_system=None,
        width=width,
    )
    table = Table(
        title="Rich Runtime",
        show_header=True,
        header_style="bold",
        box=box.ASCII,
        safe_box=True,
    )
    table.add_column("Baustein", no_wrap=True)
    table.add_column("Status")
    table.add_row("Distribution", current.version or "nicht gefunden")
    table.add_row(
        "Console Recording",
        "aktiv" if current.console_recording_enabled else "inaktiv",
    )
    for component in current.components:
        table.add_row(component, "geplant/genutzt")
    console.print(
        Panel(
            table,
            title="Aion Rich",
            subtitle="strukturierte Terminaldiagnose",
            box=box.ASCII,
        )
    )
    return console.export_text(clear=True)


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
