"""Report uv project-manager readiness for Aion diagnostics."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "UvRuntimeInfo",
    "format_uv_runtime_summary",
    "uv_runtime_info",
]


@dataclass(frozen=True, slots=True)
class UvRuntimeInfo:
    """Describe the local uv executable and project lockfile state."""

    executable: str | None
    version: str | None
    lockfile: Path
    lockfile_exists: bool


def _default_project_root() -> Path:
    from aion.runtime import project_root

    return project_root()


def _command_text(args: list[str]) -> str:
    return subprocess.list2cmdline(args)


def _uv_version(executable: str) -> str | None:
    try:
        completed = subprocess.run(
            [executable, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except OSError, subprocess.SubprocessError:
        return None
    output = (completed.stdout or completed.stderr).strip()
    if completed.returncode != 0 or not output:
        return None
    return output


def uv_runtime_info(
    *,
    project_root_path: Path | None = None,
    executable: str | None = None,
) -> UvRuntimeInfo:
    """Return local uv availability and lockfile information."""

    root = project_root_path or _default_project_root()
    uv_executable = executable or shutil.which("uv")
    return UvRuntimeInfo(
        executable=uv_executable,
        version=_uv_version(uv_executable) if uv_executable is not None else None,
        lockfile=root / "uv.lock",
        lockfile_exists=(root / "uv.lock").exists(),
    )


def format_uv_runtime_summary(info: UvRuntimeInfo | None = None) -> str:
    """Format uv project-management guidance for doctor output."""

    current = info or uv_runtime_info()
    lines = [
        "uv Projektmanager:",
        f"uv verfuegbar: {'ja' if current.executable is not None else 'nein'}",
    ]
    if current.version is not None:
        lines.append(f"Version: {current.version}")
    lines.append(f"Lockfile: {'vorhanden' if current.lockfile_exists else 'nicht vorhanden'}")
    if current.executable is None:
        lines.append("Install-Hinweis: https://docs.astral.sh/uv/getting-started/installation/")
        lines.append(
            "Aion-Status: pip bleibt aktiv; uv kann spaeter Lockfile, Sync und "
            "Python-Versionen verwalten."
        )
        return "\n".join(lines)

    uv = current.executable
    lines.extend(
        [
            f"Lock aktualisieren: {_command_text([uv, 'lock'])}",
            f"Projekt synchronisieren: {_command_text([uv, 'sync'])}",
            f"Doctor ueber uv: {_command_text([uv, 'run', 'aion', 'doctor'])}",
            "Aion-Status: uv ist ein reproduzierbarer Projektmanager-Pfad; "
            "die bestehende lokale Runtime bleibt weiterhin nutzbar.",
        ]
    )
    return "\n".join(lines)
