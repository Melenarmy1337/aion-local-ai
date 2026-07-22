"""Inspect and describe Aion's project-local Python runtime.

The module exports project path helpers, local interpreter discovery, and
environment diagnostics shared by launchers, CLI doctor output, and the GUI.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from aion.path_utils import is_relative_to_path, safe_resolve_path

__all__ = [
    "PythonEnvironmentInfo",
    "ensure_existing_base_executable",
    "format_python_environment_summary",
    "local_python_executable",
    "project_path",
    "project_root",
    "python_environment_info",
]


@dataclass(frozen=True, slots=True)
class PythonEnvironmentInfo:
    """Describe the active interpreter and virtual-environment metadata."""

    executable: Path
    prefix: Path
    base_prefix: Path
    exec_prefix: Path
    base_exec_prefix: Path
    is_virtual_environment: bool
    is_project_local: bool
    pyvenv_cfg: Path | None
    include_system_site_packages: bool | None


def project_root() -> Path:
    """Return the root directory of the Aion Python project."""

    return Path(__file__).resolve().parents[2]


def project_path(*parts: str | Path) -> Path:
    """Build a path inside the Aion project root."""

    return project_root().joinpath(*parts)


def local_python_executable() -> Path:
    """Return the expected project-local Python executable path."""

    if sys.platform == "win32":
        return project_path(".runtime", "python", "current", "python.exe")
    return project_path(".runtime", "python", "current", "bin", "python")


def _find_pyvenv_cfg(prefix: Path, executable: Path) -> Path | None:
    candidates = [prefix / "pyvenv.cfg"]
    for parent in executable.parents:
        candidates.append(parent / "pyvenv.cfg")
        if parent == prefix:
            break

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = safe_resolve_path(candidate)
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.exists():
            return candidate
    return None


def _read_pyvenv_bool(path: Path | None, key: str) -> bool | None:
    if path is None or not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        current_key, value = line.split("=", 1)
        if current_key.strip().lower() != key.lower():
            continue
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes"}:
            return True
        if normalized in {"0", "false", "no"}:
            return False
    return None


def python_environment_info() -> PythonEnvironmentInfo:
    """Return the active Python environment according to Python's venv contract."""

    executable = Path(sys.executable).resolve()
    prefix = Path(sys.prefix).resolve()
    base_prefix = Path(sys.base_prefix).resolve()
    exec_prefix = Path(sys.exec_prefix).resolve()
    base_exec_prefix = Path(sys.base_exec_prefix).resolve()
    pyvenv_cfg = _find_pyvenv_cfg(prefix, executable)
    return PythonEnvironmentInfo(
        executable=executable,
        prefix=prefix,
        base_prefix=base_prefix,
        exec_prefix=exec_prefix,
        base_exec_prefix=base_exec_prefix,
        is_virtual_environment=(prefix != base_prefix or exec_prefix != base_exec_prefix),
        is_project_local=is_relative_to_path(executable, project_root()),
        pyvenv_cfg=pyvenv_cfg,
        include_system_site_packages=_read_pyvenv_bool(pyvenv_cfg, "include-system-site-packages"),
    )


def _ja_nein(value: bool | None) -> str:
    if value is None:
        return "unbekannt"
    return "ja" if value else "nein"


def format_python_environment_summary(
    info: PythonEnvironmentInfo | None = None,
) -> str:
    """Format Python environment diagnostics for doctor output and GUI status."""

    current = info or python_environment_info()
    lines = [
        "Python Environment:",
        f"Executable: {current.executable}",
        f"Projektlokal: {_ja_nein(current.is_project_local)}",
        f"Virtuelle Umgebung: {_ja_nein(current.is_virtual_environment)}",
        f"sys.prefix: {current.prefix}",
        f"sys.base_prefix: {current.base_prefix}",
        f"sys.exec_prefix: {current.exec_prefix}",
        f"sys.base_exec_prefix: {current.base_exec_prefix}",
        f"pyvenv.cfg: {current.pyvenv_cfg or 'nicht gefunden'}",
        (f"System-Site-Packages: {_ja_nein(current.include_system_site_packages)}"),
    ]
    if not current.is_project_local:
        lines.append(
            "Hinweis: Dieser Interpreter liegt nicht im Aion-Projektordner; "
            "starte die GUI ueber die lokale Runtime."
        )
    return "\n".join(lines)


def ensure_existing_base_executable() -> Path:
    """Return the project-local Python executable or explain how to create it.

    The batch launchers create or repair the runtime before calling Python.
    This guard exists for direct `python start_gui.py` runs, where a missing
    local runtime should fail with a useful message instead of an import crash.
    """

    executable = local_python_executable()
    if executable.exists():
        return executable
    raise RuntimeError(
        "Lokale Python-Runtime fehlt. Starte auf Windows bitte "
        "`Start_KI_GUI.bat` aus dem KI-Ordner oder richte sie ein mit: "
        "powershell -ExecutionPolicy Bypass -File "
        ".\\AI\\scripts\\install_local_python314.ps1 -TorchBackend xpu"
    )
