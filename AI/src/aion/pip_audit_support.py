"""Inspect pip-audit availability and format dependency-audit guidance."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from importlib import util as importlib_util
from pathlib import Path
from typing import cast

from aion.runtime import project_root

__all__ = [
    "PIP_AUDIT_DISTRIBUTION_NAME",
    "PipAuditRuntimeInfo",
    "format_pip_audit_summary",
    "pip_audit_runtime_info",
]

PIP_AUDIT_DISTRIBUTION_NAME = "pip-audit"


@dataclass(frozen=True, slots=True)
class PipAuditRuntimeInfo:
    """Describe pip-audit readiness for the active Aion checkout."""

    distribution_name: str
    installed_version: str | None
    is_installed: bool
    stdlib_venv_available: bool
    is_runnable: bool
    runtime_warning: str | None
    project_root: Path
    pyproject_path: Path
    requirements_path: Path
    report_path: Path
    declared_in_optional_dev: bool
    declared_in_dependency_group_dev: bool
    audit_environment_command: tuple[str, ...]
    audit_project_command: tuple[str, ...]
    audit_project_json_command: tuple[str, ...]
    audit_fix_dry_run_command: tuple[str, ...]
    audit_requirements_command: tuple[str, ...] | None


def pip_audit_runtime_info(
    *,
    python_executable: str | None = None,
    root: Path | None = None,
) -> PipAuditRuntimeInfo:
    """Return pip-audit installation, declaration, and command diagnostics."""

    current_root = (root or project_root()).resolve()
    pyproject_path = current_root / "pyproject.toml"
    requirements_path = current_root / "requirements.txt"
    report_path = current_root / ".tmp" / "pip-audit-report.json"
    python = python_executable or sys.executable
    installed_version = _installed_pip_audit_version()
    stdlib_venv_available = importlib_util.find_spec("venv") is not None
    declared_optional, declared_group = _pyproject_declares_pip_audit(pyproject_path)
    requirements_command: tuple[str, ...] | None = None
    if requirements_path.exists():
        requirements_command = (
            python,
            "-m",
            "pip_audit",
            "--requirement",
            str(requirements_path),
            "--local",
        )
    return PipAuditRuntimeInfo(
        distribution_name=PIP_AUDIT_DISTRIBUTION_NAME,
        installed_version=installed_version,
        is_installed=installed_version is not None,
        stdlib_venv_available=stdlib_venv_available,
        is_runnable=installed_version is not None and stdlib_venv_available,
        runtime_warning=_runtime_warning(installed_version, stdlib_venv_available),
        project_root=current_root,
        pyproject_path=pyproject_path,
        requirements_path=requirements_path,
        report_path=report_path,
        declared_in_optional_dev=declared_optional,
        declared_in_dependency_group_dev=declared_group,
        audit_environment_command=(python, "-m", "pip_audit", "--local"),
        audit_project_command=(python, "-m", "pip_audit", str(current_root)),
        audit_project_json_command=(
            python,
            "-m",
            "pip_audit",
            "--format",
            "json",
            "--output",
            str(report_path),
            str(current_root),
        ),
        audit_fix_dry_run_command=(
            python,
            "-m",
            "pip_audit",
            "--fix",
            "--dry-run",
            str(current_root),
        ),
        audit_requirements_command=requirements_command,
    )


def format_pip_audit_summary(info: PipAuditRuntimeInfo | None = None) -> str:
    """Format pip-audit diagnostics for doctor output and the GUI status pane."""

    current = info or pip_audit_runtime_info()
    optional_dev = "ja" if current.declared_in_optional_dev else "nein"
    dependency_group = "ja" if current.declared_in_dependency_group_dev else "nein"
    lines = [
        "Pip Audit:",
        f"Distribution: {current.distribution_name}",
        f"Installiert: {'ja' if current.is_installed else 'nein'}",
        f"Version: {current.installed_version or 'nicht gefunden'}",
        f"Ausfuehrbar: {'ja' if current.is_runnable else 'nein'}",
        f"Stdlib venv: {'ja' if current.stdlib_venv_available else 'nein'}",
        "Dev-Abhaengigkeit: "
        f"optional-dependencies.dev={optional_dev}, dependency-groups.dev={dependency_group}",
        f"Projektdatei: {current.pyproject_path}",
        f"Audit Runtime: {_format_command(current.audit_environment_command)}",
        f"Audit Projekt: {_format_command(current.audit_project_command)}",
        f"JSON-Report: {_format_command(current.audit_project_json_command)}",
        f"Fix-Trockenlauf: {_format_command(current.audit_fix_dry_run_command)}",
    ]
    if current.audit_requirements_command is None:
        lines.append(f"Requirements-Audit: keine Datei bei {current.requirements_path}")
    else:
        lines.append(f"Requirements-Audit: {_format_command(current.audit_requirements_command)}")
    if current.runtime_warning:
        lines.append(f"Hinweis: {current.runtime_warning}")
    lines.append(
        "Exitcode: 0 = keine bekannten Schwachstellen, 1 = bekannte Schwachstellen gefunden."
    )
    lines.append(
        "Grenze: pip-audit prueft bekannte Python-Paket-Schwachstellen und "
        "Dependency-Trees; es ist keine statische Codeanalyse und kein Schutz "
        "gegen boesartige unbekannte Pakete."
    )
    return "\n".join(lines)


def _installed_pip_audit_version() -> str | None:
    try:
        return metadata.version(PIP_AUDIT_DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return None


def _runtime_warning(installed_version: str | None, stdlib_venv_available: bool) -> str | None:
    if installed_version is None:
        return (
            "pip-audit ist nicht installiert; installiere die Dev-Gruppe oder "
            "`pip-audit>=2.10` in der lokalen Aion-Runtime."
        )
    if not stdlib_venv_available:
        return (
            "pip-audit ist installiert, kann in dieser Python-Runtime aber nicht "
            "starten, weil das Stdlib-Modul `venv` fehlt. Nutze eine vollstaendige "
            "Python-Runtime oder repariere die lokale Runtime vor dem Audit."
        )
    return None


def _pyproject_declares_pip_audit(pyproject_path: Path) -> tuple[bool, bool]:
    try:
        pyproject = cast(
            "Mapping[str, object]",
            tomllib.loads(pyproject_path.read_text(encoding="utf-8")),
        )
    except OSError, tomllib.TOMLDecodeError:
        return (False, False)
    project = _mapping_value(pyproject, "project")
    optional_dependencies = _mapping_value(project, "optional-dependencies")
    dependency_groups = _mapping_value(pyproject, "dependency-groups")
    optional_dev_dependencies = _sequence_value(optional_dependencies, "dev")
    group_dev_dependencies = _sequence_value(dependency_groups, "dev")
    return (
        _has_dependency(optional_dev_dependencies, PIP_AUDIT_DISTRIBUTION_NAME),
        _has_dependency(group_dev_dependencies, PIP_AUDIT_DISTRIBUTION_NAME),
    )


def _mapping_value(mapping: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = mapping.get(key)
    if isinstance(value, Mapping):
        return cast("Mapping[str, object]", value)
    return {}


def _sequence_value(mapping: Mapping[str, object], key: str) -> tuple[object, ...]:
    value = mapping.get(key)
    if isinstance(value, list | tuple):
        return tuple(value)
    return ()


def _has_dependency(dependencies: Sequence[object], dependency_name: str) -> bool:
    normalized_name = _normalize_dependency_name(dependency_name)
    for dependency in dependencies:
        if not isinstance(dependency, str):
            continue
        if _normalize_dependency_name(_dependency_base_name(dependency)) == normalized_name:
            return True
    return False


def _dependency_base_name(dependency: str) -> str:
    return re.split(r"[<>=!~;\[]", dependency.strip(), maxsplit=1)[0]


def _normalize_dependency_name(dependency_name: str) -> str:
    return re.sub(r"[-_.]+", "-", dependency_name.strip().lower())


def _format_command(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(args))
