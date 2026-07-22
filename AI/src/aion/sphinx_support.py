"""Report Sphinx documentation-build readiness for Aion diagnostics."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import cast

from aion.runtime import project_root

__all__ = [
    "SPHINX_DISTRIBUTION_NAME",
    "SphinxDocsInfo",
    "format_sphinx_docs_summary",
    "sphinx_docs_info",
]

SPHINX_DISTRIBUTION_NAME = "Sphinx"
SPHINX_DEPENDENCY_NAME = "sphinx"


@dataclass(frozen=True, slots=True)
class SphinxDocsInfo:
    """Describe Aion's Sphinx documentation source and build commands."""

    distribution_name: str
    installed_version: str | None
    is_installed: bool
    project_root: Path
    pyproject_path: Path
    source_dir: Path
    build_dir: Path
    html_build_dir: Path
    linkcheck_build_dir: Path
    conf_path: Path
    index_path: Path
    api_path: Path
    source_exists: bool
    config_exists: bool
    index_exists: bool
    api_exists: bool
    declared_in_optional_docs: bool
    declared_in_dependency_group_docs: bool
    html_build_command: tuple[str, ...]
    linkcheck_command: tuple[str, ...]


def sphinx_docs_info(
    *,
    python_executable: str | None = None,
    root: Path | None = None,
) -> SphinxDocsInfo:
    """Return Sphinx installation, declaration, and source-tree diagnostics."""

    current_root = (root or project_root()).resolve()
    pyproject_path = current_root / "pyproject.toml"
    source_dir = current_root / "docs" / "sphinx"
    build_dir = current_root / "docs" / "_build"
    html_build_dir = build_dir / "html"
    linkcheck_build_dir = build_dir / "linkcheck"
    conf_path = source_dir / "conf.py"
    index_path = source_dir / "index.rst"
    api_path = source_dir / "api.rst"
    python = python_executable or sys.executable
    installed_version = _installed_sphinx_version()
    declared_optional, declared_group = _pyproject_declares_sphinx(pyproject_path)
    return SphinxDocsInfo(
        distribution_name=SPHINX_DISTRIBUTION_NAME,
        installed_version=installed_version,
        is_installed=installed_version is not None,
        project_root=current_root,
        pyproject_path=pyproject_path,
        source_dir=source_dir,
        build_dir=build_dir,
        html_build_dir=html_build_dir,
        linkcheck_build_dir=linkcheck_build_dir,
        conf_path=conf_path,
        index_path=index_path,
        api_path=api_path,
        source_exists=source_dir.exists(),
        config_exists=conf_path.exists(),
        index_exists=index_path.exists(),
        api_exists=api_path.exists(),
        declared_in_optional_docs=declared_optional,
        declared_in_dependency_group_docs=declared_group,
        html_build_command=(
            python,
            "-m",
            "sphinx",
            "-b",
            "html",
            "-W",
            "--keep-going",
            str(source_dir),
            str(html_build_dir),
        ),
        linkcheck_command=(
            python,
            "-m",
            "sphinx",
            "-b",
            "linkcheck",
            str(source_dir),
            str(linkcheck_build_dir),
        ),
    )


def format_sphinx_docs_summary(info: SphinxDocsInfo | None = None) -> str:
    """Format Sphinx documentation-build guidance for doctor and GUI output."""

    current = info or sphinx_docs_info()
    optional_docs = "ja" if current.declared_in_optional_docs else "nein"
    dependency_group = "ja" if current.declared_in_dependency_group_docs else "nein"
    lines = [
        "Sphinx Docs:",
        f"Distribution: {current.distribution_name}",
        f"Installiert: {'ja' if current.is_installed else 'nein'}",
        f"Version: {current.installed_version or 'nicht gefunden'}",
        "Docs-Abhaengigkeit: "
        f"optional-dependencies.docs={optional_docs}, dependency-groups.docs={dependency_group}",
        f"Quellen: {current.source_dir} ({_yes_no(current.source_exists)})",
        f"Konfiguration: {current.conf_path} ({_yes_no(current.config_exists)})",
        f"Index: {current.index_path} ({_yes_no(current.index_exists)})",
        f"API-Autodoc: {current.api_path} ({_yes_no(current.api_exists)})",
        f"HTML-Build: {_format_command(current.html_build_command)}",
        f"Linkcheck: {_format_command(current.linkcheck_command)}",
    ]
    if not current.is_installed:
        lines.append("Hinweis: Installiere die Docs-Gruppe, bevor der Sphinx-Build laeuft.")
    lines.append(
        "Konzept: Sphinx baut strukturierte Dokumentation per toctree, "
        "autodoc-Docstrings, Intersphinx-Querverweisen und mehreren Buildern."
    )
    return "\n".join(lines)


def _installed_sphinx_version() -> str | None:
    try:
        return metadata.version(SPHINX_DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return None


def _pyproject_declares_sphinx(pyproject_path: Path) -> tuple[bool, bool]:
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
    optional_docs_dependencies = _sequence_value(optional_dependencies, "docs")
    group_docs_dependencies = _sequence_value(dependency_groups, "docs")
    return (
        _has_dependency(optional_docs_dependencies, SPHINX_DEPENDENCY_NAME),
        _has_dependency(group_docs_dependencies, SPHINX_DEPENDENCY_NAME),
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
    return dependency_name.lower().replace("_", "-")


def _format_command(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(args))


def _yes_no(value: bool) -> str:
    return "vorhanden" if value else "fehlt"
