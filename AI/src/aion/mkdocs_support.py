"""Report MkDocs Markdown-site readiness for Aion diagnostics."""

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
    "MATERIAL_DISTRIBUTION_NAME",
    "MKDOCS_DISTRIBUTION_NAME",
    "MkDocsSiteInfo",
    "format_mkdocs_site_summary",
    "mkdocs_site_info",
]

MATERIAL_DISTRIBUTION_NAME = "mkdocs-material"
MATERIAL_FEATURES = (
    "navigation.tabs",
    "navigation.sections",
    "navigation.indexes",
    "navigation.top",
    "navigation.footer",
    "toc.follow",
    "search.highlight",
    "search.suggest",
    "content.code.copy",
    "content.code.select",
)
MKDOCS_DISTRIBUTION_NAME = "mkdocs"


@dataclass(frozen=True, slots=True)
class MkDocsSiteInfo:
    """Describe Aion's MkDocs Markdown site and build commands."""

    distribution_name: str
    installed_version: str | None
    is_installed: bool
    material_distribution_name: str
    material_installed_version: str | None
    material_is_installed: bool
    project_root: Path
    pyproject_path: Path
    config_path: Path
    docs_dir: Path
    site_dir: Path
    index_path: Path
    config_exists: bool
    docs_dir_exists: bool
    index_exists: bool
    declared_in_optional_docs: bool
    declared_in_dependency_group_docs: bool
    material_declared_in_optional_docs: bool
    material_declared_in_dependency_group_docs: bool
    material_theme_configured: bool
    material_palette_configured: bool
    configured_material_features: tuple[str, ...]
    build_command: tuple[str, ...]
    serve_command: tuple[str, ...]


def mkdocs_site_info(
    *,
    python_executable: str | None = None,
    root: Path | None = None,
) -> MkDocsSiteInfo:
    """Return MkDocs installation, declaration, and site-source diagnostics."""

    current_root = (root or project_root()).resolve()
    pyproject_path = current_root / "pyproject.toml"
    config_path = current_root / "mkdocs.yml"
    docs_dir = current_root / "docs"
    site_dir = docs_dir / "_build" / "mkdocs-site"
    index_path = docs_dir / "index.md"
    python = python_executable or sys.executable
    config_text = _read_text_if_exists(config_path)
    installed_version = _installed_distribution_version(MKDOCS_DISTRIBUTION_NAME)
    material_installed_version = _installed_distribution_version(MATERIAL_DISTRIBUTION_NAME)
    declared_optional, declared_group = _pyproject_declares_dependency_in_docs(
        pyproject_path,
        MKDOCS_DISTRIBUTION_NAME,
    )
    material_declared_optional, material_declared_group = _pyproject_declares_dependency_in_docs(
        pyproject_path,
        MATERIAL_DISTRIBUTION_NAME,
    )
    configured_material_features = tuple(
        feature for feature in MATERIAL_FEATURES if feature in config_text
    )
    return MkDocsSiteInfo(
        distribution_name=MKDOCS_DISTRIBUTION_NAME,
        installed_version=installed_version,
        is_installed=installed_version is not None,
        material_distribution_name=MATERIAL_DISTRIBUTION_NAME,
        material_installed_version=material_installed_version,
        material_is_installed=material_installed_version is not None,
        project_root=current_root,
        pyproject_path=pyproject_path,
        config_path=config_path,
        docs_dir=docs_dir,
        site_dir=site_dir,
        index_path=index_path,
        config_exists=config_path.exists(),
        docs_dir_exists=docs_dir.exists(),
        index_exists=index_path.exists(),
        declared_in_optional_docs=declared_optional,
        declared_in_dependency_group_docs=declared_group,
        material_declared_in_optional_docs=material_declared_optional,
        material_declared_in_dependency_group_docs=material_declared_group,
        material_theme_configured=_has_material_theme(config_text),
        material_palette_configured=_has_yaml_key(config_text, "palette"),
        configured_material_features=configured_material_features,
        build_command=(
            python,
            "-m",
            "mkdocs",
            "build",
            "--strict",
            "--config-file",
            str(config_path),
        ),
        serve_command=(
            python,
            "-m",
            "mkdocs",
            "serve",
            "--config-file",
            str(config_path),
            "--dev-addr",
            "127.0.0.1:8001",
        ),
    )


def format_mkdocs_site_summary(info: MkDocsSiteInfo | None = None) -> str:
    """Format MkDocs Markdown-site guidance for doctor and GUI output."""

    current = info or mkdocs_site_info()
    optional_docs = "ja" if current.declared_in_optional_docs else "nein"
    dependency_group = "ja" if current.declared_in_dependency_group_docs else "nein"
    material_optional_docs = "ja" if current.material_declared_in_optional_docs else "nein"
    material_dependency_group = (
        "ja" if current.material_declared_in_dependency_group_docs else "nein"
    )
    material_feature_status = (
        f"{len(current.configured_material_features)}/{len(MATERIAL_FEATURES)} "
        f"({', '.join(current.configured_material_features) or 'keine'})"
    )
    lines = [
        "MkDocs Site:",
        f"Distribution: {current.distribution_name}",
        f"Installiert: {'ja' if current.is_installed else 'nein'}",
        f"Version: {current.installed_version or 'nicht gefunden'}",
        "Docs-Abhaengigkeit: "
        f"optional-dependencies.docs={optional_docs}, dependency-groups.docs={dependency_group}",
        f"Material-Distribution: {current.material_distribution_name}",
        f"Material installiert: {'ja' if current.material_is_installed else 'nein'}",
        f"Material-Version: {current.material_installed_version or 'nicht gefunden'}",
        "Material-Abhaengigkeit: "
        "optional-dependencies.docs="
        f"{material_optional_docs}, dependency-groups.docs={material_dependency_group}",
        f"Material-Theme aktiv: {'ja' if current.material_theme_configured else 'nein'}",
        f"Material-Features: {material_feature_status}",
        f"Material-Palette: {'ja' if current.material_palette_configured else 'nein'}",
        f"Konfiguration: {current.config_path} ({_yes_no(current.config_exists)})",
        f"Markdown-Quelle: {current.docs_dir} ({_yes_no(current.docs_dir_exists)})",
        f"Startseite: {current.index_path} ({_yes_no(current.index_exists)})",
        f"Site-Ausgabe: {current.site_dir}",
        f"Build: {_format_command(current.build_command)}",
        f"Preview: {_format_command(current.serve_command)}",
    ]
    if not current.is_installed or not current.material_is_installed:
        lines.append(
            "Hinweis: Installiere die Docs-Gruppe, bevor MkDocs/Material Build/Serve laeuft."
        )
    lines.append(
        "Konzept: MkDocs baut eine statische Markdown-Site aus mkdocs.yml; "
        "Material liefert Navigation, Suche, Code-Actions, Palette und "
        "Markdown-nahe Inhaltskomponenten."
    )
    return "\n".join(lines)


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def _pyproject_declares_dependency_in_docs(
    pyproject_path: Path,
    dependency_name: str,
) -> tuple[bool, bool]:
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
        _has_dependency(optional_docs_dependencies, dependency_name),
        _has_dependency(group_docs_dependencies, dependency_name),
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


def _read_text_if_exists(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _has_material_theme(config_text: str) -> bool:
    return re.search(r"(?m)^\s*name:\s*material\s*$", config_text) is not None


def _has_yaml_key(config_text: str, key: str) -> bool:
    return re.search(rf"(?m)^\s*{re.escape(key)}:\s*$", config_text) is not None


def _format_command(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(args))


def _yes_no(value: bool) -> str:
    return "vorhanden" if value else "fehlt"
