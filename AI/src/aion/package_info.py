"""Report Aion packaging metadata at runtime."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from aion import __version__
from aion.semver import SemanticVersionError, format_semantic_version_summary

__all__ = [
    "DISTRIBUTION_NAME",
    "IMPORT_PACKAGE_NAME",
    "PackageRuntimeInfo",
    "dependency_group_names",
    "format_pip_install_summary",
    "format_package_runtime_summary",
    "package_runtime_info",
]

DISTRIBUTION_NAME = "aion-local-ai"
IMPORT_PACKAGE_NAME = "aion"


@dataclass(frozen=True, slots=True)
class PackageRuntimeInfo:
    """Describe the import package and its installed distribution metadata."""

    distribution_name: str
    import_name: str
    import_version: str
    installed_version: str | None
    installed_location: Path | None
    is_installed_distribution: bool


def package_runtime_info(
    distribution_name: str = DISTRIBUTION_NAME,
) -> PackageRuntimeInfo:
    """Return metadata for the active Aion distribution when it is installed."""

    try:
        distribution = metadata.distribution(distribution_name)
    except metadata.PackageNotFoundError:
        return PackageRuntimeInfo(
            distribution_name=distribution_name,
            import_name=IMPORT_PACKAGE_NAME,
            import_version=__version__,
            installed_version=None,
            installed_location=None,
            is_installed_distribution=False,
        )

    return PackageRuntimeInfo(
        distribution_name=distribution_name,
        import_name=IMPORT_PACKAGE_NAME,
        import_version=__version__,
        installed_version=distribution.version,
        installed_location=Path(str(distribution.locate_file(""))).resolve(),
        is_installed_distribution=True,
    )


def format_package_runtime_summary(
    info: PackageRuntimeInfo | None = None,
) -> str:
    """Format package metadata for doctor output."""

    current = info or package_runtime_info()
    lines = [
        "Python Package:",
        f"Distribution: {current.distribution_name}",
        f"Import-Package: {current.import_name}",
        f"Import-Version: {current.import_version}",
        f"Import-{_format_semver_status(current.import_version)}",
        f"Installiert: {'ja' if current.is_installed_distribution else 'nein'}",
    ]
    if current.installed_version is not None:
        lines.append(f"Distribution-Version: {current.installed_version}")
        lines.append(f"Distribution-{_format_semver_status(current.installed_version)}")
    if current.installed_location is not None:
        lines.append(f"Distribution-Pfad: {current.installed_location}")
    if (
        current.installed_version is not None
        and current.installed_version != current.import_version
    ):
        lines.append(
            "Hinweis: Import-Version und installierte Distribution-Version unterscheiden sich."
        )
    return "\n".join(lines)


def _format_semver_status(version: str) -> str:
    try:
        return format_semantic_version_summary(version)
    except SemanticVersionError as exc:
        return f"SemVer: nein ({exc})"


def _project_pyproject_path() -> Path:
    from aion.runtime import project_root

    return project_root() / "pyproject.toml"


def dependency_group_names(pyproject_path: Path | None = None) -> tuple[str, ...]:
    """Return standardized pip dependency groups declared in pyproject.toml."""

    path = pyproject_path or _project_pyproject_path()
    try:
        pyproject = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError, tomllib.TOMLDecodeError:
        return ()
    dependency_groups = pyproject.get("dependency-groups")
    if not isinstance(dependency_groups, Mapping):
        return ()
    return tuple(sorted(key for key in dependency_groups if isinstance(key, str)))


def _format_command(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(args))


def format_pip_install_summary(
    *,
    python_executable: str | None = None,
    pyproject_path: Path | None = None,
) -> str:
    """Format pip commands that match Aion's pyproject-based dependency setup."""

    python = python_executable or sys.executable
    groups = dependency_group_names(pyproject_path)
    lines = [
        "Pip Installation:",
        f"Projekt-Install: {_format_command([python, '-m', 'pip', 'install', '-e', '.'])}",
        "Upgrade-Strategie: only-if-needed (pip default)",
    ]
    if groups:
        lines.append(f"Dependency-Groups: {', '.join(groups)}")
        for group in groups:
            lines.append(
                "Install-Gruppe "
                f"{group}: {_format_command([python, '-m', 'pip', 'install', '--group', group])}"
            )
    else:
        lines.append("Dependency-Groups: keine")
    lines.append(
        "Hinweis: pip liest Projekt-Abhaengigkeiten aus pyproject.toml; "
        "requirements.txt wird nicht automatisch entdeckt."
    )
    return "\n".join(lines)
