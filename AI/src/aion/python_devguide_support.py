"""Map the Python Developer's Guide contribution workflow onto Aion."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from aion.runtime import project_root

__all__ = [
    "PYTHON_DEVGUIDE_MARKDOWN_FILE",
    "PYTHON_DEVGUIDE_REPORT_FILE",
    "PYTHON_DEVGUIDE_SOURCE_URL",
    "PythonDevguideCheck",
    "PythonDevguideCommand",
    "PythonDevguideReport",
    "build_python_devguide_report",
    "format_python_devguide_summary",
    "python_devguide_markdown_path",
    "python_devguide_report_path",
    "render_python_devguide_report_markdown",
    "write_python_devguide_report",
]

PYTHON_DEVGUIDE_SOURCE_URL = "https://devguide.python.org/"
PYTHON_DEVGUIDE_REPORT_FILE = "python_devguide_report.json"
PYTHON_DEVGUIDE_MARKDOWN_FILE = "python_devguide_report.md"
_SOURCE_TOPICS = (
    "contributing",
    "setup and building",
    "running and writing tests",
    "documentation",
    "issues and triaging",
    "lifecycle of a pull request",
    "code of conduct",
    "buildbots and coverage",
)


@dataclass(frozen=True, slots=True)
class PythonDevguideCheck:
    """Represent one source-derived developer workflow readiness check."""

    name: str
    source_topic: str
    path: Path
    exists: bool
    aion_meaning: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible readiness check."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "path": str(self.path),
            "exists": self.exists,
            "aion_meaning": self.aion_meaning,
        }


@dataclass(frozen=True, slots=True)
class PythonDevguideCommand:
    """Represent one repeatable Aion developer command."""

    name: str
    source_topic: str
    purpose: str
    command: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible command description."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "purpose": self.purpose,
            "command": _command_text(self.command),
            "argv": list(self.command),
        }


@dataclass(frozen=True, slots=True)
class PythonDevguideReport:
    """Represent Aion's Python Developer's Guide workflow report."""

    project_root: Path
    repository_root: Path
    source_url: str
    source_topics: tuple[str, ...]
    checks: tuple[PythonDevguideCheck, ...]
    commands: tuple[PythonDevguideCommand, ...]

    @property
    def ready_checks(self) -> int:
        """Return the number of checks whose files already exist."""

        return sum(1 for check in self.checks if check.exists)

    @property
    def missing_checks(self) -> tuple[PythonDevguideCheck, ...]:
        """Return checks whose source-derived files are not present yet."""

        return tuple(check for check in self.checks if not check.exists)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible report."""

        return {
            "format": "aion-python-devguide-report",
            "schema_version": 1,
            "project_root": str(self.project_root),
            "repository_root": str(self.repository_root),
            "source_url": self.source_url,
            "source_topics": list(self.source_topics),
            "ready_checks": self.ready_checks,
            "total_checks": len(self.checks),
            "checks": [check.to_dict() for check in self.checks],
            "commands": [command.to_dict() for command in self.commands],
        }


def build_python_devguide_report(*, root: Path | None = None) -> PythonDevguideReport:
    """Build a Python Developer's Guide workflow report for Aion."""

    current_root = (root or project_root()).resolve()
    repository_root = current_root.parent
    python_launcher = current_root / "python.bat"
    checks = (
        _check(
            "Projektmetadaten",
            "setup and building",
            current_root / "pyproject.toml",
            "Deklariert Paket, Abhaengigkeiten und Tool-Konfiguration.",
        ),
        _check(
            "Lokaler Python-Launcher",
            "setup and building",
            python_launcher,
            "Startet die projektlokale Python-Runtime fuer reproduzierbare Befehle.",
        ),
        _check(
            "Test-Suite",
            "running and writing tests",
            current_root / "tests",
            "Buendelt die Aion-Regressionstests fuer Codeaenderungen.",
        ),
        _check(
            "Pre-Commit-Konfiguration",
            "lifecycle of a pull request",
            repository_root / ".pre-commit-config.yaml",
            "Spiegelt lokale Format-, Lint- und Typchecks vor Pull Requests.",
        ),
        _check(
            "Python-CI",
            "buildbots and coverage",
            repository_root / ".github" / "workflows" / "python.yml",
            "Laesst Tests und Qualitaetschecks auf GitHub Actions laufen.",
        ),
        _check(
            "Dokumentationsquellen",
            "documentation",
            current_root / "docs",
            "Haelt Benutzer-, Quellen- und API-Dokumentation versioniert.",
        ),
        _check(
            "Sphinx-API-Referenz",
            "documentation",
            current_root / "docs" / "sphinx" / "api.rst",
            "Macht leichte diagnostische Module per Autodoc sichtbar.",
        ),
        _check(
            "Issue-Templates",
            "issues and triaging",
            repository_root / ".github" / "ISSUE_TEMPLATE",
            "Wuerde Fehlerberichte und Triage-Daten strukturiert erfassen.",
        ),
        _check(
            "Code of Conduct",
            "code of conduct",
            repository_root / "CODE_OF_CONDUCT.md",
            "Wuerde Beitragsregeln sichtbar machen; die Quelle nennt diesen Bereich explizit.",
        ),
    )
    commands = (
        PythonDevguideCommand(
            name="Tests",
            source_topic="running and writing tests",
            purpose="Fuehrt die gesamte Aion-Test-Suite aus.",
            command=(str(python_launcher), "-m", "pytest"),
        ),
        PythonDevguideCommand(
            name="Format-Check",
            source_topic="lifecycle of a pull request",
            purpose="Prueft Codeformatierung ohne Dateien zu veraendern.",
            command=(str(python_launcher), "-m", "ruff", "format", "--check", "."),
        ),
        PythonDevguideCommand(
            name="Lint",
            source_topic="lifecycle of a pull request",
            purpose="Prueft Python-Code gegen die Aion-Ruff-Regeln.",
            command=(str(python_launcher), "-m", "ruff", "check", "."),
        ),
        PythonDevguideCommand(
            name="Typing",
            source_topic="lifecycle of a pull request",
            purpose="Prueft typisierte Aion-Quellen mit MyPy.",
            command=(str(python_launcher), "-m", "mypy", "src"),
        ),
        PythonDevguideCommand(
            name="Pre-Commit",
            source_topic="lifecycle of a pull request",
            purpose="Fuehrt denselben lokalen Gate wie vor einem Commit aus.",
            command=(str(python_launcher), "-m", "pre_commit", "run", "--all-files"),
        ),
        PythonDevguideCommand(
            name="Doctor",
            source_topic="setup and building",
            purpose="Zeigt Runtime-, Tool- und Workflow-Readiness.",
            command=(str(python_launcher), "-m", "aion.cli", "doctor"),
        ),
    )
    return PythonDevguideReport(
        project_root=current_root,
        repository_root=repository_root,
        source_url=PYTHON_DEVGUIDE_SOURCE_URL,
        source_topics=_SOURCE_TOPICS,
        checks=checks,
        commands=commands,
    )


def format_python_devguide_summary(report: PythonDevguideReport | None = None) -> str:
    """Format Python Developer's Guide workflow readiness for doctor and GUI."""

    current = report or build_python_devguide_report()
    missing = ", ".join(check.name for check in current.missing_checks) or "keine"
    commands = "; ".join(command.name for command in current.commands)
    return "\n".join(
        [
            "Python Developer Workflow:",
            f"Quelle: {current.source_url}",
            f"Projektroot: {current.project_root}",
            f"Readiness: {current.ready_checks}/{len(current.checks)} Checks vorhanden",
            f"Fehlende Struktur: {missing}",
            "Themen: " + "; ".join(current.source_topics),
            "Kernbefehle: " + commands,
            "Aion-Report: aion python-devguide-report --output-dir reports/python-devguide",
            (
                "Konzept: Der Python Developer's Guide verbindet Contribution-Workflow, "
                "Setup/Build, Tests, Doku, Issue-Triage, PR-Lifecycle und Code of Conduct."
            ),
        ]
    )


def python_devguide_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a Python Developer's Guide report."""

    return output_dir / PYTHON_DEVGUIDE_REPORT_FILE


def python_devguide_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a Python Developer's Guide report."""

    return output_dir / PYTHON_DEVGUIDE_MARKDOWN_FILE


def write_python_devguide_report(
    report: PythonDevguideReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a Python Developer's Guide report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or python_devguide_report_path(output_dir)
    markdown_path = markdown_output or python_devguide_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_python_devguide_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_python_devguide_report_markdown(report: PythonDevguideReport) -> str:
    """Render a compact Markdown report for Aion's developer workflow."""

    lines = [
        "# Python Developer Workflow Report",
        "",
        f"- Source: {report.source_url}",
        f"- Project root: `{report.project_root}`",
        f"- Readiness: {report.ready_checks}/{len(report.checks)}",
        "",
        "## Checks",
        "",
        "| Check | Source topic | Status | Path |",
        "| --- | --- | --- | --- |",
    ]
    for check in report.checks:
        status = "ok" if check.exists else "missing"
        lines.append(f"| {check.name} | {check.source_topic} | {status} | `{check.path}` |")
    lines.extend(["", "## Commands", ""])
    for command in report.commands:
        lines.extend(
            [
                f"### {command.name}",
                "",
                command.purpose,
                "",
                f"- Source topic: {command.source_topic}",
                f"- Command: `{_command_text(command.command)}`",
                "",
            ]
        )
    return "\n".join(lines)


def _check(name: str, source_topic: str, path: Path, aion_meaning: str) -> PythonDevguideCheck:
    return PythonDevguideCheck(
        name=name,
        source_topic=source_topic,
        path=path,
        exists=path.exists(),
        aion_meaning=aion_meaning,
    )


def _command_text(command: tuple[str, ...]) -> str:
    return subprocess.list2cmdline(list(command))
