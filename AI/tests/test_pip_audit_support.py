from __future__ import annotations

from pathlib import Path

import aion.pip_audit_support as pip_audit_support


def test_pip_audit_runtime_info_reports_declared_and_installed(
    monkeypatch,
    tmp_path: Path,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project.optional-dependencies]
dev = ["pip_audit>=2.10"]

[dependency-groups]
dev = ["pip-audit>=2.10"]
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pip_audit_support.metadata,
        "version",
        lambda distribution_name: "2.10.0",
    )
    monkeypatch.setattr(
        pip_audit_support.importlib_util,
        "find_spec",
        lambda module_name: object(),
    )

    info = pip_audit_support.pip_audit_runtime_info(
        python_executable=r"C:\Python\python.exe",
        root=tmp_path,
    )

    assert info.is_installed is True
    assert info.installed_version == "2.10.0"
    assert info.stdlib_venv_available is True
    assert info.is_runnable is True
    assert info.runtime_warning is None
    assert info.declared_in_optional_dev is True
    assert info.declared_in_dependency_group_dev is True
    assert info.audit_environment_command == (
        r"C:\Python\python.exe",
        "-m",
        "pip_audit",
        "--local",
    )
    assert info.audit_project_command[-1] == str(tmp_path.resolve())
    assert info.audit_project_json_command[-2:] == (
        str(tmp_path.resolve() / ".tmp" / "pip-audit-report.json"),
        str(tmp_path.resolve()),
    )
    assert info.audit_requirements_command is None


def test_pip_audit_runtime_info_reports_requirements_command(
    monkeypatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text("[dependency-groups]\ndev = []", encoding="utf-8")
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("torch==2.3.0\n", encoding="utf-8")

    def missing_distribution(distribution_name: str) -> str:
        raise pip_audit_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(pip_audit_support.metadata, "version", missing_distribution)
    monkeypatch.setattr(
        pip_audit_support.importlib_util,
        "find_spec",
        lambda module_name: None,
    )

    info = pip_audit_support.pip_audit_runtime_info(
        python_executable="python",
        root=tmp_path,
    )

    assert info.is_installed is False
    assert info.installed_version is None
    assert info.stdlib_venv_available is False
    assert info.is_runnable is False
    assert "nicht installiert" in str(info.runtime_warning)
    assert info.audit_requirements_command == (
        "python",
        "-m",
        "pip_audit",
        "--requirement",
        str(requirements),
        "--local",
    )


def test_format_pip_audit_summary_includes_limits_and_commands(tmp_path: Path) -> None:
    info = pip_audit_support.PipAuditRuntimeInfo(
        distribution_name="pip-audit",
        installed_version=None,
        is_installed=False,
        stdlib_venv_available=False,
        is_runnable=False,
        runtime_warning="pip-audit ist nicht installiert.",
        project_root=tmp_path,
        pyproject_path=tmp_path / "pyproject.toml",
        requirements_path=tmp_path / "requirements.txt",
        report_path=tmp_path / ".tmp" / "pip-audit-report.json",
        declared_in_optional_dev=True,
        declared_in_dependency_group_dev=True,
        audit_environment_command=("python", "-m", "pip_audit", "--local"),
        audit_project_command=("python", "-m", "pip_audit", str(tmp_path)),
        audit_project_json_command=(
            "python",
            "-m",
            "pip_audit",
            "--format",
            "json",
            "--output",
            str(tmp_path / ".tmp" / "pip-audit-report.json"),
            str(tmp_path),
        ),
        audit_fix_dry_run_command=(
            "python",
            "-m",
            "pip_audit",
            "--fix",
            "--dry-run",
            str(tmp_path),
        ),
        audit_requirements_command=None,
    )

    summary = pip_audit_support.format_pip_audit_summary(info)

    assert "Pip Audit:" in summary
    assert "Installiert: nein" in summary
    assert "Ausfuehrbar: nein" in summary
    assert "Stdlib venv: nein" in summary
    assert "optional-dependencies.dev=ja" in summary
    assert "pip-audit ist nicht installiert." in summary
    assert "Audit Runtime: python -m pip_audit --local" in summary
    assert "JSON-Report: python -m pip_audit --format json --output" in summary
    assert "Fix-Trockenlauf: python -m pip_audit --fix --dry-run" in summary
    assert "Exitcode: 0 = keine bekannten Schwachstellen" in summary
    assert "keine statische Codeanalyse" in summary
