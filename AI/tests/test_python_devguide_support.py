from pathlib import Path

import aion.python_devguide_support as devguide_support


def test_build_python_devguide_report_maps_source_topics(tmp_path: Path) -> None:
    project = tmp_path / "AI"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='aion'\n", encoding="utf-8")
    (project / "python.bat").write_text("@echo off\n", encoding="utf-8")
    (project / "tests").mkdir()
    docs = project / "docs"
    docs.mkdir()
    sphinx = docs / "sphinx"
    sphinx.mkdir()
    (sphinx / "api.rst").write_text("API\n===\n", encoding="utf-8")
    (tmp_path / ".pre-commit-config.yaml").write_text("repos: []\n", encoding="utf-8")
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "python.yml").write_text("name: Python\n", encoding="utf-8")

    report = devguide_support.build_python_devguide_report(root=project)

    assert report.source_url == devguide_support.PYTHON_DEVGUIDE_SOURCE_URL
    assert "running and writing tests" in report.source_topics
    assert "issues and triaging" in report.source_topics
    assert report.ready_checks == 7
    assert {check.name for check in report.missing_checks} == {
        "Issue-Templates",
        "Code of Conduct",
    }
    assert [command.name for command in report.commands] == [
        "Tests",
        "Format-Check",
        "Lint",
        "Typing",
        "Pre-Commit",
        "Doctor",
    ]
    payload = report.to_dict()
    assert payload["format"] == "aion-python-devguide-report"
    assert payload["ready_checks"] == 7


def test_format_python_devguide_summary_reports_missing_structure(tmp_path: Path) -> None:
    project = tmp_path / "AI"
    project.mkdir()

    summary = devguide_support.format_python_devguide_summary(
        devguide_support.build_python_devguide_report(root=project)
    )

    assert "Python Developer Workflow:" in summary
    assert "Readiness:" in summary
    assert "Issue-Templates" in summary
    assert "Code of Conduct" in summary
    assert "python-devguide-report" in summary


def test_write_python_devguide_report_writes_json_and_markdown(tmp_path: Path) -> None:
    project = tmp_path / "AI"
    project.mkdir()
    report = devguide_support.build_python_devguide_report(root=project)

    json_path, markdown_path = devguide_support.write_python_devguide_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "python_devguide_report.json"
    assert markdown_path == tmp_path / "reports" / "python_devguide_report.md"
    assert "aion-python-devguide-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Python Developer Workflow Report" in markdown
    assert "| Check | Source topic | Status | Path |" in markdown
