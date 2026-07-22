from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

import aion
import aion.typer_cli as typer_cli
import aion.typer_support as typer_support


def test_typer_runtime_summary_reports_dependencies(monkeypatch) -> None:
    versions = {"typer": "0.25.1", "click": "8.4.0", "rich": "15.0.0"}
    monkeypatch.setattr(typer_support.metadata, "version", lambda name: versions[name])

    summary = typer_support.format_typer_runtime_summary()

    assert "Typer CLI:" in summary
    assert "Console-Script: aion-typer" in summary
    assert "Typer-Version: 0.25.1" in summary
    assert "Click-Version: 8.4.0" in summary
    assert "Rich-Version: 15.0.0" in summary
    assert "Completion: ja" in summary
    assert "rich-status" in summary
    assert "schema model-config" in summary


def test_typer_version_json_command() -> None:
    result = CliRunner().invoke(typer_cli.app, ["version", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {"version": aion.__version__}


def test_typer_schema_model_config_prints_json_schema() -> None:
    result = CliRunner().invoke(typer_cli.app, ["schema", "model-config", "--compact"])

    assert result.exit_code == 0
    schema = json.loads(result.stdout)
    assert schema["additionalProperties"] is False
    assert "experts_per_token" in schema["properties"]


def test_typer_schema_model_config_writes_file(tmp_path: Path) -> None:
    output = tmp_path / "schemas" / "model_config.json"

    result = CliRunner().invoke(
        typer_cli.app,
        ["schema", "model-config", "--output", str(output)],
    )

    assert result.exit_code == 0
    assert "Schema geschrieben" in result.stdout
    assert output.exists()
    assert "lora_dropout" in output.read_text(encoding="utf-8")


def test_typer_doctor_delegates_to_existing_report(monkeypatch) -> None:
    called = False

    def fake_doctor() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(typer_cli, "print_doctor_report", fake_doctor)

    result = CliRunner().invoke(typer_cli.app, ["doctor"])

    assert result.exit_code == 0
    assert called is True


def test_typer_rich_status_command() -> None:
    result = CliRunner().invoke(typer_cli.app, ["rich-status"])

    assert result.exit_code == 0
    assert "Rich Runtime" in result.stdout
    assert "Console" in result.stdout
    assert "Traceback" in result.stdout
