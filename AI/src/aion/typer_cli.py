"""Typed Typer entry point for Aion diagnostics and schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from aion import __version__
from aion.cli import print_doctor_report
from aion.config import model_config_json_schema
from aion.rich_support import render_rich_runtime_table
from aion.typer_support import format_typer_runtime_summary

__all__ = ["app", "main"]

app = typer.Typer(
    help="Type-hint-basierte Aion CLI fuer Diagnosen und Schemas.",
    no_args_is_help=True,
    add_completion=True,
    rich_markup_mode="rich",
)
schema_app = typer.Typer(
    help="JSON-Schema-Helfer fuer Aion-Konfigurationen.",
    no_args_is_help=True,
    add_completion=True,
    rich_markup_mode="rich",
)
app.add_typer(schema_app, name="schema")


@app.command()
def version(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Version als maschinenlesbares JSON ausgeben."),
    ] = False,
) -> None:
    """Print the Aion package version."""

    if json_output:
        typer.echo(json.dumps({"version": __version__}, ensure_ascii=True))
        return
    typer.echo(__version__)


@app.command()
def doctor() -> None:
    """Print the same diagnostic report as the main Aion CLI."""

    print_doctor_report()


@app.command("typer-status")
def typer_status() -> None:
    """Print Typer, Click, Rich, command, and completion readiness."""

    typer.echo(format_typer_runtime_summary())


@app.command("rich-status")
def rich_status() -> None:
    """Print Rich terminal component readiness as a rendered table."""

    typer.echo(render_rich_runtime_table(), nl=False)


@schema_app.command("model-config")
def model_config_schema(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optionaler JSON-Ausgabepfad."),
    ] = None,
    compact: Annotated[
        bool,
        typer.Option("--compact", help="JSON ohne Einrueckung ausgeben."),
    ] = False,
) -> None:
    """Print or write the JSON Schema for Aion's model configuration."""

    indent = None if compact else 2
    text = json.dumps(model_config_json_schema(), indent=indent, sort_keys=True, ensure_ascii=True)
    if not text.endswith("\n"):
        text += "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        typer.echo(f"Schema geschrieben: {output}")
        return
    typer.echo(text, nl=False)


def main() -> None:
    """Run the Typer CLI application."""

    app()


if __name__ == "__main__":
    main()
