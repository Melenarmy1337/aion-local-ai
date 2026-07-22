from __future__ import annotations

from importlib import metadata

import aion.rich_support as rich_support


def test_rich_runtime_summary_reports_components(monkeypatch) -> None:
    monkeypatch.setattr(rich_support.metadata, "version", lambda name: "15.0.0")

    summary = rich_support.format_rich_runtime_summary()

    assert "Rich Terminal:" in summary
    assert "Rich installiert: ja" in summary
    assert "Rich-Version: 15.0.0" in summary
    assert "Console Recording: ja" in summary
    assert "Console" in summary
    assert "Traceback" in summary


def test_rich_runtime_summary_handles_missing_package(monkeypatch) -> None:
    def raise_missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(rich_support.metadata, "version", raise_missing)

    summary = rich_support.format_rich_runtime_summary()

    assert "Rich installiert: nein" in summary
    assert "Rich-Version: nicht gefunden" in summary


def test_render_rich_runtime_table_contains_key_components() -> None:
    info = rich_support.RichRuntimeInfo(
        version="15.0.0",
        components=("Console", "Table", "Panel"),
        console_recording_enabled=True,
    )

    rendered = rich_support.render_rich_runtime_table(info, width=80)

    assert "Rich Runtime" in rendered
    assert "Distribution" in rendered
    assert "15.0.0" in rendered
    assert "Console" in rendered
    assert "Panel" in rendered
