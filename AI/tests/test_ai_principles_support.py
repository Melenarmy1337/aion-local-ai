from __future__ import annotations

from pathlib import Path

import aion.ai_principles_support as ai_principles_support


def test_build_ai_principles_report_maps_responsible_ai_contract() -> None:
    report = ai_principles_support.build_ai_principles_report()

    names = {checkpoint.name for checkpoint in report.checkpoints}

    assert report.source_url == ai_principles_support.AI_PRINCIPLES_SOURCE_URL
    assert "avoid unfair bias" in report.source_topics
    assert "Unfair bias mitigation" in names
    assert "Grounded uncertainty" in names
    assert "Simple structured model information" in names
    assert report.ready_checkpoints < len(report.checkpoints)


def test_format_ai_principles_summary_mentions_existing_aion_mechanisms() -> None:
    summary = ai_principles_support.format_ai_principles_summary()

    assert "Google AI Principles:" in summary
    assert "avoid unfair bias" in summary
    assert "Grounded uncertainty" in summary
    assert "Privacy and security" in summary
    assert "ai-principles-report" in summary
    assert "model_card" in summary


def test_ai_principles_report_to_dict_is_stable() -> None:
    payload = ai_principles_support.build_ai_principles_report().to_dict()

    assert payload["format"] == "aion-ai-principles-report"
    assert payload["canonical_url"] == ai_principles_support.AI_PRINCIPLES_CANONICAL_URL
    assert payload["ready_checkpoints"] == 8
    assert payload["total_checkpoints"] == 10


def test_write_ai_principles_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = ai_principles_support.build_ai_principles_report()

    json_path, markdown_path = ai_principles_support.write_ai_principles_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "ai_principles_report.json"
    assert markdown_path == tmp_path / "reports" / "ai_principles_report.md"
    assert "aion-ai-principles-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Google AI Principles Readiness Report" in markdown
    assert "| Name | Source topic | Aion mechanism | Status | Artifact |" in markdown
