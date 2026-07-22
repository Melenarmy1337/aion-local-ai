from __future__ import annotations

from pathlib import Path

import aion.microsoft_responsible_ai_support as microsoft_responsible_ai_support


def test_build_microsoft_responsible_ai_report_maps_six_values() -> None:
    report = microsoft_responsible_ai_support.build_microsoft_responsible_ai_report()

    names = {value.name for value in report.values}

    assert report.source_url == microsoft_responsible_ai_support.MICROSOFT_RESPONSIBLE_AI_SOURCE_URL
    assert names == {
        "Fairness",
        "Reliability and safety",
        "Privacy and security",
        "Transparency",
        "Accountability",
        "Inclusiveness",
    }
    assert "six core values" in report.source_topics
    assert "Responsible AI Dashboard" in report.source_topics
    assert report.implemented_values == 5
    assert len(report.practices) == 10


def test_format_microsoft_responsible_ai_summary_mentions_non_bias_controls() -> None:
    summary = microsoft_responsible_ai_support.format_microsoft_responsible_ai_summary()

    assert "Microsoft Responsible AI:" in summary
    assert "Fairness" in summary
    assert "Privacy and security" in summary
    assert "Responsible AI Dashboard" in summary
    assert "microsoft-responsible-ai-report" in summary
    assert "no blind training of discriminatory signals" in summary


def test_microsoft_responsible_ai_report_to_dict_is_stable() -> None:
    payload = microsoft_responsible_ai_support.build_microsoft_responsible_ai_report().to_dict()

    assert payload["format"] == "aion-microsoft-responsible-ai-report"
    assert payload["schema_version"] == 1
    assert payload["principles_url"] == (
        microsoft_responsible_ai_support.MICROSOFT_RESPONSIBLE_AI_PRINCIPLES_URL
    )
    assert payload["implemented_values"] == 5
    assert payload["total_values"] == 6
    assert payload["implemented_practices"] == 3
    assert payload["total_practices"] == 10


def test_write_microsoft_responsible_ai_report_writes_json_and_markdown(
    tmp_path: Path,
) -> None:
    report = microsoft_responsible_ai_support.build_microsoft_responsible_ai_report()

    json_path, markdown_path = (
        microsoft_responsible_ai_support.write_microsoft_responsible_ai_report(
            report,
            tmp_path / "reports",
        )
    )

    assert json_path == tmp_path / "reports" / "microsoft_responsible_ai_report.json"
    assert markdown_path == tmp_path / "reports" / "microsoft_responsible_ai_report.md"
    assert "aion-microsoft-responsible-ai-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Microsoft Responsible AI Readiness Report" in markdown
    assert "| Name | Source signal | Aion control | Status | Artifact |" in markdown
