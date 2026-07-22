from __future__ import annotations

from pathlib import Path

from aion.changelog import (
    CHANGELOG_SECTION_TYPES,
    ChangelogInfo,
    ChangelogRelease,
    format_changelog_summary,
    inspect_changelog,
)


def test_project_changelog_follows_keep_a_changelog_contract(project_root_path: Path) -> None:
    info = inspect_changelog(project_root_path / "CHANGELOG.md")

    assert info.exists is True
    assert info.has_title is True
    assert info.has_unreleased is True
    assert info.mentions_keep_a_changelog is True
    assert info.mentions_semantic_versioning is True
    assert info.follows_keep_a_changelog is True
    assert info.problems == ()
    assert info.releases[0].name == "Unreleased"
    assert info.latest_release == ChangelogRelease(
        name="0.1.0",
        date="2026-07-03",
        yanked=False,
        sections=("Added",),
    )


def test_changelog_section_types_match_keep_a_changelog_order() -> None:
    assert CHANGELOG_SECTION_TYPES == (
        "Added",
        "Changed",
        "Deprecated",
        "Removed",
        "Fixed",
        "Security",
    )


def test_format_changelog_summary_reports_project_state(project_root_path: Path) -> None:
    summary = format_changelog_summary(inspect_changelog(project_root_path / "CHANGELOG.md"))

    assert "Changelog:" in summary
    assert "Vorhanden: ja" in summary
    assert "Keep-a-Changelog: ja" in summary
    assert "Unreleased: ja" in summary
    assert "SemVer-Hinweis: ja" in summary
    assert "Releases: 1" in summary
    assert "Letzte Version: 0.1.0 (2026-07-03)" in summary
    assert "Letzte Abschnitte: Added" in summary


def test_inspect_changelog_reports_missing_file(tmp_path: Path) -> None:
    info = inspect_changelog(tmp_path / "CHANGELOG.md")

    assert info.exists is False
    assert info.follows_keep_a_changelog is False
    assert info.problems == ("CHANGELOG.md fehlt.",)


def test_inspect_changelog_reports_bad_release_heading_and_section(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "\n".join(
            [
                "# Changelog",
                "",
                "Based on Keep a Changelog and Semantic Versioning.",
                "",
                "## 1.0.0 - 2026/07/03",
                "",
                "### Improved",
                "",
                "- Human-readable but not standardized.",
            ]
        ),
        encoding="utf-8",
    )

    info = inspect_changelog(changelog)

    assert info.exists is True
    assert info.follows_keep_a_changelog is False
    assert "Keine Release-Abschnitte gefunden." in info.problems
    assert any("Release-Ueberschrift ist nicht linkbar" in item for item in info.problems)


def test_inspect_changelog_reports_unsorted_sections(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "\n".join(
            [
                "# Changelog",
                "",
                "Based on Keep a Changelog and Semantic Versioning.",
                "",
                "## [Unreleased]",
                "",
                "### Fixed",
                "",
                "- Later section first.",
                "",
                "### Added",
                "",
                "- Earlier section second.",
                "",
                "## [1.0.0] - 2026-07-03",
                "",
                "### Added",
                "",
                "- Initial release.",
            ]
        ),
        encoding="utf-8",
    )

    info = inspect_changelog(changelog)

    assert info.follows_keep_a_changelog is False
    assert any("nicht sortiert" in item for item in info.problems)


def test_format_changelog_summary_includes_problems(tmp_path: Path) -> None:
    info = ChangelogInfo(
        path=tmp_path / "CHANGELOG.md",
        exists=False,
        problems=("CHANGELOG.md fehlt.",),
    )

    summary = format_changelog_summary(info)

    assert "Keep-a-Changelog: nein" in summary
    assert "Hinweise: CHANGELOG.md fehlt." in summary
