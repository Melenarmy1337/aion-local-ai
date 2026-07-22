"""Inspect Aion's human-readable Keep a Changelog file."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from aion.runtime import project_path
from aion.semver import SemanticVersionError, compare_semantic_versions, parse_semantic_version

__all__ = [
    "CHANGELOG_SECTION_TYPES",
    "ChangelogInfo",
    "ChangelogRelease",
    "format_changelog_summary",
    "inspect_changelog",
]

CHANGELOG_SECTION_TYPES = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
_RELEASE_HEADING_RE = re.compile(
    r"^## \[(?P<name>[^\]]+)\](?: - (?P<date>\d{4}-\d{2}-\d{2})(?: (?P<flag>\[YANKED\]))?)?$"
)
_SECTION_HEADING_RE = re.compile(r"^### (?P<section>.+)$")


@dataclass(frozen=True, slots=True)
class ChangelogRelease:
    """Represent one Keep a Changelog version section."""

    name: str
    date: str | None
    yanked: bool
    sections: tuple[str, ...]

    @property
    def is_unreleased(self) -> bool:
        """Return whether this section tracks unreleased changes."""

        return self.name.lower() == "unreleased"


@dataclass(frozen=True, slots=True)
class ChangelogInfo:
    """Describe the current changelog structure and validation notes."""

    path: Path
    exists: bool
    has_title: bool = False
    mentions_keep_a_changelog: bool = False
    mentions_semantic_versioning: bool = False
    releases: tuple[ChangelogRelease, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def has_unreleased(self) -> bool:
        """Return whether the changelog has an Unreleased section."""

        return any(release.is_unreleased for release in self.releases)

    @property
    def versioned_releases(self) -> tuple[ChangelogRelease, ...]:
        """Return all release sections that are not Unreleased."""

        return tuple(release for release in self.releases if not release.is_unreleased)

    @property
    def latest_release(self) -> ChangelogRelease | None:
        """Return the latest versioned release section, if present."""

        return self.versioned_releases[0] if self.versioned_releases else None

    @property
    def follows_keep_a_changelog(self) -> bool:
        """Return whether the changelog follows Aion's Keep a Changelog contract."""

        return (
            self.exists
            and self.has_title
            and self.has_unreleased
            and self.mentions_keep_a_changelog
            and self.mentions_semantic_versioning
            and not self.problems
        )


def inspect_changelog(path: Path | None = None) -> ChangelogInfo:
    """Inspect a changelog using Aion's Keep a Changelog conventions."""

    changelog_path = path or project_path("CHANGELOG.md")
    if not changelog_path.exists():
        return ChangelogInfo(
            path=changelog_path,
            exists=False,
            problems=("CHANGELOG.md fehlt.",),
        )

    text = changelog_path.read_text(encoding="utf-8")
    releases, problems = _parse_releases(text)
    problems.extend(_release_order_problems(releases))
    return ChangelogInfo(
        path=changelog_path,
        exists=True,
        has_title=bool(re.search(r"^# Changelog$", text, flags=re.MULTILINE)),
        mentions_keep_a_changelog="keep a changelog" in text.lower(),
        mentions_semantic_versioning="semantic versioning" in text.lower(),
        releases=tuple(releases),
        problems=tuple(problems),
    )


def format_changelog_summary(info: ChangelogInfo | None = None) -> str:
    """Format changelog diagnostics for doctor output."""

    current = info or inspect_changelog()
    lines = [
        "Changelog:",
        f"Pfad: {current.path}",
        f"Vorhanden: {'ja' if current.exists else 'nein'}",
        f"Keep-a-Changelog: {'ja' if current.follows_keep_a_changelog else 'nein'}",
        f"Unreleased: {'ja' if current.has_unreleased else 'nein'}",
        f"SemVer-Hinweis: {'ja' if current.mentions_semantic_versioning else 'nein'}",
        f"Releases: {len(current.versioned_releases)}",
    ]
    latest = current.latest_release
    if latest is not None:
        yanked = " [YANKED]" if latest.yanked else ""
        lines.append(f"Letzte Version: {latest.name} ({latest.date or 'ohne Datum'}){yanked}")
        lines.append(f"Letzte Abschnitte: {', '.join(latest.sections) or 'keine'}")
    if current.problems:
        lines.append(f"Hinweise: {'; '.join(current.problems)}")
    return "\n".join(lines)


def _parse_releases(text: str) -> tuple[list[ChangelogRelease], list[str]]:
    releases: list[ChangelogRelease] = []
    problems: list[str] = []
    current_name: str | None = None
    current_date: str | None = None
    current_yanked = False
    current_sections: list[str] = []

    def flush_current() -> None:
        nonlocal current_name, current_date, current_yanked, current_sections
        if current_name is None:
            return
        releases.append(
            ChangelogRelease(
                name=current_name,
                date=current_date,
                yanked=current_yanked,
                sections=tuple(current_sections),
            )
        )
        current_name = None
        current_date = None
        current_yanked = False
        current_sections = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.rstrip()
        if line.startswith("## "):
            match = _RELEASE_HEADING_RE.match(line)
            if match is None:
                problems.append(f"Zeile {line_number}: Release-Ueberschrift ist nicht linkbar.")
                continue
            flush_current()
            current_name = match.group("name")
            current_date = match.group("date")
            current_yanked = bool(match.group("flag"))
            _validate_release_heading(current_name, current_date, line_number, problems)
            continue
        if current_name is None:
            continue
        section_match = _SECTION_HEADING_RE.match(line)
        if section_match is None:
            continue
        section = section_match.group("section")
        _validate_section(section, current_sections, line_number, problems)
        current_sections.append(section)

    flush_current()
    if not releases:
        problems.append("Keine Release-Abschnitte gefunden.")
    return releases, problems


def _validate_release_heading(
    name: str,
    date: str | None,
    line_number: int,
    problems: list[str],
) -> None:
    if name.lower() == "unreleased":
        if date is not None:
            problems.append(f"Zeile {line_number}: Unreleased darf kein Release-Datum haben.")
        return
    try:
        parse_semantic_version(name)
    except SemanticVersionError as exc:
        problems.append(f"Zeile {line_number}: Version {name!r} ist kein SemVer ({exc}).")
    if date is None:
        problems.append(f"Zeile {line_number}: Release {name!r} braucht ein ISO-Datum.")


def _validate_section(
    section: str,
    current_sections: list[str],
    line_number: int,
    problems: list[str],
) -> None:
    if section not in CHANGELOG_SECTION_TYPES:
        problems.append(f"Zeile {line_number}: Unbekannter Changelog-Abschnitt {section!r}.")
        return
    if section in current_sections:
        problems.append(f"Zeile {line_number}: Doppelter Changelog-Abschnitt {section!r}.")
        return
    section_index = CHANGELOG_SECTION_TYPES.index(section)
    previous_indexes = [CHANGELOG_SECTION_TYPES.index(item) for item in current_sections]
    if previous_indexes and section_index < previous_indexes[-1]:
        problems.append(f"Zeile {line_number}: Abschnitt {section!r} ist nicht sortiert.")


def _release_order_problems(releases: list[ChangelogRelease]) -> list[str]:
    problems: list[str] = []
    versioned = [release for release in releases if not release.is_unreleased]
    for previous, current in zip(versioned[:-1], versioned[1:], strict=True):
        try:
            if compare_semantic_versions(previous.name, current.name) <= 0:
                problems.append(
                    f"Release-Reihenfolge ist nicht absteigend: {previous.name} vor {current.name}."
                )
        except SemanticVersionError:
            continue
    return problems
