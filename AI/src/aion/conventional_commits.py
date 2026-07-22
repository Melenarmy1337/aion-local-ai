"""Parse and validate Conventional Commits commit messages."""

from __future__ import annotations

import re
from dataclasses import dataclass

from aion.semver import SemVerImpact

__all__ = [
    "ConventionalCommit",
    "ConventionalCommitError",
    "Footer",
    "SemVerImpact",
    "format_conventional_commit_summary",
    "parse_conventional_commit",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[A-Za-z0-9._/-]+)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>[A-Za-z0-9-]+|BREAKING CHANGE)(?:: | #)(?P<value>.+)$")
_BREAKING_FOOTER_TOKENS = {"BREAKING CHANGE", "BREAKING-CHANGE"}


class ConventionalCommitError(ValueError):
    """Raised when a commit message does not follow Conventional Commits."""


@dataclass(frozen=True, slots=True)
class Footer:
    """Represent one parsed Conventional Commits footer line."""

    token: str
    value: str


@dataclass(frozen=True, slots=True)
class ConventionalCommit:
    """Represent the structured parts of a Conventional Commits message."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    semver_impact: SemVerImpact
    body: str
    footers: tuple[Footer, ...]


def parse_conventional_commit(message: str) -> ConventionalCommit:
    """Parse and validate a Conventional Commits message."""

    normalized = message.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip("\n")
    if not normalized.strip():
        raise ConventionalCommitError("Commit-Message ist leer.")

    lines = normalized.split("\n")
    header = lines[0].rstrip()
    header_match = _HEADER_RE.match(header)
    if header_match is None:
        raise ConventionalCommitError(
            "Erwartet wird '<type>[optional scope][!]: <description>', "
            "z.B. 'feat(gui): add loss chart'."
        )

    if len(lines) > 1 and lines[1].strip():
        raise ConventionalCommitError(
            "Body oder Footer muessen eine Leerzeile nach der Beschreibung beginnen."
        )

    commit_type = header_match.group("type").lower()
    scope = header_match.group("scope")
    description = header_match.group("description").strip()
    if not description:
        raise ConventionalCommitError("Beschreibung nach ': ' darf nicht leer sein.")

    body_lines = tuple(lines[2:]) if len(lines) > 2 else ()
    footers = _parse_footers(body_lines)
    breaking = bool(header_match.group("breaking")) or any(
        footer.token in _BREAKING_FOOTER_TOKENS for footer in footers
    )
    semver_impact = _semver_impact(commit_type, breaking)
    return ConventionalCommit(
        type=commit_type,
        scope=scope,
        description=description,
        breaking=breaking,
        semver_impact=semver_impact,
        body="\n".join(body_lines).strip("\n"),
        footers=footers,
    )


def format_conventional_commit_summary(commit: ConventionalCommit) -> str:
    """Format a concise human-readable Conventional Commits summary."""

    scope = f" scope={commit.scope}" if commit.scope else ""
    breaking = "ja" if commit.breaking else "nein"
    return (
        "Conventional Commit: ok "
        f"type={commit.type}{scope} semver={commit.semver_impact} breaking={breaking}"
    )


def _parse_footers(lines: tuple[str, ...]) -> tuple[Footer, ...]:
    footers: list[Footer] = []
    for raw_line in lines:
        line = raw_line.rstrip()
        match = _FOOTER_RE.match(line)
        if match is None:
            continue
        token = match.group("token")
        if token == "BREAKING-CHANGE":
            token = "BREAKING CHANGE"
        footers.append(Footer(token=token, value=match.group("value").strip()))
    return tuple(footers)


def _semver_impact(commit_type: str, breaking: bool) -> SemVerImpact:
    if breaking:
        return "major"
    if commit_type == "feat":
        return "minor"
    if commit_type == "fix":
        return "patch"
    return "none"
