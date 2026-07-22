"""Parse, compare and bump Semantic Versioning 2.0.0 versions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "SemVerImpact",
    "SemanticVersion",
    "SemanticVersionError",
    "bump_semantic_version",
    "compare_semantic_versions",
    "format_semantic_version_summary",
    "parse_semantic_version",
]

SemVerImpact = Literal["major", "minor", "patch", "none"]

_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\."
    r"(?P<minor>0|[1-9]\d*)\."
    r"(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class SemanticVersionError(ValueError):
    """Raised when a version string is not valid SemVer 2.0.0."""


@dataclass(frozen=True, slots=True)
class SemanticVersion:
    """Represent a parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def is_initial_development(self) -> bool:
        """Return whether this version is in the SemVer 0.y.z development phase."""

        return self.major == 0

    @property
    def is_prerelease(self) -> bool:
        """Return whether this version has pre-release identifiers."""

        return bool(self.prerelease)

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        prerelease = f"-{'.'.join(self.prerelease)}" if self.prerelease else ""
        build = f"+{'.'.join(self.build)}" if self.build else ""
        return f"{base}{prerelease}{build}"


def parse_semantic_version(version: str) -> SemanticVersion:
    """Parse a SemVer 2.0.0 string into a structured version."""

    normalized = version.strip()
    match = _SEMVER_RE.fullmatch(normalized)
    if match is None:
        raise SemanticVersionError(
            "Erwartet wird SemVer 2.0.0: MAJOR.MINOR.PATCH"
            "[-prerelease][+build], ohne fuehrende Nullen."
        )
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemanticVersion(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def compare_semantic_versions(
    left: str | SemanticVersion,
    right: str | SemanticVersion,
) -> int:
    """Compare two SemVer versions by precedence, ignoring build metadata."""

    left_version = _coerce_version(left)
    right_version = _coerce_version(right)
    left_core = (left_version.major, left_version.minor, left_version.patch)
    right_core = (right_version.major, right_version.minor, right_version.patch)
    if left_core < right_core:
        return -1
    if left_core > right_core:
        return 1
    return _compare_prerelease(left_version.prerelease, right_version.prerelease)


def bump_semantic_version(
    version: str | SemanticVersion,
    impact: SemVerImpact,
) -> SemanticVersion:
    """Return the next normal version for a SemVer impact."""

    current = _coerce_version(version)
    if impact == "major":
        return SemanticVersion(current.major + 1, 0, 0)
    if impact == "minor":
        return SemanticVersion(current.major, current.minor + 1, 0)
    if impact == "patch":
        return SemanticVersion(current.major, current.minor, current.patch + 1)
    if impact == "none":
        return current
    raise SemanticVersionError(f"Unbekannter SemVer-Impact: {impact}")


def format_semantic_version_summary(version: str | SemanticVersion) -> str:
    """Format a concise human-readable SemVer summary."""

    parsed = _coerce_version(version)
    prerelease = ".".join(parsed.prerelease) if parsed.prerelease else "nein"
    build = ".".join(parsed.build) if parsed.build else "nein"
    initial = "ja" if parsed.is_initial_development else "nein"
    return (
        "SemVer: ja "
        f"version={parsed} major={parsed.major} minor={parsed.minor} patch={parsed.patch} "
        f"prerelease={prerelease} build={build} initial-development={initial}"
    )


def _coerce_version(version: str | SemanticVersion) -> SemanticVersion:
    if isinstance(version, SemanticVersion):
        return version
    return parse_semantic_version(version)


def _compare_prerelease(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    if not left and not right:
        return 0
    if not left:
        return 1
    if not right:
        return -1
    for left_part, right_part in zip(left, right, strict=False):
        comparison = _compare_prerelease_identifier(left_part, right_part)
        if comparison:
            return comparison
    if len(left) < len(right):
        return -1
    if len(left) > len(right):
        return 1
    return 0


def _compare_prerelease_identifier(left: str, right: str) -> int:
    left_numeric = left.isdecimal()
    right_numeric = right.isdecimal()
    if left_numeric and right_numeric:
        left_number = int(left)
        right_number = int(right)
        if left_number < right_number:
            return -1
        if left_number > right_number:
            return 1
        return 0
    if left_numeric:
        return -1
    if right_numeric:
        return 1
    if left < right:
        return -1
    if left > right:
        return 1
    return 0
