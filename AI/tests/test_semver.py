from __future__ import annotations

import pytest

from aion.conventional_commits import parse_conventional_commit
from aion.semver import (
    SemanticVersion,
    SemanticVersionError,
    bump_semantic_version,
    compare_semantic_versions,
    format_semantic_version_summary,
    parse_semantic_version,
)


def test_parse_semantic_version_core_and_initial_development() -> None:
    version = parse_semantic_version("0.1.0")

    assert version == SemanticVersion(major=0, minor=1, patch=0)
    assert version.is_initial_development is True
    assert str(version) == "0.1.0"


def test_parse_semantic_version_with_prerelease_and_build() -> None:
    version = parse_semantic_version("1.2.3-alpha.1+exp.sha-5114f85")

    assert version.major == 1
    assert version.minor == 2
    assert version.patch == 3
    assert version.prerelease == ("alpha", "1")
    assert version.build == ("exp", "sha-5114f85")
    assert str(version) == "1.2.3-alpha.1+exp.sha-5114f85"


@pytest.mark.parametrize(
    "version",
    [
        "",
        "1",
        "1.2",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3-alpha..1",
        "1.2.3-01",
        "1.2.3+",
        "1.2.3+build..1",
    ],
)
def test_parse_semantic_version_rejects_invalid_versions(version: str) -> None:
    with pytest.raises(SemanticVersionError):
        parse_semantic_version(version)


def test_compare_semantic_versions_orders_core_versions_numerically() -> None:
    assert compare_semantic_versions("1.9.0", "1.10.0") == -1
    assert compare_semantic_versions("2.1.1", "2.1.0") == 1
    assert compare_semantic_versions("2.1.0", "2.1.0") == 0


def test_compare_semantic_versions_uses_prerelease_precedence() -> None:
    ordered = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    ]

    for lower, higher in zip(ordered[:-1], ordered[1:], strict=True):
        assert compare_semantic_versions(lower, higher) == -1
        assert compare_semantic_versions(higher, lower) == 1


def test_compare_semantic_versions_ignores_build_metadata() -> None:
    assert compare_semantic_versions("1.0.0+build.1", "1.0.0+build.2") == 0
    assert compare_semantic_versions("1.0.0-alpha+one", "1.0.0-alpha+two") == 0


@pytest.mark.parametrize(
    ("impact", "expected"),
    [
        ("none", "0.1.0"),
        ("patch", "0.1.1"),
        ("minor", "0.2.0"),
        ("major", "1.0.0"),
    ],
)
def test_bump_semantic_version_applies_version_resets(impact: str, expected: str) -> None:
    assert str(bump_semantic_version("0.1.0", impact)) == expected


def test_bump_semantic_version_drops_prerelease_and_build_metadata() -> None:
    assert str(bump_semantic_version("1.2.3-alpha.1+build.9", "minor")) == "1.3.0"


def test_bump_semantic_version_accepts_conventional_commit_impact() -> None:
    commit = parse_conventional_commit("feat(api)!: remove legacy endpoint")

    assert str(bump_semantic_version("1.2.3", commit.semver_impact)) == "2.0.0"


def test_format_semantic_version_summary_reports_parts() -> None:
    summary = format_semantic_version_summary("1.2.3-beta+build.5")

    assert summary == (
        "SemVer: ja version=1.2.3-beta+build.5 major=1 minor=2 patch=3 "
        "prerelease=beta build=build.5 initial-development=nein"
    )
