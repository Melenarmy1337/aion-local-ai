from __future__ import annotations

import pytest

from aion.conventional_commits import (
    ConventionalCommitError,
    Footer,
    format_conventional_commit_summary,
    parse_conventional_commit,
)


def test_parse_conventional_commit_feature_with_scope() -> None:
    commit = parse_conventional_commit("feat(gui): add live metrics chart")

    assert commit.type == "feat"
    assert commit.scope == "gui"
    assert commit.description == "add live metrics chart"
    assert commit.breaking is False
    assert commit.semver_impact == "minor"
    assert commit.footers == ()


def test_parse_conventional_commit_fix_maps_to_patch() -> None:
    commit = parse_conventional_commit("fix: handle missing tokenizer sidecar")

    assert commit.type == "fix"
    assert commit.scope is None
    assert commit.semver_impact == "patch"


def test_parse_conventional_commit_breaking_marker_maps_to_major() -> None:
    commit = parse_conventional_commit("feat(tokenizer)!: require trained BPE tokenizer")

    assert commit.breaking is True
    assert commit.semver_impact == "major"


def test_parse_conventional_commit_breaking_footer_maps_to_major() -> None:
    commit = parse_conventional_commit(
        "\n".join(
            [
                "refactor: replace legacy model config",
                "",
                "The checkpoint metadata is normalized before loading.",
                "",
                "BREAKING CHANGE: old checkpoint sidecars must be migrated",
                "Refs: #123",
            ]
        )
    )

    assert commit.breaking is True
    assert commit.semver_impact == "major"
    assert (
        Footer(
            token="BREAKING CHANGE",
            value="old checkpoint sidecars must be migrated",
        )
        in commit.footers
    )
    assert Footer(token="Refs", value="#123") in commit.footers


def test_parse_conventional_commit_accepts_case_insensitive_units() -> None:
    commit = parse_conventional_commit("Feat(Core): add source driven queue")

    assert commit.type == "feat"
    assert commit.scope == "Core"
    assert commit.semver_impact == "minor"


def test_parse_conventional_commit_tolerates_utf8_bom() -> None:
    commit = parse_conventional_commit("\ufeffchore: validate hook message files")

    assert commit.type == "chore"
    assert commit.semver_impact == "none"


@pytest.mark.parametrize(
    "message",
    [
        "",
        "update stuff",
        "feat add missing colon",
        "feat:",
        "feat: ",
        "fix: update\nBody starts too early",
    ],
)
def test_parse_conventional_commit_rejects_invalid_messages(message: str) -> None:
    with pytest.raises(ConventionalCommitError):
        parse_conventional_commit(message)


def test_format_conventional_commit_summary_reports_semver_intent() -> None:
    commit = parse_conventional_commit("fix(parser): handle nested footer tokens")

    summary = format_conventional_commit_summary(commit)

    assert summary == "Conventional Commit: ok type=fix scope=parser semver=patch breaking=nein"
