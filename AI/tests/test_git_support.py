from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from aion.git_support import (
    GitBranchPointer,
    GitRepositoryInfo,
    format_git_repository_summary,
    git_repository_info,
    parse_git_branch_pointers,
    parse_git_status_porcelain,
)


def test_parse_git_status_porcelain_counts_working_tree_state() -> None:
    status = "\n".join(
        [
            "## main...origin/main [ahead 1]",
            " M AI/src/aion/gui.py",
            "A  AI/tests/test_git_support.py",
            "?? scratch.txt",
        ]
    )

    staged, unstaged, untracked, upstream = parse_git_status_porcelain(status)

    assert staged == 1
    assert unstaged == 1
    assert untracked == 1
    assert upstream == "origin/main"


def test_parse_git_branch_pointers_marks_head_branch() -> None:
    branches = "\n".join(["*|main|abc1234", " |experiment|def5678"])

    pointers = parse_git_branch_pointers(branches)

    assert pointers == (
        GitBranchPointer(name="main", commit="abc1234", is_head=True),
        GitBranchPointer(name="experiment", commit="def5678", is_head=False),
    )


def test_git_repository_info_uses_read_only_git_commands(tmp_path: Path) -> None:
    commands: list[tuple[str, ...]] = []

    def fake_runner(args: Sequence[str], cwd: Path) -> str:
        commands.append(tuple(args))
        if args == ["rev-parse", "--show-toplevel"]:
            return str(tmp_path)
        if args == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return "main"
        if args == ["rev-parse", "--short", "HEAD"]:
            return "abc1234"
        if args == ["branch", "--format=%(HEAD)|%(refname:short)|%(objectname:short)"]:
            return "*|main|abc1234\n |experiment|def5678"
        if args == ["status", "--porcelain=v1", "--branch"]:
            return "## main...origin/main\n M AI/src/aion/gui.py\n?? notes.txt"
        raise AssertionError(f"unexpected git command: {args}")

    info = git_repository_info(tmp_path / "AI", runner=fake_runner)

    assert info.available is True
    assert info.repository_root == tmp_path.resolve()
    assert info.branch == "main"
    assert info.commit == "abc1234"
    assert info.upstream == "origin/main"
    assert info.detached_head is False
    assert info.head_branch == GitBranchPointer(name="main", commit="abc1234", is_head=True)
    assert info.local_branches == (
        GitBranchPointer(name="main", commit="abc1234", is_head=True),
        GitBranchPointer(name="experiment", commit="def5678", is_head=False),
    )
    assert info.staged_changes == 0
    assert info.unstaged_changes == 1
    assert info.untracked_files == 1
    assert info.is_dirty is True
    assert commands == [
        ("rev-parse", "--show-toplevel"),
        ("rev-parse", "--abbrev-ref", "HEAD"),
        ("rev-parse", "--short", "HEAD"),
        ("branch", "--format=%(HEAD)|%(refname:short)|%(objectname:short)"),
        ("status", "--porcelain=v1", "--branch"),
    ]


def test_git_repository_info_reports_unavailable_git(tmp_path: Path) -> None:
    def failing_runner(args: Sequence[str], cwd: Path) -> str:
        raise RuntimeError("not a git repository")

    info = git_repository_info(tmp_path, runner=failing_runner)

    assert info.available is False
    assert info.error == "not a git repository"


def test_format_git_repository_summary_reports_clean_checkout(tmp_path: Path) -> None:
    info = GitRepositoryInfo(
        available=True,
        repository_root=tmp_path,
        branch="main",
        commit="abc1234",
        upstream="origin/main",
        local_branches=(
            GitBranchPointer(name="main", commit="abc1234", is_head=True),
            GitBranchPointer(name="experiment", commit="def5678"),
        ),
    )

    summary = format_git_repository_summary(info)

    assert "Git Repository:" in summary
    assert "Verfuegbar: ja" in summary
    assert f"Repository: {tmp_path}" in summary
    assert "Branch: main" in summary
    assert "Commit: abc1234" in summary
    assert "HEAD: main -> abc1234" in summary
    assert "Detached HEAD: nein" in summary
    assert "Lokale Branches: 2" in summary
    assert "Branch-Zeiger: *main@abc1234, experiment@def5678" in summary
    assert "Upstream: origin/main" in summary
    assert "Arbeitsbaum sauber: ja" in summary


def test_format_git_repository_summary_reports_detached_head(tmp_path: Path) -> None:
    summary = format_git_repository_summary(
        GitRepositoryInfo(
            available=True,
            repository_root=tmp_path,
            branch="HEAD",
            commit="abc1234",
            detached_head=True,
        )
    )

    assert "HEAD: detached -> abc1234" in summary
    assert "Detached HEAD: ja" in summary


def test_format_git_repository_summary_reports_error() -> None:
    summary = format_git_repository_summary(
        GitRepositoryInfo(available=False, error="git executable missing")
    )

    assert "Git Repository:" in summary
    assert "Verfuegbar: nein" in summary
    assert "git executable missing" in summary
