"""Inspect the Git checkout that contains the Aion project."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from aion.runtime import project_root

__all__ = [
    "GitBranchPointer",
    "GitRepositoryInfo",
    "format_git_repository_summary",
    "git_repository_info",
    "parse_git_branch_pointers",
    "parse_git_status_porcelain",
]

GitRunner = Callable[[Sequence[str], Path], str]


@dataclass(frozen=True, slots=True)
class GitBranchPointer:
    """Describe one local Git branch as a movable pointer to a commit."""

    name: str
    commit: str
    is_head: bool = False


@dataclass(frozen=True, slots=True)
class GitRepositoryInfo:
    """Describe the current Git repository and working tree state."""

    available: bool
    repository_root: Path | None = None
    branch: str | None = None
    commit: str | None = None
    upstream: str | None = None
    detached_head: bool = False
    local_branches: tuple[GitBranchPointer, ...] = ()
    staged_changes: int = 0
    unstaged_changes: int = 0
    untracked_files: int = 0
    error: str | None = None

    @property
    def is_dirty(self) -> bool:
        """Return whether the working tree has staged, unstaged or untracked files."""

        return self.staged_changes > 0 or self.unstaged_changes > 0 or self.untracked_files > 0

    @property
    def head_branch(self) -> GitBranchPointer | None:
        """Return the local branch pointer selected by HEAD, if one exists."""

        for branch in self.local_branches:
            if branch.is_head:
                return branch
        return None


def _run_git_command(args: Sequence[str], cwd: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        check=False,
        encoding="utf-8",
        errors="replace",
        text=True,
        timeout=5,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        raise RuntimeError(message or f"git {' '.join(args)} failed with {result.returncode}")
    return result.stdout.strip()


def parse_git_branch_pointers(branches: str) -> tuple[GitBranchPointer, ...]:
    """Parse `git branch --format` output into local branch pointers."""

    parsed: list[GitBranchPointer] = []
    for raw_line in branches.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        parts = line.split("|", 2)
        if len(parts) != 3:
            continue
        head_marker, name, commit = (part.strip() for part in parts)
        if not name or not commit:
            continue
        parsed.append(
            GitBranchPointer(
                name=name,
                commit=commit,
                is_head=head_marker == "*",
            )
        )
    return tuple(parsed)


def parse_git_status_porcelain(status: str) -> tuple[int, int, int, str | None]:
    """Parse `git status --porcelain=v1 --branch` into change counts and upstream."""

    staged = 0
    unstaged = 0
    untracked = 0
    upstream: str | None = None
    for raw_line in status.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith("## "):
            branch_details = line[3:].strip()
            if "..." in branch_details:
                _branch, upstream_details = branch_details.split("...", 1)
                upstream = upstream_details.split(" ", 1)[0].strip() or None
            continue
        code = line[:2]
        if code == "??":
            untracked += 1
            continue
        if code[:1] != " ":
            staged += 1
        if code[1:2] != " ":
            unstaged += 1
    return staged, unstaged, untracked, upstream


def git_repository_info(
    cwd: Path | None = None,
    *,
    runner: GitRunner | None = None,
) -> GitRepositoryInfo:
    """Return Git repository diagnostics for the given path."""

    start = cwd or project_root()
    run = runner or _run_git_command
    try:
        repository_root = Path(run(["rev-parse", "--show-toplevel"], start)).resolve()
        branch = run(["rev-parse", "--abbrev-ref", "HEAD"], repository_root) or None
        commit = run(["rev-parse", "--short", "HEAD"], repository_root) or None
        branches = run(
            ["branch", "--format=%(HEAD)|%(refname:short)|%(objectname:short)"],
            repository_root,
        )
        status = run(["status", "--porcelain=v1", "--branch"], repository_root)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return GitRepositoryInfo(available=False, error=str(exc) or "Git-Status nicht verfuegbar")

    staged, unstaged, untracked, upstream = parse_git_status_porcelain(status)
    local_branches = parse_git_branch_pointers(branches)
    return GitRepositoryInfo(
        available=True,
        repository_root=repository_root,
        branch=branch,
        commit=commit,
        upstream=upstream,
        detached_head=(branch == "HEAD"),
        local_branches=local_branches,
        staged_changes=staged,
        unstaged_changes=unstaged,
        untracked_files=untracked,
    )


def format_git_repository_summary(info: GitRepositoryInfo | None = None) -> str:
    """Format Git repository diagnostics for doctor output and GUI status."""

    current = info or git_repository_info()
    lines = ["Git Repository:"]
    if not current.available:
        lines.append("Verfuegbar: nein")
        lines.append(f"Hinweis: {current.error or 'kein Git-Repository erkannt'}")
        return "\n".join(lines)

    head = current.head_branch
    if current.detached_head:
        head_line = f"HEAD: detached -> {current.commit or 'unbekannt'}"
    elif head is not None:
        head_line = f"HEAD: {head.name} -> {head.commit}"
    else:
        head_line = f"HEAD: {current.branch or 'unbekannt'}"
    branch_pointers = ", ".join(
        f"{'*' if branch.is_head else ''}{branch.name}@{branch.commit}"
        for branch in current.local_branches[:8]
    )
    if len(current.local_branches) > 8:
        branch_pointers = f"{branch_pointers}, ..."

    lines.extend(
        [
            "Verfuegbar: ja",
            f"Repository: {current.repository_root}",
            f"Branch: {current.branch or 'unbekannt'}",
            f"Commit: {current.commit or 'unbekannt'}",
            head_line,
            f"Detached HEAD: {'ja' if current.detached_head else 'nein'}",
            f"Lokale Branches: {len(current.local_branches)}",
            f"Branch-Zeiger: {branch_pointers or 'keine lokalen Branches erkannt'}",
            f"Upstream: {current.upstream or 'nicht gesetzt'}",
            f"Arbeitsbaum sauber: {'nein' if current.is_dirty else 'ja'}",
            (
                "Aenderungen: "
                f"staged={current.staged_changes} "
                f"unstaged={current.unstaged_changes} "
                f"untracked={current.untracked_files}"
            ),
        ]
    )
    return "\n".join(lines)
