"""Normalize and compare filesystem paths for Aion.

The module exports helpers for user-supplied paths, safe resolution, and
subpath checks that need the same semantics across CLI, GUI, and tests.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path

__all__ = [
    "PathInput",
    "is_relative_to_path",
    "relative_to_or_self",
    "resolve_path",
    "safe_resolve_path",
    "to_path",
]

PathInput = str | PathLike[str]


def to_path(value: PathInput, *, base: PathInput | None = None) -> Path:
    """Convert a user supplied path into a Path, expanding "~" consistently."""

    raw_value: str | PathLike[str] = value.strip() if isinstance(value, str) else value
    path = Path(raw_value).expanduser()
    if base is not None and not path.is_absolute():
        path = Path(base).expanduser() / path
    return path


def resolve_path(value: PathInput, *, base: PathInput | None = None) -> Path:
    """Return an expanded, resolved path for comparisons and de-duplication."""

    return to_path(value, base=base).resolve()


def safe_resolve_path(value: PathInput, *, base: PathInput | None = None) -> Path:
    """Resolve a path when possible, but keep the expanded path on OS errors."""

    path = to_path(value, base=base)
    try:
        return path.resolve()
    except OSError, RuntimeError:
        return path


def is_relative_to_path(value: PathInput, parent: PathInput) -> bool:
    """Return whether value is located below parent after filesystem resolution."""

    try:
        resolve_path(value).relative_to(resolve_path(parent))
    except OSError, RuntimeError, ValueError:
        return False
    return True


def relative_to_or_self(value: PathInput, parent: PathInput) -> Path:
    """Return value relative to parent when possible, otherwise the resolved value."""

    resolved = safe_resolve_path(value)
    try:
        return resolved.relative_to(resolve_path(parent))
    except OSError, RuntimeError, ValueError:
        return resolved
