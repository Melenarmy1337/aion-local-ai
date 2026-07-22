from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="session")
def project_root_path() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def pyproject_data(project_root_path: Path) -> dict[str, Any]:
    return tomllib.loads((project_root_path / "pyproject.toml").read_text(encoding="utf-8"))
