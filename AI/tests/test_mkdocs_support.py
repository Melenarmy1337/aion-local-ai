from __future__ import annotations

from pathlib import Path

import aion.mkdocs_support as mkdocs_support


def test_mkdocs_site_info_reports_declared_and_installed(
    monkeypatch,
    tmp_path: Path,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project.optional-dependencies]
docs = ["mkdocs>=1.5.3", "mkdocs-material>=9.6"]

[dependency-groups]
docs = ["MkDocs>=1.5.3", "mkdocs-material>=9.6"]
""".strip(),
        encoding="utf-8",
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (tmp_path / "mkdocs.yml").write_text(
        """
site_name: Aion
theme:
  name: material
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.indexes
    - navigation.top
    - navigation.footer
    - toc.follow
    - search.highlight
    - search.suggest
    - content.code.copy
    - content.code.select
  palette:
    - scheme: default
""".strip(),
        encoding="utf-8",
    )
    (docs_dir / "index.md").write_text("# Aion\n", encoding="utf-8")

    def installed_version(distribution_name: str) -> str:
        versions = {"mkdocs": "1.5.3", "mkdocs-material": "9.6.0"}
        return versions[distribution_name]

    monkeypatch.setattr(mkdocs_support.metadata, "version", installed_version)

    info = mkdocs_support.mkdocs_site_info(
        python_executable=r"C:\Python\python.exe",
        root=tmp_path,
    )

    assert info.is_installed is True
    assert info.installed_version == "1.5.3"
    assert info.material_is_installed is True
    assert info.material_installed_version == "9.6.0"
    assert info.declared_in_optional_docs is True
    assert info.declared_in_dependency_group_docs is True
    assert info.material_declared_in_optional_docs is True
    assert info.material_declared_in_dependency_group_docs is True
    assert info.material_theme_configured is True
    assert info.material_palette_configured is True
    assert set(info.configured_material_features) == set(mkdocs_support.MATERIAL_FEATURES)
    assert info.config_exists is True
    assert info.docs_dir_exists is True
    assert info.index_exists is True
    assert info.build_command == (
        r"C:\Python\python.exe",
        "-m",
        "mkdocs",
        "build",
        "--strict",
        "--config-file",
        str(tmp_path / "mkdocs.yml"),
    )
    assert info.serve_command[-2:] == ("--dev-addr", "127.0.0.1:8001")


def test_mkdocs_site_info_reports_missing_runtime(
    monkeypatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text("[dependency-groups]\ndocs = []", encoding="utf-8")

    def missing_distribution(distribution_name: str) -> str:
        raise mkdocs_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(mkdocs_support.metadata, "version", missing_distribution)

    info = mkdocs_support.mkdocs_site_info(python_executable="python", root=tmp_path)

    assert info.is_installed is False
    assert info.installed_version is None
    assert info.material_is_installed is False
    assert info.material_installed_version is None
    assert info.declared_in_optional_docs is False
    assert info.declared_in_dependency_group_docs is False
    assert info.material_declared_in_optional_docs is False
    assert info.material_declared_in_dependency_group_docs is False
    assert info.material_theme_configured is False
    assert info.material_palette_configured is False
    assert info.configured_material_features == ()
    assert info.config_exists is False


def test_format_mkdocs_site_summary_includes_build_contract(tmp_path: Path) -> None:
    info = mkdocs_support.MkDocsSiteInfo(
        distribution_name="mkdocs",
        installed_version=None,
        is_installed=False,
        material_distribution_name="mkdocs-material",
        material_installed_version=None,
        material_is_installed=False,
        project_root=tmp_path,
        pyproject_path=tmp_path / "pyproject.toml",
        config_path=tmp_path / "mkdocs.yml",
        docs_dir=tmp_path / "docs",
        site_dir=tmp_path / "docs" / "_build" / "mkdocs-site",
        index_path=tmp_path / "docs" / "index.md",
        config_exists=True,
        docs_dir_exists=True,
        index_exists=True,
        declared_in_optional_docs=True,
        declared_in_dependency_group_docs=True,
        material_declared_in_optional_docs=True,
        material_declared_in_dependency_group_docs=True,
        material_theme_configured=True,
        material_palette_configured=True,
        configured_material_features=mkdocs_support.MATERIAL_FEATURES,
        build_command=(
            "python",
            "-m",
            "mkdocs",
            "build",
            "--strict",
            "--config-file",
            "mkdocs.yml",
        ),
        serve_command=(
            "python",
            "-m",
            "mkdocs",
            "serve",
            "--config-file",
            "mkdocs.yml",
            "--dev-addr",
            "127.0.0.1:8001",
        ),
    )

    summary = mkdocs_support.format_mkdocs_site_summary(info)

    assert "MkDocs Site:" in summary
    assert "Installiert: nein" in summary
    assert "optional-dependencies.docs=ja" in summary
    assert "Material-Distribution: mkdocs-material" in summary
    assert "Material-Theme aktiv: ja" in summary
    assert "Material-Features: 10/10" in summary
    assert "Material-Palette: ja" in summary
    assert "Build: python -m mkdocs build --strict --config-file mkdocs.yml" in summary
    assert "Preview: python -m mkdocs serve --config-file mkdocs.yml" in summary
    assert "statische Markdown-Site" in summary
    assert "Code-Actions" in summary


def test_mkdocs_config_collects_markdown_docs(project_root_path: Path) -> None:
    config = (project_root_path / "mkdocs.yml").read_text(encoding="utf-8")
    index = (project_root_path / "docs" / "index.md").read_text(encoding="utf-8")

    assert "site_name: Aion Local AI" in config
    assert "docs_dir: docs" in config
    assert "site_dir: docs/_build/mkdocs-site" in config
    assert "strict: true" in config
    assert "theme:\n  name: material" in config
    assert "font: false" in config
    assert "navigation.tabs" in config
    assert "navigation.sections" in config
    assert "navigation.indexes" in config
    assert "navigation.top" in config
    assert "navigation.footer" in config
    assert "toc.follow" in config
    assert "search.highlight" in config
    assert "search.suggest" in config
    assert "content.code.copy" in config
    assert "content.code.select" in config
    assert "palette:" in config
    assert "plugins:\n  - search" in config
    assert "markdown_extensions:" in config
    assert "pymdownx.details" in config
    assert "pymdownx.highlight" in config
    assert "pymdownx.superfences" in config
    assert "pymdownx.tabbed" in config
    assert "nav:" in config
    assert "QUELLEN_ERKENNTNISSE.md" in config
    assert "docs/sphinx" in index
    assert "Material for MkDocs" in index
    assert ".\\python.bat -m mkdocs build --strict --config-file mkdocs.yml" in index


def test_mkdocs_nav_covers_all_markdown_docs(project_root_path: Path) -> None:
    config = (project_root_path / "mkdocs.yml").read_text(encoding="utf-8")
    docs_root = project_root_path / "docs"

    for path in docs_root.glob("*.md"):
        assert path.name in config
