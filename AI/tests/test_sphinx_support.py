from __future__ import annotations

from pathlib import Path

import aion.sphinx_support as sphinx_support


def test_sphinx_docs_info_reports_declared_and_installed(
    monkeypatch,
    tmp_path: Path,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project.optional-dependencies]
docs = ["Sphinx>=9.1"]

[dependency-groups]
docs = ["sphinx>=9.1"]
""".strip(),
        encoding="utf-8",
    )
    source_dir = tmp_path / "docs" / "sphinx"
    source_dir.mkdir(parents=True)
    for name in ("conf.py", "index.rst", "api.rst"):
        (source_dir / name).write_text("Aion\n=====\n", encoding="utf-8")

    monkeypatch.setattr(
        sphinx_support.metadata,
        "version",
        lambda distribution_name: "9.1.0",
    )

    info = sphinx_support.sphinx_docs_info(
        python_executable=r"C:\Python\python.exe",
        root=tmp_path,
    )

    assert info.is_installed is True
    assert info.installed_version == "9.1.0"
    assert info.declared_in_optional_docs is True
    assert info.declared_in_dependency_group_docs is True
    assert info.source_exists is True
    assert info.config_exists is True
    assert info.index_exists is True
    assert info.api_exists is True
    assert info.html_build_command == (
        r"C:\Python\python.exe",
        "-m",
        "sphinx",
        "-b",
        "html",
        "-W",
        "--keep-going",
        str(source_dir),
        str(tmp_path / "docs" / "_build" / "html"),
    )
    assert info.linkcheck_command[-2:] == (
        str(source_dir),
        str(tmp_path / "docs" / "_build" / "linkcheck"),
    )


def test_sphinx_docs_info_reports_missing_runtime(
    monkeypatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text("[dependency-groups]\ndocs = []", encoding="utf-8")

    def missing_distribution(distribution_name: str) -> str:
        raise sphinx_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(sphinx_support.metadata, "version", missing_distribution)

    info = sphinx_support.sphinx_docs_info(python_executable="python", root=tmp_path)

    assert info.is_installed is False
    assert info.installed_version is None
    assert info.declared_in_optional_docs is False
    assert info.declared_in_dependency_group_docs is False
    assert info.source_exists is False


def test_format_sphinx_docs_summary_includes_build_contract(tmp_path: Path) -> None:
    info = sphinx_support.SphinxDocsInfo(
        distribution_name="Sphinx",
        installed_version=None,
        is_installed=False,
        project_root=tmp_path,
        pyproject_path=tmp_path / "pyproject.toml",
        source_dir=tmp_path / "docs" / "sphinx",
        build_dir=tmp_path / "docs" / "_build",
        html_build_dir=tmp_path / "docs" / "_build" / "html",
        linkcheck_build_dir=tmp_path / "docs" / "_build" / "linkcheck",
        conf_path=tmp_path / "docs" / "sphinx" / "conf.py",
        index_path=tmp_path / "docs" / "sphinx" / "index.rst",
        api_path=tmp_path / "docs" / "sphinx" / "api.rst",
        source_exists=True,
        config_exists=True,
        index_exists=True,
        api_exists=True,
        declared_in_optional_docs=True,
        declared_in_dependency_group_docs=True,
        html_build_command=(
            "python",
            "-m",
            "sphinx",
            "-b",
            "html",
            "-W",
            "--keep-going",
            str(tmp_path / "docs" / "sphinx"),
            str(tmp_path / "docs" / "_build" / "html"),
        ),
        linkcheck_command=(
            "python",
            "-m",
            "sphinx",
            "-b",
            "linkcheck",
            str(tmp_path / "docs" / "sphinx"),
            str(tmp_path / "docs" / "_build" / "linkcheck"),
        ),
    )

    summary = sphinx_support.format_sphinx_docs_summary(info)

    assert "Sphinx Docs:" in summary
    assert "Installiert: nein" in summary
    assert "optional-dependencies.docs=ja" in summary
    assert "dependency-groups.docs=ja" in summary
    assert "HTML-Build: python -m sphinx -b html -W --keep-going" in summary
    assert "Linkcheck: python -m sphinx -b linkcheck" in summary
    assert "toctree" in summary
    assert "autodoc-Docstrings" in summary


def test_sphinx_source_tree_has_toctree_and_autodoc(project_root_path: Path) -> None:
    docs_root = project_root_path / "docs" / "sphinx"
    conf = (docs_root / "conf.py").read_text(encoding="utf-8")
    index = (docs_root / "index.rst").read_text(encoding="utf-8")
    api = (docs_root / "api.rst").read_text(encoding="utf-8")

    assert "sphinx.ext.autodoc" in conf
    assert "sphinx.ext.intersphinx" in conf
    assert "autosectionlabel_prefix_document = True" in conf
    assert ".. toctree::" in index
    assert "operations" in index
    assert "api" in index
    assert ".. automodule:: aion.sphinx_support" in api
    assert ".. automodule:: aion.dvc_support" in api
    assert ".. automodule:: aion.docker_support" in api
    assert ".. automodule:: aion.python_devguide_support" in api
    assert ".. automodule:: aion.ai_principles_support" in api
    assert ".. automodule:: aion.microsoft_responsible_ai_support" in api
    assert ".. automodule:: aion.meta_llama_support" in api
    assert ".. automodule:: aion.deepspeed_support" in api
    assert ".. automodule:: aion.onnxruntime_support" in api
    assert ".. automodule:: aion.semantic_kernel_support" in api
    assert ".. automodule:: aion.jax_support" in api
    assert ".. automodule:: aion.flax_support" in api
    assert ".. automodule:: aion.maxtext_support" in api
    assert ".. automodule:: aion.t5x_support" in api
    assert ".. automodule:: aion.secrets_support" in api
