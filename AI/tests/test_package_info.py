from __future__ import annotations

from pathlib import Path
from typing import Any

import aion
import aion.package_info as package_info
from aion.semver import format_semantic_version_summary


def test_pyproject_metadata_matches_import_package(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]
    assert project["name"] == package_info.DISTRIBUTION_NAME
    assert project["version"] == aion.__version__
    assert format_semantic_version_summary(project["version"]).startswith(
        "SemVer: ja version=0.1.0"
    )
    assert project["readme"] == "README.md"
    assert project["requires-python"] == ">=3.14"
    assert project["keywords"] == ["local-ai", "llm", "moe", "pytorch", "openvino"]
    assert "import-names" not in project
    assert project["scripts"]["aion"] == "aion.cli:main"
    assert project["scripts"]["aion-typer"] == "aion.typer_cli:main"
    assert project["gui-scripts"]["aion-gui"] == "aion.gui:run_gui"
    assert pyproject_data["dependency-groups"]["dev"] == project["optional-dependencies"]["dev"]
    assert pyproject_data["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert pyproject_data["build-system"]["build-backend"] == "setuptools.build_meta"


def test_pytest_configuration_matches_standard_discovery(
    pyproject_data: dict[str, Any],
) -> None:
    pytest_options = pyproject_data["tool"]["pytest"]["ini_options"]

    assert pytest_options["testpaths"] == ["tests"]
    assert pytest_options["pythonpath"] == ["src"]
    assert pytest_options["python_files"] == ["test_*.py", "*_test.py"]
    assert pytest_options["python_classes"] == ["Test*"]
    assert pytest_options["python_functions"] == ["test_*"]


def test_coverage_configuration_measures_aion_with_branches(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]
    coverage_run = pyproject_data["tool"]["coverage"]["run"]
    coverage_report = pyproject_data["tool"]["coverage"]["report"]

    assert "coverage[toml]>=7.14" in project["optional-dependencies"]["dev"]
    assert "coverage[toml]>=7.14" in pyproject_data["dependency-groups"]["dev"]
    assert coverage_run["branch"] is True
    assert coverage_run["source"] == ["aion"]
    assert coverage_report["show_missing"] is True
    assert coverage_report["skip_covered"] is True


def test_ruff_configuration_covers_lint_and_black_compatible_format(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]
    ruff_options = pyproject_data["tool"]["ruff"]
    lint_options = ruff_options["lint"]
    isort_options = lint_options["isort"]
    format_options = ruff_options["format"]

    assert "ruff>=0.15" in project["optional-dependencies"]["dev"]
    assert "ruff>=0.15" in pyproject_data["dependency-groups"]["dev"]
    assert ruff_options["line-length"] == 100
    assert ruff_options["target-version"] == "py314"
    assert lint_options["select"] == ["E", "F", "I", "UP", "B", "SIM"]
    assert isort_options["known-first-party"] == ["aion"]
    assert format_options["quote-style"] == "double"
    assert format_options["indent-style"] == "space"
    assert format_options["line-ending"] == "auto"


def test_black_configuration_is_project_formatter(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]
    black_options = pyproject_data["tool"]["black"]

    assert "black>=26.3.1" in project["optional-dependencies"]["dev"]
    assert "black>=26.3.1" in pyproject_data["dependency-groups"]["dev"]
    assert black_options["line-length"] == 100
    assert black_options["target-version"] == ["py314"]
    assert "\\.runtime" in black_options["extend-exclude"]
    assert "\\.tmp" in black_options["extend-exclude"]
    assert "models" in black_options["extend-exclude"]


def test_mypy_configuration_checks_aion_sources_consistently(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]
    mypy_options = pyproject_data["tool"]["mypy"]

    assert "mypy>=2.1" in project["optional-dependencies"]["dev"]
    assert "mypy>=2.1" in pyproject_data["dependency-groups"]["dev"]
    assert mypy_options["python_version"] == "3.14"
    assert mypy_options["files"] == ["src/aion"]
    assert mypy_options["warn_unused_configs"] is True
    assert mypy_options["ignore_missing_imports"] is True
    assert mypy_options["warn_return_any"] is True
    assert mypy_options["warn_redundant_casts"] is True
    assert mypy_options["warn_unused_ignores"] is True


def test_pre_commit_configuration_matches_quality_contract(
    project_root_path: Path,
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]
    repo_root = project_root_path.parent
    config_path = repo_root / ".pre-commit-config.yaml"
    config = config_path.read_text(encoding="utf-8")

    assert "pre-commit>=4.6" in project["optional-dependencies"]["dev"]
    assert "pre-commit>=4.6" in pyproject_data["dependency-groups"]["dev"]
    assert config_path.exists()
    assert not (project_root_path / ".pre-commit-config.yaml").exists()
    assert 'minimum_pre_commit_version: "4.6.0"' in config
    assert "repo: local" in config
    assert "id: aion-black-format" in config
    assert "cmd /c AI\\\\python.bat -m black --config AI\\\\pyproject.toml --check AI" in config
    assert "id: aion-ruff-check" in config
    assert "cmd /c AI\\\\python.bat -m ruff check AI" in config
    assert "id: aion-ruff-format" not in config
    assert "id: aion-mypy" in config
    assert (
        "cmd /c AI\\\\python.bat -m mypy --config-file AI\\\\pyproject.toml AI\\\\src\\\\aion"
    ) in config
    assert "id: aion-conventional-commit" in config
    assert "cmd /c AI\\\\python.bat -m aion.cli check-commit-message" in config
    assert "stages: [commit-msg]" in config
    assert "pass_filenames: false" in config


def test_pip_audit_is_declared_for_explicit_security_audits(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]

    assert "pip-audit>=2.10" in project["optional-dependencies"]["dev"]
    assert "pip-audit>=2.10" in pyproject_data["dependency-groups"]["dev"]


def test_pydantic_is_declared_for_runtime_config_validation(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]

    assert "pydantic>=2.12" in project["dependencies"]
    assert "omegaconf>=2.3" in project["dependencies"]


def test_sphinx_is_declared_for_documentation_builds(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]

    docs_dependencies = ["sphinx>=9.1", "mkdocs>=1.5.3", "mkdocs-material>=9.6"]
    assert project["optional-dependencies"]["docs"] == docs_dependencies
    assert pyproject_data["dependency-groups"]["docs"] == docs_dependencies


def test_mlflow_is_declared_for_experiment_tracking(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]

    assert project["optional-dependencies"]["tracking"] == ["mlflow>=3.0"]


def test_dvc_is_declared_for_data_versioning(
    pyproject_data: dict[str, Any],
) -> None:
    project = pyproject_data["project"]

    assert project["optional-dependencies"]["data-versioning"] == ["dvc>=3.0"]


def test_github_actions_python_workflow_matches_ci_contract(project_root_path: Path) -> None:
    repo_root = project_root_path.parent
    workflow_path = repo_root / ".github" / "workflows" / "python.yml"
    workflow = workflow_path.read_text(encoding="utf-8")

    assert workflow_path.exists()
    assert "run-name: Python CI for ${{ github.ref_name }} by @${{ github.actor }}" in workflow
    assert "  workflow_dispatch:" in workflow
    assert '      - ".github/workflows/python.yml"' in workflow
    assert '      - ".pre-commit-config.yaml"' in workflow
    assert '      - "AI/**"' in workflow
    assert "permissions:\n  contents: read" in workflow
    assert "concurrency:\n  group: ${{ github.workflow }}-${{ github.ref }}" in workflow
    assert "  cancel-in-progress: true" in workflow
    assert "defaults:\n  run:\n    shell: pwsh\n    working-directory: AI" in workflow
    assert "    timeout-minutes: 30" in workflow
    assert "      fail-fast: false" in workflow
    assert "        os: [windows-latest]" in workflow
    assert '        python-version: ["3.14"]' in workflow
    assert "          cache: pip" in workflow
    assert "          cache-dependency-path: AI/pyproject.toml" in workflow
    pytest_junit_command = (
        "python -m pytest --junitxml=junit/test-results-${{ matrix.os }}-"
        "${{ matrix.python-version }}.xml"
    )
    assert pytest_junit_command in workflow
    assert "        if: ${{ always() }}" in workflow


def test_root_gitignore_matches_python_and_aion_artifact_contract(project_root_path: Path) -> None:
    repo_root = project_root_path.parent
    gitignore_path = repo_root / ".gitignore"
    gitignore = gitignore_path.read_text(encoding="utf-8")

    expected_patterns = [
        "__pycache__/",
        "*.py[codz]",
        "*$py.class",
        "*.so",
        ".eggs/",
        "share/python-wheels/",
        "*.manifest",
        "*.spec",
        ".tox/",
        ".nox/",
        ".hypothesis/",
        "cover/",
        ".ipynb_checkpoints/",
        "__pypackages__/",
        ".pdm-python",
        ".pdm-build/",
        ".pixi/*",
        "!.pixi/config.toml",
        ".dmypy.json",
        "dmypy.json",
        ".pyre/",
        ".pytype/",
        "cython_debug/",
        ".envrc",
        "ENV/",
        "env.bak/",
        "venv.bak/",
        "junit/",
        "AI/models/",
        "AI/logs/",
        "AI/docs/_build/",
        "AI/data/*",
        "!AI/data/sample.txt",
    ]

    assert gitignore_path.exists()
    for pattern in expected_patterns:
        assert pattern in gitignore


def test_package_runtime_summary_reports_source_checkout(
    monkeypatch,
) -> None:
    def missing_distribution(distribution_name: str) -> object:
        raise package_info.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(package_info.metadata, "distribution", missing_distribution)

    summary = package_info.format_package_runtime_summary()

    assert "Python Package:" in summary
    assert "Distribution: aion-local-ai" in summary
    assert "Import-Package: aion" in summary
    assert "Installiert: nein" in summary
    assert f"Import-Version: {aion.__version__}" in summary
    assert "Import-SemVer: ja version=0.1.0" in summary
    assert "initial-development=ja" in summary


def test_package_runtime_summary_reports_installed_distribution(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class FakeDistribution:
        version = aion.__version__

        def locate_file(self, path: str) -> Path:
            return tmp_path / path

    monkeypatch.setattr(
        package_info.metadata,
        "distribution",
        lambda distribution_name: FakeDistribution(),
    )

    summary = package_info.format_package_runtime_summary()

    assert "Installiert: ja" in summary
    assert f"Distribution-Version: {aion.__version__}" in summary
    assert "Distribution-SemVer: ja version=0.1.0" in summary
    assert f"Distribution-Pfad: {tmp_path.resolve()}" in summary


def test_dependency_group_names_are_sorted(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[dependency-groups]
test = ["pytest"]
dev = ["ruff"]
""".strip(),
        encoding="utf-8",
    )

    assert package_info.dependency_group_names(pyproject) == ("dev", "test")


def test_pip_install_summary_reports_dependency_groups(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[dependency-groups]
dev = ["pytest"]
""".strip(),
        encoding="utf-8",
    )

    summary = package_info.format_pip_install_summary(
        python_executable=r"C:\Python\python.exe",
        pyproject_path=pyproject,
    )

    assert "Pip Installation:" in summary
    assert r"C:\Python\python.exe -m pip install -e ." in summary
    assert "Upgrade-Strategie: only-if-needed (pip default)" in summary
    assert "Dependency-Groups: dev" in summary
    assert r"C:\Python\python.exe -m pip install --group dev" in summary
    assert "requirements.txt wird nicht automatisch entdeckt" in summary
