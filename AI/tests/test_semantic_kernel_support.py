from __future__ import annotations

from importlib.machinery import ModuleSpec
from pathlib import Path

import aion.semantic_kernel_support as semantic_kernel_support


def test_semantic_kernel_runtime_info_reads_distribution_and_spec(monkeypatch) -> None:
    def fake_version(distribution_name: str) -> str:
        if distribution_name == "semantic-kernel":
            return "1.2.3"
        raise semantic_kernel_support.metadata.PackageNotFoundError(distribution_name)

    def fake_find_spec(import_name: str) -> ModuleSpec | None:
        if import_name == "semantic_kernel":
            return ModuleSpec(import_name, loader=None, origin="site/semantic_kernel/__init__.py")
        return None

    monkeypatch.setattr(semantic_kernel_support.metadata, "version", fake_version)
    monkeypatch.setattr(semantic_kernel_support.importlib.util, "find_spec", fake_find_spec)

    info = semantic_kernel_support.semantic_kernel_runtime_info()

    assert info.is_installed is True
    assert info.is_importable is True
    assert info.semantic_kernel_version == "1.2.3"
    assert info.version_1_or_newer is True
    assert info.import_path == "site/semantic_kernel/__init__.py"


def test_semantic_kernel_runtime_info_handles_missing_runtime(monkeypatch) -> None:
    def missing_version(distribution_name: str) -> str:
        raise semantic_kernel_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(semantic_kernel_support.metadata, "version", missing_version)
    monkeypatch.setattr(semantic_kernel_support.importlib.util, "find_spec", lambda _name: None)

    info = semantic_kernel_support.semantic_kernel_runtime_info()

    assert info.is_installed is False
    assert info.is_importable is False
    assert info.version_1_or_newer is None


def test_build_semantic_kernel_report_maps_agent_and_plugin_gates() -> None:
    report = semantic_kernel_support.build_semantic_kernel_readiness_report(
        semantic_kernel_support.SemanticKernelRuntimeInfo(
            is_installed=True,
            is_importable=True,
            semantic_kernel_version="1.0.0",
            import_name="semantic_kernel",
            import_path="site/semantic_kernel/__init__.py",
            version_1_or_newer=True,
        )
    )

    payload = report.to_dict()

    assert payload["format"] == "aion-semantic-kernel-readiness-report"
    assert payload["schema_version"] == 1
    assert report.source_url == semantic_kernel_support.SEMANTIC_KERNEL_SOURCE_URL
    assert "build AI agents" in report.source_topics
    assert "OpenAPI specifications like Microsoft 365 Copilot" in report.source_topics
    assert {capability.name for capability in report.capabilities} >= {
        "Agent middleware boundary",
        "Function-call mediation",
        "Hooks and filters",
        "Telemetry observability",
    }
    assert {gate.name for gate in report.integration_gates} >= {
        "Plugin registry",
        "Function call allowlist",
        "OpenAPI import",
        "Multimodal boundary",
    }


def test_format_semantic_kernel_summary_reports_agent_contract() -> None:
    summary = semantic_kernel_support.format_semantic_kernel_summary(
        semantic_kernel_support.build_semantic_kernel_readiness_report(
            semantic_kernel_support.SemanticKernelRuntimeInfo(
                is_installed=False,
                is_importable=False,
                semantic_kernel_version=None,
                import_name="semantic_kernel",
                import_path=None,
                version_1_or_newer=None,
            )
        )
    )

    assert "Semantic Kernel Agent Middleware:" in summary
    assert "Integrations-Gates:" in summary
    assert "Function call allowlist" in summary
    assert "Install-Hinweis: pip install semantic-kernel" in summary


def test_write_semantic_kernel_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = semantic_kernel_support.build_semantic_kernel_readiness_report(
        semantic_kernel_support.SemanticKernelRuntimeInfo(
            is_installed=True,
            is_importable=True,
            semantic_kernel_version="1.0.0",
            import_name="semantic_kernel",
            import_path="site/semantic_kernel/__init__.py",
            version_1_or_newer=True,
        )
    )

    json_path, markdown_path = semantic_kernel_support.write_semantic_kernel_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "semantic_kernel_readiness_report.json"
    assert markdown_path == tmp_path / "reports" / "semantic_kernel_readiness_report.md"
    assert "aion-semantic-kernel-readiness-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "## Integration Gates" in markdown
    assert "Function call allowlist" in markdown
