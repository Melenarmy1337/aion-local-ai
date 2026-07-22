"""Report Semantic Kernel agent-middleware readiness for Aion diagnostics."""

from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "SEMANTIC_KERNEL_CONCEPTS_PLUGINS_URL",
    "SEMANTIC_KERNEL_MARKDOWN_FILE",
    "SEMANTIC_KERNEL_MARKDOWN_URL",
    "SEMANTIC_KERNEL_PYTHON_PACKAGE",
    "SEMANTIC_KERNEL_QUICKSTART_URL",
    "SEMANTIC_KERNEL_REPORT_FILE",
    "SEMANTIC_KERNEL_SOURCE_URL",
    "SemanticKernelCapability",
    "SemanticKernelIntegrationGate",
    "SemanticKernelReadinessReport",
    "SemanticKernelRuntimeInfo",
    "build_semantic_kernel_readiness_report",
    "format_semantic_kernel_summary",
    "render_semantic_kernel_readiness_report_markdown",
    "semantic_kernel_markdown_path",
    "semantic_kernel_report_path",
    "semantic_kernel_runtime_info",
    "write_semantic_kernel_readiness_report",
]

SEMANTIC_KERNEL_SOURCE_URL = "https://learn.microsoft.com/en-us/semantic-kernel/overview/"
SEMANTIC_KERNEL_MARKDOWN_URL = (
    "https://learn.microsoft.com/en-us/semantic-kernel/overview/?accept=text/markdown"
)
SEMANTIC_KERNEL_CONCEPTS_PLUGINS_URL = (
    "https://learn.microsoft.com/en-us/semantic-kernel/concepts/plugins/"
)
SEMANTIC_KERNEL_QUICKSTART_URL = (
    "https://learn.microsoft.com/en-us/semantic-kernel/get-started/quick-start-guide"
)
SEMANTIC_KERNEL_DOCS_GITHUB_URL = (
    "https://github.com/MicrosoftDocs/semantic-kernel-docs/blob/main/"
    "semantic-kernel/overview/index.md"
)
SEMANTIC_KERNEL_PYTHON_PACKAGE = "semantic-kernel"
SEMANTIC_KERNEL_PYTHON_IMPORT = "semantic_kernel"
SEMANTIC_KERNEL_REPORT_FILE = "semantic_kernel_readiness_report.json"
SEMANTIC_KERNEL_MARKDOWN_FILE = "semantic_kernel_readiness_report.md"

_SOURCE_TOPICS = (
    "lightweight open-source development kit",
    "build AI agents",
    "integrate latest AI models into C#, Python, or Java codebase",
    "efficient middleware for enterprise-grade solutions",
    "flexible modular observable",
    "telemetry support",
    "hooks and filters",
    "version 1.0+ support across C#, Python, and Java",
    "committed to non breaking changes",
    "chat-based APIs expanded to voice and video",
    "future-proof model swapping without rewriting codebase",
    "combines prompts with existing APIs",
    "model calls a function through middleware",
    "middleware translates model request to function call and passes results back",
    "existing code as plugin",
    "out-of-the-box connectors",
    "OpenAPI specifications like Microsoft 365 Copilot",
    "agents automatically call functions",
)


@dataclass(frozen=True, slots=True)
class SemanticKernelRuntimeInfo:
    """Describe locally visible Semantic Kernel package state."""

    is_installed: bool
    is_importable: bool
    semantic_kernel_version: str | None
    import_name: str
    import_path: str | None
    version_1_or_newer: bool | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Semantic Kernel runtime description."""

        return {
            "is_installed": self.is_installed,
            "is_importable": self.is_importable,
            "semantic_kernel_version": self.semantic_kernel_version,
            "import_name": self.import_name,
            "import_path": self.import_path,
            "version_1_or_newer": self.version_1_or_newer,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class SemanticKernelCapability:
    """Map one Semantic Kernel source signal to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Semantic Kernel capability mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class SemanticKernelIntegrationGate:
    """Map one agent/plugin source signal to an Aion activation gate."""

    name: str
    source_signal: str
    aion_gate: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Semantic Kernel integration gate."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_gate": self.aion_gate,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SemanticKernelReadinessReport:
    """Represent Semantic Kernel source-derived agent middleware readiness."""

    runtime: SemanticKernelRuntimeInfo
    source_url: str
    markdown_url: str
    plugins_url: str
    quickstart_url: str
    docs_github_url: str
    source_topics: tuple[str, ...]
    capabilities: tuple[SemanticKernelCapability, ...]
    integration_gates: tuple[SemanticKernelIntegrationGate, ...]
    python_package: str
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Semantic Kernel readiness report."""

        return {
            "format": "aion-semantic-kernel-readiness-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "markdown_url": self.markdown_url,
            "plugins_url": self.plugins_url,
            "quickstart_url": self.quickstart_url,
            "docs_github_url": self.docs_github_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "capabilities": [capability.to_dict() for capability in self.capabilities],
            "integration_gates": [gate.to_dict() for gate in self.integration_gates],
            "python_package": self.python_package,
            "aion_position": self.aion_position,
        }


def semantic_kernel_runtime_info() -> SemanticKernelRuntimeInfo:
    """Return local Semantic Kernel package state without importing the package."""

    version = _distribution_version(SEMANTIC_KERNEL_PYTHON_PACKAGE)
    try:
        spec = importlib.util.find_spec(SEMANTIC_KERNEL_PYTHON_IMPORT)
    except Exception as exc:  # pragma: no cover - depends on optional local runtime.
        return SemanticKernelRuntimeInfo(
            is_installed=version is not None,
            is_importable=False,
            semantic_kernel_version=version,
            import_name=SEMANTIC_KERNEL_PYTHON_IMPORT,
            import_path=None,
            version_1_or_newer=_is_version_1_or_newer(version),
            error=f"{type(exc).__name__}: {exc}",
        )

    return SemanticKernelRuntimeInfo(
        is_installed=version is not None or spec is not None,
        is_importable=spec is not None,
        semantic_kernel_version=version,
        import_name=SEMANTIC_KERNEL_PYTHON_IMPORT,
        import_path=str(spec.origin) if spec is not None and spec.origin is not None else None,
        version_1_or_newer=_is_version_1_or_newer(version),
    )


def build_semantic_kernel_readiness_report(
    runtime: SemanticKernelRuntimeInfo | None = None,
) -> SemanticKernelReadinessReport:
    """Build a source-derived Semantic Kernel readiness report for Aion."""

    capabilities = (
        SemanticKernelCapability(
            name="Agent middleware boundary",
            source_topic="lightweight open-source development kit; build AI agents",
            aion_use=(
                "Aion behandelt Semantic Kernel als Agenten-/Middleware-Vertrag, "
                "nicht als Ersatz fuer Modelltraining, Tokenizer, MoE-Router oder "
                "bestehende Inference-Pfade."
            ),
        ),
        SemanticKernelCapability(
            name="Existing API bridge",
            source_topic="combines prompts with existing APIs",
            aion_use=(
                "Vor einem Toolaufruf braucht Aion eine explizite Plugin-Registry "
                "mit Namen, Beschreibung, Argument-Schema, Allowlist und Audit-Log."
            ),
        ),
        SemanticKernelCapability(
            name="Function-call mediation",
            source_topic="model calls a function through middleware",
            aion_use=(
                "Ein Modell darf Funktionsaufrufe nur anfragen. Aion muss validieren, "
                "filtern, ausfuehren und Resultate kontrolliert an den Modellkontext "
                "zurueckgeben."
            ),
        ),
        SemanticKernelCapability(
            name="Hooks and filters",
            source_topic="hooks and filters",
            aion_use=(
                "Pre-/Post-Filter werden als Pflicht-Gate fuer Berechtigungen, "
                "Secret-Redaction, Fairness-sensitive Aktionen und Grounding genutzt."
            ),
        ),
        SemanticKernelCapability(
            name="Telemetry observability",
            source_topic="telemetry support; flexible modular observable",
            aion_use=(
                "Aions Activity-Logs bilden die lokale Basis; kuenftige Agenten-"
                "Events muessen Button/Feld/Tool/Resultat mit redigierten Daten "
                "nachvollziehbar protokollieren."
            ),
        ),
        SemanticKernelCapability(
            name="OpenAPI plugin portability",
            source_topic="OpenAPI specifications like Microsoft 365 Copilot",
            aion_use=(
                "OpenAPI-Dateien duerfen als statische Tool-Manifeste importiert "
                "werden; Netzwerkaufrufe brauchen separate Credentials, Rate-Limits "
                "und Nutzerfreigabe."
            ),
        ),
        SemanticKernelCapability(
            name="Model swapping",
            source_topic="future-proof model swapping without rewriting codebase",
            aion_use=(
                "Backendwechsel bleiben hinter Aions bestehenden Torch/OpenVINO/"
                "ONNX-Readiness-Gates und Regressionstests statt direkt in der GUI."
            ),
        ),
        SemanticKernelCapability(
            name="Multimodal expansion",
            source_topic="chat-based APIs expanded to voice and video",
            aion_use=(
                "Voice/Video sind als spaetere Adapter-Grenze dokumentiert; die "
                "Quelle belegt keine sofortige lokale Audio-/Video-Pipeline."
            ),
        ),
    )
    integration_gates = (
        SemanticKernelIntegrationGate(
            name="Plugin registry",
            source_signal="existing code as plugin",
            aion_gate=(
                "Plugin-Namen, Argumenttypen, Seiteneffekte, Berechtigungen und "
                "Rueckgabeformat muessen versioniert beschrieben sein."
            ),
            status="planned",
        ),
        SemanticKernelIntegrationGate(
            name="Function call allowlist",
            source_signal="model calls a function",
            aion_gate=(
                "Keine freie Python-Ausfuehrung aus Modelltext; nur allowlistete "
                "Funktionen mit Schema-Validierung und Timeout."
            ),
            status="required",
        ),
        SemanticKernelIntegrationGate(
            name="Hooks and filters",
            source_signal="hooks and filters",
            aion_gate=(
                "Vor- und Nachfilter muessen Secrets redigieren, Grounding pruefen "
                "und riskante oder diskriminierende Tool-Aktionen blockieren."
            ),
            status="required",
        ),
        SemanticKernelIntegrationGate(
            name="Telemetry contract",
            source_signal="telemetry support and observable enterprise solutions",
            aion_gate=(
                "Jeder Agentenlauf braucht lokale JSONL-Events fuer Anfrage, "
                "geplante Funktion, validierte Argumente, Resultat und Fehler."
            ),
            status="partly-covered-by-activity-logs",
        ),
        SemanticKernelIntegrationGate(
            name="OpenAPI import",
            source_signal="OpenAPI specifications",
            aion_gate=(
                "OpenAPI wird zuerst als Offline-Manifest gelesen; aktive externe "
                "Calls brauchen getrennte Konfiguration und Credential-Pruefung."
            ),
            status="planned",
        ),
        SemanticKernelIntegrationGate(
            name="Version contract",
            source_signal="Version 1.0+ support across C#, Python, and Java",
            aion_gate=(
                "Aion deklariert Semantic Kernel nur als optionales Extra und meldet "
                "Version/Importierbarkeit im Doctor."
            ),
            status="reported",
        ),
        SemanticKernelIntegrationGate(
            name="Multimodal boundary",
            source_signal="chat-based APIs expanded to voice and video",
            aion_gate=(
                "Audio/Video-Ein- und Ausgabe bleiben separate Adapter mit eigenen "
                "Speicher-, Datenschutz- und Qualitaetschecks."
            ),
            status="planned",
        ),
    )
    return SemanticKernelReadinessReport(
        runtime=runtime or semantic_kernel_runtime_info(),
        source_url=SEMANTIC_KERNEL_SOURCE_URL,
        markdown_url=SEMANTIC_KERNEL_MARKDOWN_URL,
        plugins_url=SEMANTIC_KERNEL_CONCEPTS_PLUGINS_URL,
        quickstart_url=SEMANTIC_KERNEL_QUICKSTART_URL,
        docs_github_url=SEMANTIC_KERNEL_DOCS_GITHUB_URL,
        source_topics=_SOURCE_TOPICS,
        capabilities=capabilities,
        integration_gates=integration_gates,
        python_package=SEMANTIC_KERNEL_PYTHON_PACKAGE,
        aion_position=(
            "Aion nutzt Semantic Kernel als quellenbasierten Vertrag fuer spaetere "
            "Agenten, Plugins, OpenAPI-Manifeste, Tool-Observability und "
            "Hook-/Filter-Governance. Der aktive Trainingspfad, MoE-Router, "
            "Tokenizer, Torch/OpenVINO/ONNX-Readiness und striktes Grounding "
            "bleiben unveraendert. Modelle duerfen Funktionsaufrufe nur anfragen; "
            "Aion muss sie validieren, protokollieren und kontrolliert ausfuehren."
        ),
    )


def format_semantic_kernel_summary(
    report: SemanticKernelReadinessReport | None = None,
) -> str:
    """Format Semantic Kernel readiness for doctor output and the GUI hardware panel."""

    current = report or build_semantic_kernel_readiness_report()
    runtime = current.runtime
    lines = [
        "Semantic Kernel Agent Middleware:",
        f"Quelle: {current.source_url}",
        f"Markdown: {current.markdown_url}",
        f"Plugins: {current.plugins_url}",
        f"Quickstart: {current.quickstart_url}",
        f"Python-Paket: {current.python_package}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
        f"Importierbar: {'ja' if runtime.is_importable else 'nein'}",
        f"Importname: {runtime.import_name}",
    ]
    if runtime.semantic_kernel_version is not None:
        lines.append(f"semantic-kernel: {runtime.semantic_kernel_version}")
    if runtime.version_1_or_newer is not None:
        lines.append(f"Version 1.0+: {'ja' if runtime.version_1_or_newer else 'nein'}")
    if runtime.import_path is not None:
        lines.append(f"Importpfad: {runtime.import_path}")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Faehigkeiten: " + "; ".join(item.name for item in current.capabilities),
            "Integrations-Gates: " + "; ".join(item.name for item in current.integration_gates),
            "Aion-Report: aion semantic-kernel-report --output-dir reports/semantic-kernel",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append("Install-Hinweis: pip install semantic-kernel")
    return "\n".join(lines)


def semantic_kernel_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a Semantic Kernel readiness report."""

    return output_dir / SEMANTIC_KERNEL_REPORT_FILE


def semantic_kernel_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a Semantic Kernel readiness report."""

    return output_dir / SEMANTIC_KERNEL_MARKDOWN_FILE


def write_semantic_kernel_readiness_report(
    report: SemanticKernelReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a Semantic Kernel readiness report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or semantic_kernel_report_path(output_dir)
    markdown_path = markdown_output or semantic_kernel_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_semantic_kernel_readiness_report_markdown(report),
        encoding="utf-8",
    )
    return json_path, markdown_path


def render_semantic_kernel_readiness_report_markdown(
    report: SemanticKernelReadinessReport,
) -> str:
    """Render a compact Markdown report for Aion's Semantic Kernel readiness."""

    runtime = report.runtime
    lines = [
        "# Semantic Kernel Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Markdown: {report.markdown_url}",
        f"- Plugins: {report.plugins_url}",
        f"- Quickstart: {report.quickstart_url}",
        f"- Docs GitHub: {report.docs_github_url}",
        f"- Python package: {report.python_package}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- Importable: {'yes' if runtime.is_importable else 'no'}",
        f"- Version: {runtime.semantic_kernel_version or 'missing'}",
        f"- Version 1.0+: {_format_optional_bool(runtime.version_1_or_newer)}",
        f"- Import path: {runtime.import_path or 'not detected'}",
        "",
        "## Source Topics",
        "",
    ]
    lines.extend(f"- {topic}" for topic in report.source_topics)
    lines.extend(
        [
            "",
            "## Capabilities",
            "",
            "| Name | Source topic | Aion use |",
            "| --- | --- | --- |",
        ]
    )
    for capability in report.capabilities:
        lines.append(f"| {capability.name} | {capability.source_topic} | {capability.aion_use} |")
    lines.extend(
        [
            "",
            "## Integration Gates",
            "",
            "| Name | Source signal | Aion gate | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for gate in report.integration_gates:
        lines.append(f"| {gate.name} | {gate.source_signal} | {gate.aion_gate} | {gate.status} |")
    lines.extend(
        [
            "",
            "## Aion Position",
            "",
            report.aion_position,
            "",
        ]
    )
    return "\n".join(lines)


def _distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _is_version_1_or_newer(version: str | None) -> bool | None:
    if version is None:
        return None
    head = version.split(".", 1)[0]
    try:
        return int(head) >= 1
    except ValueError:
        return None


def _format_optional_bool(value: bool | None) -> str:
    if value is None:
        return "unknown"
    return "yes" if value else "no"
