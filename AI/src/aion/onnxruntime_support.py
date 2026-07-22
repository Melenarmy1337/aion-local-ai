"""Report ONNX Runtime deployment readiness for Aion diagnostics."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

__all__ = [
    "ONNXRUNTIME_DOCS_URL",
    "ONNXRUNTIME_INFERENCE_EXAMPLES_URL",
    "ONNXRUNTIME_MARKDOWN_FILE",
    "ONNXRUNTIME_QNN_PLUGIN_URL",
    "ONNXRUNTIME_REPORT_FILE",
    "ONNXRUNTIME_ROADMAP_URL",
    "ONNXRUNTIME_SOURCE_URL",
    "ONNXRUNTIME_TRAINING_EXAMPLES_URL",
    "ONNXRUNTIME_TRAINING_DOCS_URL",
    "ONNXRUNTIME_TORCH_ORT_CONFIGURE_COMMAND",
    "ONNXRUNTIME_TORCH_ORT_INSTALL_COMMAND",
    "OnnxRuntimeCapability",
    "OnnxRuntimeReadinessReport",
    "OnnxRuntimeRuntimeInfo",
    "OnnxRuntimeTrainingContract",
    "build_onnxruntime_readiness_report",
    "format_onnxruntime_summary",
    "onnxruntime_markdown_path",
    "onnxruntime_report_path",
    "onnxruntime_runtime_info",
    "render_onnxruntime_readiness_report_markdown",
    "write_onnxruntime_readiness_report",
]

ONNXRUNTIME_SOURCE_URL = "https://github.com/microsoft/onnxruntime"
ONNXRUNTIME_DOCS_URL = "https://onnxruntime.ai/docs"
ONNXRUNTIME_ROADMAP_URL = "https://onnxruntime.ai/roadmap"
ONNXRUNTIME_TRAINING_DOCS_URL = "https://onnxruntime.ai/docs/get-started/training-pytorch.html"
ONNXRUNTIME_INFERENCE_EXAMPLES_URL = "https://github.com/microsoft/onnxruntime-inference-examples"
ONNXRUNTIME_TRAINING_EXAMPLES_URL = "https://github.com/microsoft/onnxruntime-training-examples"
ONNXRUNTIME_QNN_PLUGIN_URL = "https://github.com/onnxruntime/onnxruntime-qnn"
ONNXRUNTIME_REPORT_FILE = "onnxruntime_readiness_report.json"
ONNXRUNTIME_MARKDOWN_FILE = "onnxruntime_readiness_report.md"
ONNXRUNTIME_TORCH_ORT_INSTALL_COMMAND = ("pip", "install", "torch-ort")
ONNXRUNTIME_TORCH_ORT_CONFIGURE_COMMAND = ("python", "-m", "torch_ort.configure")
ONNXRUNTIME_WINDOWS_TELEMETRY_NOTICE = (
    "Windows distributions of ONNX Runtime may collect usage data according to "
    "the local lab09 README/Privacy link; Aion must surface that as an explicit "
    "deployment/privacy gate before enabling an ONNX Runtime package path."
)
_SOURCE_TOPICS = (
    "cross-platform inference and training machine-learning accelerator",
    "faster customer experiences and lower costs",
    "PyTorch and TensorFlow/Keras model support",
    "classical ML support: scikit-learn, LightGBM, XGBoost",
    "hardware, driver and operating-system compatibility",
    "hardware accelerators",
    "graph optimizations and transforms",
    "multi-node NVIDIA GPU transformer training accelerator",
    "one-line addition for existing PyTorch training scripts",
    "inference examples repository",
    "training examples repository",
    "QNN Plugin Execution Provider repository",
    "release roadmap",
    "Windows distribution telemetry notice",
    "Microsoft Open Source Code of Conduct",
    "MIT License",
    "ORTModule PyTorch frontend training engine",
    "single-line ORTModule model wrap",
    "optimized automatically-exported ONNX forward and backward graph",
    "torch-ort install and torch_ort.configure setup",
    "CUDA-library-mapped default training packages",
)


class _OnnxRuntimeProviderRuntime(Protocol):
    def get_available_providers(self) -> Iterable[object]:
        """Return the ONNX Runtime execution providers exposed by the module."""


@dataclass(frozen=True, slots=True)
class OnnxRuntimeRuntimeInfo:
    """Describe locally visible ONNX Runtime packages and providers."""

    is_installed: bool
    is_importable: bool
    onnxruntime_version: str | None
    onnxruntime_gpu_version: str | None
    onnxruntime_directml_version: str | None
    onnxruntime_openvino_version: str | None
    onnxruntime_training_version: str | None
    torch_ort_version: str | None
    onnx_version: str | None
    torch_version: str | None
    available_providers: tuple[str, ...]
    import_path: str | None
    torch_ort_is_importable: bool = False
    ortmodule_available: bool = False
    torch_ort_import_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible ONNX Runtime runtime description."""

        return {
            "is_installed": self.is_installed,
            "is_importable": self.is_importable,
            "onnxruntime_version": self.onnxruntime_version,
            "onnxruntime_gpu_version": self.onnxruntime_gpu_version,
            "onnxruntime_directml_version": self.onnxruntime_directml_version,
            "onnxruntime_openvino_version": self.onnxruntime_openvino_version,
            "onnxruntime_training_version": self.onnxruntime_training_version,
            "torch_ort_version": self.torch_ort_version,
            "onnx_version": self.onnx_version,
            "torch_version": self.torch_version,
            "available_providers": list(self.available_providers),
            "import_path": self.import_path,
            "torch_ort_is_importable": self.torch_ort_is_importable,
            "ortmodule_available": self.ortmodule_available,
            "torch_ort_import_path": self.torch_ort_import_path,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class OnnxRuntimeCapability:
    """Map one ONNX Runtime source signal to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible ONNX Runtime capability mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class OnnxRuntimeTrainingContract:
    """Map one ORTModule training source step to an Aion activation gate."""

    name: str
    source_signal: str
    aion_gate: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible ORTModule training contract mapping."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_gate": self.aion_gate,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class OnnxRuntimeReadinessReport:
    """Represent the ONNX Runtime source-derived deployment view for Aion."""

    runtime: OnnxRuntimeRuntimeInfo
    source_url: str
    docs_url: str
    training_docs_url: str
    roadmap_url: str
    inference_examples_url: str
    training_examples_url: str
    qnn_plugin_url: str
    source_topics: tuple[str, ...]
    capabilities: tuple[OnnxRuntimeCapability, ...]
    training_contracts: tuple[OnnxRuntimeTrainingContract, ...]
    torch_ort_install_command: tuple[str, ...]
    torch_ort_configure_command: tuple[str, ...]
    privacy_notice: str
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible ONNX Runtime readiness report."""

        return {
            "format": "aion-onnxruntime-readiness-report",
            "schema_version": 2,
            "source_url": self.source_url,
            "docs_url": self.docs_url,
            "training_docs_url": self.training_docs_url,
            "roadmap_url": self.roadmap_url,
            "inference_examples_url": self.inference_examples_url,
            "training_examples_url": self.training_examples_url,
            "qnn_plugin_url": self.qnn_plugin_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "capabilities": [capability.to_dict() for capability in self.capabilities],
            "training_contracts": [contract.to_dict() for contract in self.training_contracts],
            "torch_ort_install_command": list(self.torch_ort_install_command),
            "torch_ort_configure_command": list(self.torch_ort_configure_command),
            "privacy_notice": self.privacy_notice,
            "aion_position": self.aion_position,
        }


def onnxruntime_runtime_info(
    ort_module: object | None = None,
    torch_ort_module: object | None = None,
) -> OnnxRuntimeRuntimeInfo:
    """Return local ONNX Runtime package versions and execution providers."""

    onnxruntime_version = _distribution_version("onnxruntime")
    onnxruntime_gpu_version = _distribution_version("onnxruntime-gpu")
    onnxruntime_directml_version = _distribution_version("onnxruntime-directml")
    onnxruntime_openvino_version = _distribution_version("onnxruntime-openvino")
    onnxruntime_training_version = _distribution_version(
        "onnxruntime-training"
    ) or _distribution_version("onnxruntime-training-gpu")
    torch_ort_version = _distribution_version("torch-ort")
    module = ort_module
    training_module = torch_ort_module
    import_error: str | None = None

    if module is None and importlib.util.find_spec("onnxruntime") is not None:
        try:
            module = importlib.import_module("onnxruntime")
        except Exception as exc:  # pragma: no cover - depends on optional local runtime.
            import_error = f"{type(exc).__name__}: {exc}"

    if training_module is None and importlib.util.find_spec("torch_ort") is not None:
        try:
            training_module = importlib.import_module("torch_ort")
        except Exception as exc:  # pragma: no cover - depends on optional local runtime.
            import_error = f"{type(exc).__name__}: {exc}"

    providers: tuple[str, ...] = ()
    provider_error = import_error
    if module is not None:
        try:
            provider_runtime = cast(_OnnxRuntimeProviderRuntime, module)
            providers = tuple(
                str(provider) for provider in provider_runtime.get_available_providers()
            )
        except Exception as exc:  # pragma: no cover - depends on optional local runtime.
            provider_error = f"{type(exc).__name__}: {exc}"

    is_installed = any(
        version is not None
        for version in (
            onnxruntime_version,
            onnxruntime_gpu_version,
            onnxruntime_directml_version,
            onnxruntime_openvino_version,
            onnxruntime_training_version,
            torch_ort_version,
        )
    )
    return OnnxRuntimeRuntimeInfo(
        is_installed=is_installed or module is not None or training_module is not None,
        is_importable=module is not None,
        onnxruntime_version=onnxruntime_version or _module_version(module),
        onnxruntime_gpu_version=onnxruntime_gpu_version,
        onnxruntime_directml_version=onnxruntime_directml_version,
        onnxruntime_openvino_version=onnxruntime_openvino_version,
        onnxruntime_training_version=onnxruntime_training_version,
        torch_ort_version=torch_ort_version or _module_version(training_module),
        onnx_version=_distribution_version("onnx"),
        torch_version=_distribution_version("torch"),
        available_providers=providers,
        import_path=_module_path(module),
        torch_ort_is_importable=training_module is not None,
        ortmodule_available=_has_attribute(training_module, "ORTModule"),
        torch_ort_import_path=_module_path(training_module),
        error=provider_error,
    )


def build_onnxruntime_readiness_report(
    runtime: OnnxRuntimeRuntimeInfo | None = None,
) -> OnnxRuntimeReadinessReport:
    """Build a source-derived ONNX Runtime readiness report for Aion."""

    capabilities = (
        OnnxRuntimeCapability(
            name="Cross-platform accelerator",
            source_topic="cross-platform inference and training machine-learning accelerator",
            aion_use=(
                "Aion behandelt ONNX Runtime als Deployment-/Inference-"
                "Beschleunigervertrag, nicht als stillen Ersatz fuer den lokalen "
                "PyTorch-Trainingspfad."
            ),
        ),
        OnnxRuntimeCapability(
            name="Framework boundary",
            source_topic="PyTorch, TensorFlow/Keras and classical ML model support",
            aion_use=(
                "Ein spaeterer ONNX-Export muss Checkpoint, Tokenizer, Shapes, "
                "DType und numerische Regression gegen den Torch-Pfad pruefen."
            ),
        ),
        OnnxRuntimeCapability(
            name="Hardware execution providers",
            source_topic=(
                "hardware accelerators; hardware, driver and operating-system compatibility"
            ),
            aion_use=(
                "Execution Provider werden als explizite Zielgeraete berichtet; "
                "CPU, GPU, NPU/QNN, WebGPU oder OpenVINO duerfen nicht aus OS-"
                "Hardware allein abgeleitet werden."
            ),
        ),
        OnnxRuntimeCapability(
            name="Graph optimizations",
            source_topic="graph optimizations and transforms",
            aion_use=(
                "Graph-Optimierung wird ein separater Export-/Validierungsstep mit "
                "Fallback auf Torch/OpenVINO und belegter Ausgabequalitaet."
            ),
        ),
        OnnxRuntimeCapability(
            name="Transformer training path",
            source_topic="multi-node NVIDIA GPU transformer training accelerator",
            aion_use=(
                "ORT-Training bleibt bis zur Detailquelle `lab10` ein geplanter "
                "Multi-Node-NVIDIA-Pfad; Aion aktiviert damit kein lokales DDP."
            ),
        ),
        OnnxRuntimeCapability(
            name="Samples and roadmap",
            source_topic=(
                "inference examples repository; training examples repository; release roadmap"
            ),
            aion_use=(
                "Beispiele und Roadmap werden als Reproduzierbarkeitsanker fuer "
                "spaetere ONNX-Export-, Inference- und Training-Berichte genutzt."
            ),
        ),
        OnnxRuntimeCapability(
            name="Plugin execution providers",
            source_topic=(
                "QNN Plugin Execution Provider repository; plugin-ep-cuda; plugin-ep-webgpu"
            ),
            aion_use=(
                "Plugin-EPs bleiben installierbare Zielprofile. Aion meldet sie "
                "nur, wenn die Runtime oder ein Exportplan sie wirklich belegt."
            ),
        ),
        OnnxRuntimeCapability(
            name="Telemetry and governance",
            source_topic="Windows distribution telemetry notice; code of conduct; MIT License",
            aion_use=(
                "ONNX Runtime wird mit Privacy-/Telemetry-Hinweis, Lizenz- und "
                "Governance-Notiz dokumentiert, bevor Pakete produktiv gebundelt werden."
            ),
        ),
    )
    training_contracts = (
        OnnxRuntimeTrainingContract(
            name="Install torch-ort",
            source_signal="pip install torch-ort installs torch_ort and onnxruntime-training",
            aion_gate=(
                "Aion muss torch-ort und onnxruntime-training getrennt von der "
                "normalen Inference-Runtime erkennen und als optionalen Pfad melden."
            ),
            status="reported",
        ),
        OnnxRuntimeTrainingContract(
            name="Configure against local PyTorch",
            source_signal="python -m torch_ort.configure",
            aion_gate=(
                "Vor Aktivierung muss die lokale Torch-Version bewusst mit "
                "torch_ort.configure abgeglichen werden."
            ),
            status="manual-required",
        ),
        OnnxRuntimeTrainingContract(
            name="Wrap PyTorch model with ORTModule",
            source_signal="model = ORTModule(build_model())",
            aion_gate=(
                "Aion darf ORTModule erst hinter einem expliziten Trainingsbackend-"
                "Schalter nutzen und muss Checkpoint-/State-Dict-Kompatibilitaet testen."
            ),
            status="planned",
        ),
        OnnxRuntimeTrainingContract(
            name="Automatic ONNX training graph",
            source_signal="optimized automatically-exported ONNX forward and backward graph",
            aion_gate=(
                "Forward, Backward, Loss, Gradienten, RNG und numerische Regression "
                "muessen gegen den Torch-Pfad verglichen werden."
            ),
            status="planned",
        ),
        OnnxRuntimeTrainingContract(
            name="CUDA package mapping",
            source_signal="default packages are mapped to specific CUDA library versions",
            aion_gate=(
                "Aion muss CUDA-/XPU-/CPU-Ziel und Paketvariante sichtbar machen; "
                "auf Intel XPU ist ORTModule-Training nicht automatisch passend."
            ),
            status="blocked-until-hardware-match",
        ),
        OnnxRuntimeTrainingContract(
            name="Training examples",
            source_signal="ONNX Runtime Training Examples repository",
            aion_gate=(
                "Konkrete Aktivierung braucht ein kleines reproduzierbares Beispiel "
                "und Recovery-Tests fuer Checkpoints."
            ),
            status="planned",
        ),
    )
    return OnnxRuntimeReadinessReport(
        runtime=runtime or onnxruntime_runtime_info(),
        source_url=ONNXRUNTIME_SOURCE_URL,
        docs_url=ONNXRUNTIME_DOCS_URL,
        training_docs_url=ONNXRUNTIME_TRAINING_DOCS_URL,
        roadmap_url=ONNXRUNTIME_ROADMAP_URL,
        inference_examples_url=ONNXRUNTIME_INFERENCE_EXAMPLES_URL,
        training_examples_url=ONNXRUNTIME_TRAINING_EXAMPLES_URL,
        qnn_plugin_url=ONNXRUNTIME_QNN_PLUGIN_URL,
        source_topics=_SOURCE_TOPICS,
        capabilities=capabilities,
        training_contracts=training_contracts,
        torch_ort_install_command=ONNXRUNTIME_TORCH_ORT_INSTALL_COMMAND,
        torch_ort_configure_command=ONNXRUNTIME_TORCH_ORT_CONFIGURE_COMMAND,
        privacy_notice=ONNXRUNTIME_WINDOWS_TELEMETRY_NOTICE,
        aion_position=(
            "PyTorch bleibt der aktive Trainingspfad und OpenVINO bleibt Aions "
            "aktuell implementierter alternativer Inference-Export. ONNX Runtime "
            "wird als quellenbasierter Vertrag fuer portablen ONNX-Export, "
            "Execution-Provider-Auswahl, Graph-Optimierung, Telemetry-Transparenz "
            "und spaetere ORTModule-Training-Experimente sichtbar gemacht. "
            "lab10 macht ORTModule als moeglichen PyTorch-Trainingswrapper sichtbar, "
            "aber Aion aktiviert ihn erst nach explizitem Backend-Schalter, "
            "torch_ort.configure, Hardware-Paketabgleich und Torch-Regressionstests."
        ),
    )


def format_onnxruntime_summary(report: OnnxRuntimeReadinessReport | None = None) -> str:
    """Format ONNX Runtime readiness for doctor output and the GUI hardware panel."""

    current = report or build_onnxruntime_readiness_report()
    runtime = current.runtime
    lines = [
        "ONNX Runtime Readiness:",
        f"Quelle: {current.source_url}",
        f"Docs: {current.docs_url}",
        f"Training-Docs: {current.training_docs_url}",
        f"Roadmap: {current.roadmap_url}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
        f"Importierbar: {'ja' if runtime.is_importable else 'nein'}",
    ]
    if runtime.onnxruntime_version is not None:
        lines.append(f"onnxruntime: {runtime.onnxruntime_version}")
    if runtime.onnxruntime_gpu_version is not None:
        lines.append(f"onnxruntime-gpu: {runtime.onnxruntime_gpu_version}")
    if runtime.onnxruntime_directml_version is not None:
        lines.append(f"onnxruntime-directml: {runtime.onnxruntime_directml_version}")
    if runtime.onnxruntime_openvino_version is not None:
        lines.append(f"onnxruntime-openvino: {runtime.onnxruntime_openvino_version}")
    if runtime.onnxruntime_training_version is not None:
        lines.append(f"onnxruntime-training: {runtime.onnxruntime_training_version}")
    if runtime.torch_ort_version is not None:
        lines.append(f"torch-ort: {runtime.torch_ort_version}")
    if runtime.onnx_version is not None:
        lines.append(f"onnx: {runtime.onnx_version}")
    if runtime.torch_version is not None:
        lines.append(f"torch: {runtime.torch_version}")
    lines.append(f"torch_ort importierbar: {'ja' if runtime.torch_ort_is_importable else 'nein'}")
    lines.append(f"ORTModule verfuegbar: {'ja' if runtime.ortmodule_available else 'nein'}")
    if runtime.available_providers:
        lines.append("Execution Providers: " + ", ".join(runtime.available_providers))
    else:
        lines.append("Execution Providers: nicht ermittelt")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Faehigkeiten: " + "; ".join(item.name for item in current.capabilities),
            "ORTModule-Training-Gates: "
            + "; ".join(item.name for item in current.training_contracts),
            "torch-ort Installation: " + " ".join(current.torch_ort_install_command),
            "torch-ort Configure: " + " ".join(current.torch_ort_configure_command),
            "Privacy: " + current.privacy_notice,
            "Aion-Report: aion onnxruntime-report --output-dir reports/onnxruntime",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append("Install-Hinweis: pip install onnxruntime")
    if not runtime.torch_ort_is_importable:
        lines.append("ORT-Training-Hinweis: pip install torch-ort; python -m torch_ort.configure")
    return "\n".join(lines)


def onnxruntime_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for an ONNX Runtime readiness report."""

    return output_dir / ONNXRUNTIME_REPORT_FILE


def onnxruntime_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for an ONNX Runtime readiness report."""

    return output_dir / ONNXRUNTIME_MARKDOWN_FILE


def write_onnxruntime_readiness_report(
    report: OnnxRuntimeReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write an ONNX Runtime readiness report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or onnxruntime_report_path(output_dir)
    markdown_path = markdown_output or onnxruntime_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_onnxruntime_readiness_report_markdown(report),
        encoding="utf-8",
    )
    return json_path, markdown_path


def render_onnxruntime_readiness_report_markdown(
    report: OnnxRuntimeReadinessReport,
) -> str:
    """Render a compact Markdown report for Aion's ONNX Runtime readiness."""

    runtime = report.runtime
    lines = [
        "# ONNX Runtime Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Docs: {report.docs_url}",
        f"- Training docs: {report.training_docs_url}",
        f"- Roadmap: {report.roadmap_url}",
        f"- Inference examples: {report.inference_examples_url}",
        f"- Training examples: {report.training_examples_url}",
        f"- QNN plugin: {report.qnn_plugin_url}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- Importable: {'yes' if runtime.is_importable else 'no'}",
        f"- ONNX Runtime: {runtime.onnxruntime_version or 'missing'}",
        f"- torch-ort: {runtime.torch_ort_version or 'missing'}",
        f"- torch_ort importable: {'yes' if runtime.torch_ort_is_importable else 'no'}",
        f"- ORTModule: {'yes' if runtime.ortmodule_available else 'no'}",
        f"- ONNX: {runtime.onnx_version or 'missing'}",
        f"- Torch: {runtime.torch_version or 'missing'}",
        f"- Execution providers: {', '.join(runtime.available_providers) or 'not detected'}",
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
            "## ORTModule Training Contracts",
            "",
            f"- Install: `{' '.join(report.torch_ort_install_command)}`",
            f"- Configure: `{' '.join(report.torch_ort_configure_command)}`",
            "",
            "| Name | Source signal | Aion gate | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for contract in report.training_contracts:
        lines.append(
            f"| {contract.name} | {contract.source_signal} | "
            f"{contract.aion_gate} | {contract.status} |"
        )
    lines.extend(
        [
            "",
            "## Privacy Notice",
            "",
            report.privacy_notice,
            "",
            "## Aion Position",
            "",
            report.aion_position,
            "",
        ]
    )
    if runtime.error is not None:
        lines.extend(["## Runtime Error", "", runtime.error, ""])
    return "\n".join(lines)


def _distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def _module_version(module: object | None) -> str | None:
    if module is None:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def _module_path(module: object | None) -> str | None:
    if module is None:
        return None
    path = getattr(module, "__file__", None)
    return str(path) if path is not None else None


def _has_attribute(module: object | None, name: str) -> bool:
    return module is not None and getattr(module, name, None) is not None
