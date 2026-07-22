"""Report DeepSpeed-inspired distributed scaling readiness for Aion diagnostics."""

from __future__ import annotations

import importlib.metadata as metadata
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ADAM_MIXED_PRECISION_STATE_BYTES_PER_PARAMETER",
    "DEEPSPEED_DOCS_URL",
    "DEEPSPEED_MARKDOWN_FILE",
    "DEEPSPEED_RESEARCH_URL",
    "DEEPSPEED_REPORT_FILE",
    "DEEPSPEED_SOURCE_URL",
    "DeepSpeedCapability",
    "DeepSpeedReadinessReport",
    "DeepSpeedResearchFinding",
    "DeepSpeedRuntimeInfo",
    "DeepSpeedScaleEstimate",
    "ONE_BIT_ADAM_WARMUP_SHARE_RANGE",
    "PYTORCH_SINGLE_GPU_REFERENCE_PARAMETERS",
    "SPARSE_ATTENTION_BLOCK_SPARSE_MEMORY",
    "SPARSE_ATTENTION_DENSE_MEMORY",
    "TRILLION_PARAMETER_REFERENCE",
    "ZERO_OFFLOAD_SINGLE_GPU_REFERENCE_PARAMETERS",
    "build_deepspeed_readiness_report",
    "deepspeed_markdown_path",
    "deepspeed_report_path",
    "deepspeed_runtime_info",
    "estimate_deepspeed_scale_requirements",
    "format_deepspeed_runtime_summary",
    "render_deepspeed_readiness_report_markdown",
    "write_deepspeed_readiness_report",
]

DEEPSPEED_SOURCE_URL = "https://www.deepspeed.ai/"
DEEPSPEED_DOCS_URL = "https://deepspeed.readthedocs.io/"
DEEPSPEED_RESEARCH_URL = (
    "https://www.microsoft.com/en-us/research/blog/"
    "deepspeed-extreme-scale-model-training-for-everyone/"
)
DEEPSPEED_REPORT_FILE = "deepspeed_readiness_report.json"
DEEPSPEED_MARKDOWN_FILE = "deepspeed_readiness_report.md"
ADAM_MIXED_PRECISION_STATE_BYTES_PER_PARAMETER = 16
PYTORCH_SINGLE_GPU_REFERENCE_PARAMETERS = 1_300_000_000
ZERO_OFFLOAD_SINGLE_GPU_REFERENCE_PARAMETERS = 13_000_000_000
TRILLION_PARAMETER_REFERENCE = 1_000_000_000_000
SPARSE_ATTENTION_DENSE_MEMORY = "O(n^2)"
SPARSE_ATTENTION_BLOCK_SPARSE_MEMORY = "O(w n)"
ONE_BIT_ADAM_WARMUP_SHARE_RANGE = (0.15, 0.20)
_SOURCE_TOPICS = (
    "distributed training easy efficient effective",
    "extreme speed and scale for DL training",
    "ZeRO",
    "3D-Parallelism",
    "DeepSpeed-MoE",
    "ZeRO-Infinity",
    "ds_config JSON",
    "ZeRO optimizations",
    "FP16 and BFLOAT16 training options",
    "Flops Profiler",
    "Monitoring and Communication Logging",
    "Model Compression",
    "Data Efficiency",
    "Automatic Tensor Parallelism Inference",
    "Automatic Tensor Parallelism Training",
    "DeepNVMe",
    "Inference",
    "Mixture-of-Experts MoE",
    "MoE Inference",
    "Pipeline Parallelism",
    "ZeRO-Offload",
    "ZeRO++",
    "DeepSpeed Inference",
    "DeepSpeed 3D parallelism trillion-parameter reference",
    "ZeRO-Offload single GPU 13B reference",
    "DeepSpeed Sparse Attention block-sparse long sequences",
    "1-bit Adam communication compression",
    "Arctic Long Sequence Training multi-million token sequences",
    "DeepSpeed-VisualChat multi-modal causal attention",
)


@dataclass(frozen=True, slots=True)
class DeepSpeedRuntimeInfo:
    """Describe locally visible DeepSpeed and adjacent package versions."""

    is_installed: bool
    deepspeed_version: str | None
    torch_version: str | None
    triton_version: str | None
    accelerate_version: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible DeepSpeed runtime description."""

        return {
            "is_installed": self.is_installed,
            "deepspeed_version": self.deepspeed_version,
            "torch_version": self.torch_version,
            "triton_version": self.triton_version,
            "accelerate_version": self.accelerate_version,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class DeepSpeedCapability:
    """Map one DeepSpeed source topic to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible DeepSpeed capability mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class DeepSpeedResearchFinding:
    """Map one DeepSpeed research result to an explicit Aion engineering gate."""

    name: str
    source_signal: str
    aion_gate: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible DeepSpeed research finding."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_gate": self.aion_gate,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class DeepSpeedScaleEstimate:
    """Estimate DeepSpeed-inspired scale gates for a model parameter count."""

    parameters: int
    adam_mixed_precision_state_bytes: int
    activation_checkpointing_recommended: bool
    offload_required_for_single_accelerator: bool
    parallelism_required_for_trillion_scale: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible scale estimate."""

        return {
            "parameters": self.parameters,
            "parameters_label": _format_parameter_count(self.parameters),
            "adam_mixed_precision_state_bytes": self.adam_mixed_precision_state_bytes,
            "adam_mixed_precision_state_label": _format_bytes(
                self.adam_mixed_precision_state_bytes
            ),
            "activation_checkpointing_recommended": self.activation_checkpointing_recommended,
            "offload_required_for_single_accelerator": self.offload_required_for_single_accelerator,
            "parallelism_required_for_trillion_scale": self.parallelism_required_for_trillion_scale,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class DeepSpeedReadinessReport:
    """Represent the DeepSpeed source-derived distributed scaling view for Aion."""

    runtime: DeepSpeedRuntimeInfo
    source_url: str
    docs_url: str
    research_url: str
    source_topics: tuple[str, ...]
    capabilities: tuple[DeepSpeedCapability, ...]
    research_findings: tuple[DeepSpeedResearchFinding, ...]
    scale_estimates: tuple[DeepSpeedScaleEstimate, ...]
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible DeepSpeed readiness report."""

        return {
            "format": "aion-deepspeed-readiness-report",
            "schema_version": 2,
            "source_url": self.source_url,
            "docs_url": self.docs_url,
            "research_url": self.research_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "capabilities": [capability.to_dict() for capability in self.capabilities],
            "research_findings": [finding.to_dict() for finding in self.research_findings],
            "scale_estimates": [estimate.to_dict() for estimate in self.scale_estimates],
            "aion_position": self.aion_position,
        }


def deepspeed_runtime_info() -> DeepSpeedRuntimeInfo:
    """Return local DeepSpeed-adjacent versions without importing heavy packages."""

    deepspeed_version = _distribution_version("deepspeed")
    return DeepSpeedRuntimeInfo(
        is_installed=deepspeed_version is not None,
        deepspeed_version=deepspeed_version,
        torch_version=_distribution_version("torch"),
        triton_version=_distribution_version("triton"),
        accelerate_version=_distribution_version("accelerate"),
    )


def estimate_deepspeed_scale_requirements(parameters: int) -> DeepSpeedScaleEstimate:
    """Estimate memory and routing gates from the DeepSpeed research source."""

    if parameters <= 0:
        raise ValueError("parameters must be positive")

    adam_state_bytes = parameters * ADAM_MIXED_PRECISION_STATE_BYTES_PER_PARAMETER
    activation_checkpointing_recommended = parameters >= PYTORCH_SINGLE_GPU_REFERENCE_PARAMETERS
    offload_required = parameters > PYTORCH_SINGLE_GPU_REFERENCE_PARAMETERS
    trillion_parallelism_required = parameters >= TRILLION_PARAMETER_REFERENCE

    notes = [
        (
            "Mixed-precision Adam state budget uses 16 bytes per parameter, "
            "matching the lab08 signal that 1T parameters need about 16TB "
            "for parameters, gradients and optimizer states."
        )
    ]
    if activation_checkpointing_recommended:
        notes.append(
            "Activation checkpointing should be planned because lab08 describes "
            "activation memory as a separate trillion-scale bottleneck."
        )
    if offload_required:
        notes.append(
            "Single-accelerator training needs an explicit offload or distributed "
            "plan above the 1.3B PyTorch-only reference from lab08."
        )
    if parameters >= ZERO_OFFLOAD_SINGLE_GPU_REFERENCE_PARAMETERS:
        notes.append(
            "13B parameters matches the ZeRO-Offload single-V100 reference and "
            "therefore requires CPU/GPU transfer, throughput and recovery tests."
        )
    if trillion_parallelism_required:
        notes.append(
            "Trillion-scale training must be treated as 3D parallelism, ZeRO "
            "partitioning and topology-aware scheduling work, not a local mode."
        )

    return DeepSpeedScaleEstimate(
        parameters=parameters,
        adam_mixed_precision_state_bytes=adam_state_bytes,
        activation_checkpointing_recommended=activation_checkpointing_recommended,
        offload_required_for_single_accelerator=offload_required,
        parallelism_required_for_trillion_scale=trillion_parallelism_required,
        notes=tuple(notes),
    )


def build_deepspeed_readiness_report(
    runtime: DeepSpeedRuntimeInfo | None = None,
) -> DeepSpeedReadinessReport:
    """Build a source-derived DeepSpeed readiness report for Aion."""

    capabilities = (
        DeepSpeedCapability(
            name="Distributed training and inference",
            source_topic="distributed training easy efficient effective",
            aion_use=(
                "Referenz fuer grossskaliges Training und Inference, ohne Aions "
                "lokalen PyTorch-Single-Process-Pfad still zu ersetzen."
            ),
        ),
        DeepSpeedCapability(
            name="ZeRO memory partitioning",
            source_topic="ZeRO memory optimizations toward training trillion parameter models",
            aion_use=(
                "Planungsanker fuer Parameter-, Gradienten- und Optimizer-State-"
                "Partitionierung; Aion loggt heute Speicher und blockiert unsichere "
                "Multi-Process-Runs, bis der verteilte Pfad rank-sicher ist."
            ),
        ),
        DeepSpeedCapability(
            name="ZeRO-Offload",
            source_topic="ZeRO-Offload democratizing billion-scale model training",
            aion_use=(
                "Bestaetigt CPU-Offload als VRAM-Sparstrategie. Aion hat bereits "
                "`+cpu`-Layer-Offload fuer lokale Runs; DeepSpeed-Offload bleibt ein "
                "explizit zu testender Trainings-Backend-Schritt."
            ),
        ),
        DeepSpeedCapability(
            name="ZeRO-Infinity and DeepNVMe",
            source_topic="ZeRO-Infinity; DeepNVMe",
            aion_use=(
                "Roadmap fuer CPU-/NVMe-Offload und sehr grosse Modelle/Kontexte. "
                "Aion behauptet keine NVMe-Auslagerung, bis I/O-Budget, Checkpoints "
                "und Recovery-Tests vorhanden sind."
            ),
        ),
        DeepSpeedCapability(
            name="3D parallelism",
            source_topic="3D-Parallelism; Pipeline Parallelism; Automatic Tensor Parallelism",
            aion_use=(
                "Trennt Daten-, Tensor- und Pipeline-Parallelitaet als spaetere "
                "bewusste Modi statt als versteckte Launcher-Nebenwirkung."
            ),
        ),
        DeepSpeedCapability(
            name="DeepSpeed-MoE",
            source_topic="DeepSpeed-MoE advancing MoE inference and training",
            aion_use=(
                "Staerkt Aions sparse MoE-Vertrag: Gesamtparameter, aktive "
                "Experten pro Token, Router-Auslastung und spaeterer Expert "
                "Parallelism muessen getrennt sichtbar bleiben."
            ),
        ),
        DeepSpeedCapability(
            name="MoE inference",
            source_topic="MoE Inference",
            aion_use=(
                "Inference fuer sparse Experten bleibt ein eigener Messpfad; "
                "der aktuelle Torch/OpenVINO-Generate-Pfad wird nicht als "
                "DeepSpeed-MoE-Inference ausgegeben."
            ),
        ),
        DeepSpeedCapability(
            name="ds_config JSON",
            source_topic="ds_config JSON; ZeRO optimizations; FP16 and BFLOAT16 training options",
            aion_use=(
                "DeepSpeed-Konfiguration soll spaeter als versionierte JSON-Datei "
                "neben Aions Pydantic/OmegaConf/Hydra-Vertrag exportiert werden."
            ),
        ),
        DeepSpeedCapability(
            name="Profiling and monitoring",
            source_topic="Flops Profiler; Monitoring and Communication Logging",
            aion_use=(
                "Ergaenzt Aions Profiler-, Activity-Log- und PyQtGraph-Metrikpfad "
                "um spaetere FLOPs-, Kommunikation- und Throughput-Berichte."
            ),
        ),
        DeepSpeedCapability(
            name="Compression and quantization",
            source_topic="Model Compression; ZeroQuant; Mixture-of-Quantization",
            aion_use=(
                "Kompression bleibt ein expliziter Export-/Eval-Vertrag. Aion "
                "vermischt sie nicht still mit Trainingsgewichten oder Safetensors."
            ),
        ),
        DeepSpeedCapability(
            name="Data efficiency and autotuning",
            source_topic="Data Efficiency; Autotuning",
            aion_use=(
                "Datenmischungen, Sampling und Tuning sollen messbar als Reports "
                "laufen, nicht als unprotokollierte automatische Magie."
            ),
        ),
        DeepSpeedCapability(
            name="Long sequence and multimodal research cues",
            source_topic=(
                "Arctic Long Sequence Training multi-million token sequences; "
                "DeepSpeed-VisualChat multi-modal causal attention"
            ),
            aion_use=(
                "Unterstuetzt Aions 1M-Token- und Multimodal-Roadmap als "
                "Forschungsrichtung; echte Video/Bild/Audio-Pfade brauchen "
                "separate Adapter, Datenformate, Speicherplaene und Evaluation."
            ),
        ),
    )
    research_findings = (
        DeepSpeedResearchFinding(
            name="3D parallelism",
            source_signal=(
                "DeepSpeed kombiniert ZeRO-Datenparallelitaet, Pipeline-"
                "Parallelitaet und Tensor-Slicing; lab08 nennt ein 1T-Beispiel "
                "mit 4096 A100, 8-way model, 64-way pipeline und 8-way data parallel."
            ),
            aion_gate=(
                "Aion darf Trillion-Scale nur als expliziten Distributed-Plan mit "
                "Topology-, Checkpoint-, Microbatch- und Rank-Safety-Checks ausgeben."
            ),
            status="research-gate",
        ),
        DeepSpeedResearchFinding(
            name="ZeRO-Offload",
            source_signal=(
                "lab08 beschreibt 13B Parameter auf einer 32GB V100 durch "
                "CPU-Offload von Optimizer States und Gradienten, gegenueber "
                "1.3B Parametern im PyTorch-Referenzpfad."
            ),
            aion_gate=(
                "Offload ist ein Speicherbudget-Gate mit gemessener CPU/GPU-"
                "Transferzeit, nicht nur ein Konfigurationsschalter."
            ),
            status="research-gate",
        ),
        DeepSpeedResearchFinding(
            name="Sparse attention",
            source_signal=(
                "lab08 begruendet Block-Sparse Attention als Wechsel von "
                f"{SPARSE_ATTENTION_DENSE_MEMORY} zu {SPARSE_ATTENTION_BLOCK_SPARSE_MEMORY} "
                "und meldet mehr als 10x laengere Sequenzen."
            ),
            aion_gate=(
                "1M-Token-Kontext braucht eine eigene Attention-/Retrieval-"
                "Strategie mit Speicherklasse, Genauigkeitstest und Fallback auf Nichtwissen."
            ),
            status="research-gate",
        ),
        DeepSpeedResearchFinding(
            name="1-bit Adam",
            source_signal=(
                "lab08 beschreibt warmup-basierte 1-bit Adam-Kommunikations-"
                "kompression nach etwa 15-20 Prozent Adam-Warmup und bis zu "
                "5x weniger Kommunikation."
            ),
            aion_gate=(
                "Komprimierte Optimizer-Kommunikation darf erst nach Konvergenz-, "
                "Warmup- und Kommunikationsmessung aktiviert werden."
            ),
            status="research-gate",
        ),
        DeepSpeedResearchFinding(
            name="Batch and communication discipline",
            source_signal=(
                "lab08 trennt Microbatch, Gradient Accumulation, Pipeline-Stages "
                "und Netzwerkbandbreite als Skalierungsfaktoren."
            ),
            aion_gate=(
                "Aion-Reports muessen effektive Batchgroesse, aktive Experten, "
                "Gradient Accumulation und Kommunikationsmetriken getrennt ausweisen."
            ),
            status="research-gate",
        ),
    )
    scale_estimates = (
        estimate_deepspeed_scale_requirements(PYTORCH_SINGLE_GPU_REFERENCE_PARAMETERS),
        estimate_deepspeed_scale_requirements(ZERO_OFFLOAD_SINGLE_GPU_REFERENCE_PARAMETERS),
        estimate_deepspeed_scale_requirements(TRILLION_PARAMETER_REFERENCE),
    )
    return DeepSpeedReadinessReport(
        runtime=runtime or deepspeed_runtime_info(),
        source_url=DEEPSPEED_SOURCE_URL,
        docs_url=DEEPSPEED_DOCS_URL,
        research_url=DEEPSPEED_RESEARCH_URL,
        source_topics=_SOURCE_TOPICS,
        capabilities=capabilities,
        research_findings=research_findings,
        scale_estimates=scale_estimates,
        aion_position=(
            "PyTorch bleibt der aktive Trainingspfad. DeepSpeed wird als "
            "quellenbasierter Vertrag fuer verteilte Skalierung, ZeRO, "
            "Offload, MoE, Monitoring, Kompression, lange Sequenzen und "
            "spaetere Multimodal-Pfade sichtbar gemacht. Aion aktiviert "
            "keinen DeepSpeed-Launcher, keine ZeRO-Partitionierung und kein "
            "NVMe-Offload ohne eigene rank-sichere Tests und reproduzierbare "
            "Konfigurationsartefakte."
        ),
    )


def format_deepspeed_runtime_summary(
    report: DeepSpeedReadinessReport | None = None,
) -> str:
    """Format DeepSpeed readiness for doctor output and the GUI hardware panel."""

    current = report or build_deepspeed_readiness_report()
    runtime = current.runtime
    lines = [
        "DeepSpeed Distributed Scaling Reference:",
        f"Quelle: {current.source_url}",
        f"Docs: {current.docs_url}",
        f"Research: {current.research_url}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
    ]
    if runtime.deepspeed_version is not None:
        lines.append(f"deepspeed: {runtime.deepspeed_version}")
    if runtime.torch_version is not None:
        lines.append(f"torch: {runtime.torch_version}")
    if runtime.triton_version is not None:
        lines.append(f"triton: {runtime.triton_version}")
    if runtime.accelerate_version is not None:
        lines.append(f"accelerate: {runtime.accelerate_version}")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Faehigkeiten: " + "; ".join(item.name for item in current.capabilities),
            "Research-Gates: " + "; ".join(item.name for item in current.research_findings),
            "Skalierungsanker: "
            + "; ".join(
                (
                    f"{_format_parameter_count(item.parameters)} -> "
                    f"{_format_bytes(item.adam_mixed_precision_state_bytes)} Adam-State"
                )
                for item in current.scale_estimates
            ),
            "Aion-Report: aion deepspeed-report --output-dir reports/deepspeed",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append("Install-Hinweis: pip install deepspeed")
    return "\n".join(lines)


def deepspeed_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a DeepSpeed readiness report."""

    return output_dir / DEEPSPEED_REPORT_FILE


def deepspeed_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a DeepSpeed readiness report."""

    return output_dir / DEEPSPEED_MARKDOWN_FILE


def write_deepspeed_readiness_report(
    report: DeepSpeedReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a DeepSpeed readiness report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or deepspeed_report_path(output_dir)
    markdown_path = markdown_output or deepspeed_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_deepspeed_readiness_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_deepspeed_readiness_report_markdown(report: DeepSpeedReadinessReport) -> str:
    """Render a compact Markdown report for Aion's DeepSpeed readiness."""

    runtime = report.runtime
    lines = [
        "# DeepSpeed Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Docs: {report.docs_url}",
        f"- Research: {report.research_url}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- DeepSpeed: {runtime.deepspeed_version or 'missing'}",
        f"- Torch: {runtime.torch_version or 'missing'}",
        f"- Triton: {runtime.triton_version or 'missing'}",
        f"- Accelerate: {runtime.accelerate_version or 'missing'}",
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
            "## Research Gates",
            "",
            "| Name | Source signal | Aion gate | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for finding in report.research_findings:
        lines.append(
            f"| {finding.name} | {finding.source_signal} | {finding.aion_gate} | {finding.status} |"
        )
    lines.extend(
        [
            "",
            "## Scale Estimates",
            "",
            (
                "| Parameters | Adam state | Activation checkpointing | "
                "Single-accelerator offload | Trillion-scale parallelism | Notes |"
            ),
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for estimate in report.scale_estimates:
        lines.append(
            "| "
            f"{_format_parameter_count(estimate.parameters)} | "
            f"{_format_bytes(estimate.adam_mixed_precision_state_bytes)} | "
            f"{'yes' if estimate.activation_checkpointing_recommended else 'no'} | "
            f"{'yes' if estimate.offload_required_for_single_accelerator else 'no'} | "
            f"{'yes' if estimate.parallelism_required_for_trillion_scale else 'no'} | "
            f"{'; '.join(estimate.notes)} |"
        )
    lines.extend(["", "## Aion Position", "", report.aion_position, ""])
    if runtime.error is not None:
        lines.extend(["## Runtime Error", "", runtime.error, ""])
    return "\n".join(lines)


def _distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def _format_parameter_count(parameters: int) -> str:
    if parameters >= 1_000_000_000_000:
        return f"{parameters / 1_000_000_000_000:.0f}T"
    if parameters >= 1_000_000_000:
        return f"{parameters / 1_000_000_000:.1f}B".replace(".0B", "B")
    if parameters >= 1_000_000:
        return f"{parameters / 1_000_000:.1f}M".replace(".0M", "M")
    return str(parameters)


def _format_bytes(value: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB", "PB")
    size = float(value)
    for unit in units:
        if size < 1000 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}".replace(".00", "")
        size /= 1000
    return f"{value} B"
