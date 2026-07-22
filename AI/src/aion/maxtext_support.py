"""Report MaxText-inspired scalable LLM readiness for Aion diagnostics."""

from __future__ import annotations

import importlib.metadata as metadata
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "MAXTEXT_DOCS_URL",
    "MAXTEXT_MARKDOWN_FILE",
    "MAXTEXT_REPORT_FILE",
    "MAXTEXT_SOURCE_URL",
    "MaxTextCapability",
    "MaxTextReadinessReport",
    "MaxTextRuntimeInfo",
    "build_maxtext_readiness_report",
    "format_maxtext_runtime_summary",
    "maxtext_markdown_path",
    "maxtext_report_path",
    "maxtext_runtime_info",
    "render_maxtext_readiness_report_markdown",
    "write_maxtext_readiness_report",
]

MAXTEXT_SOURCE_URL = "https://github.com/AI-Hypercomputer/maxtext"
MAXTEXT_DOCS_URL = "https://maxtext.readthedocs.io/en/latest/"
MAXTEXT_REPORT_FILE = "maxtext_scaling_report.json"
MAXTEXT_MARKDOWN_FILE = "maxtext_scaling_report.md"
_SOURCE_TOPICS = (
    "simple performant scalable JAX LLM",
    "pre-training",
    "post-training",
    "JAX AI libraries",
    "Flax neural networks",
    "Tunix post-training",
    "Orbax checkpointing",
    "Optax optimization",
    "Grain dataloading",
    "multimodal training",
    "large MoE models",
    "sharding",
    "quantization",
    "checkpointing",
    "vocabulary tiling",
    "multi-token prediction",
    "single-host to very large clusters",
    "vLLM sampling for RL",
    "performance metrics",
)


@dataclass(frozen=True, slots=True)
class MaxTextRuntimeInfo:
    """Describe locally visible MaxText and adjacent JAX AI stack packages."""

    is_installed: bool
    maxtext_version: str | None
    jax_version: str | None
    flax_version: str | None
    optax_version: str | None
    orbax_checkpoint_version: str | None
    grain_version: str | None
    tunix_version: str | None
    vllm_version: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible MaxText runtime description."""

        return {
            "is_installed": self.is_installed,
            "maxtext_version": self.maxtext_version,
            "jax_version": self.jax_version,
            "flax_version": self.flax_version,
            "optax_version": self.optax_version,
            "orbax_checkpoint_version": self.orbax_checkpoint_version,
            "grain_version": self.grain_version,
            "tunix_version": self.tunix_version,
            "vllm_version": self.vllm_version,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class MaxTextCapability:
    """Map one MaxText source topic to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible MaxText capability mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class MaxTextReadinessReport:
    """Represent the MaxText source-derived scaling view for Aion."""

    runtime: MaxTextRuntimeInfo
    source_url: str
    docs_url: str
    source_topics: tuple[str, ...]
    capabilities: tuple[MaxTextCapability, ...]
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible MaxText readiness report."""

        return {
            "format": "aion-maxtext-scaling-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "docs_url": self.docs_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "capabilities": [capability.to_dict() for capability in self.capabilities],
            "aion_position": self.aion_position,
        }


def maxtext_runtime_info() -> MaxTextRuntimeInfo:
    """Return local MaxText/JAX AI stack versions without importing heavy packages."""

    maxtext_version = _distribution_version("maxtext")
    return MaxTextRuntimeInfo(
        is_installed=maxtext_version is not None,
        maxtext_version=maxtext_version,
        jax_version=_distribution_version("jax"),
        flax_version=_distribution_version("flax"),
        optax_version=_distribution_version("optax"),
        orbax_checkpoint_version=_distribution_version("orbax-checkpoint"),
        grain_version=_distribution_version("grain") or _distribution_version("google-grain"),
        tunix_version=_distribution_version("tunix"),
        vllm_version=_distribution_version("vllm"),
    )


def build_maxtext_readiness_report(
    runtime: MaxTextRuntimeInfo | None = None,
) -> MaxTextReadinessReport:
    """Build a source-derived MaxText scaling readiness report for Aion."""

    capabilities = (
        MaxTextCapability(
            name="Pre-training",
            source_topic="pre-training",
            aion_use=(
                "Referenz fuer Aion-Konfigexperimente von kleinen Dense-Modellen "
                "bis zu grossen MoE-Modellen, ohne den aktiven PyTorch-Pfad zu ersetzen."
            ),
        ),
        MaxTextCapability(
            name="Post-training",
            source_topic="post-training",
            aion_use=(
                "Planungsanker fuer SFT/RL/GRPO; Aion hat GRPO-Reward-Berichte, "
                "aber noch keine echte mehrhostfaehige RL-Pipeline."
            ),
        ),
        MaxTextCapability(
            name="JAX AI stack",
            source_topic=(
                "Flax neural networks; Optax optimization; Orbax checkpointing; Grain dataloading"
            ),
            aion_use=(
                "Verbindet die bereits sichtbaren JAX-/Flax-Berichte mit spaeteren "
                "Optimizer-, Checkpoint- und Datenladevertraegen."
            ),
        ),
        MaxTextCapability(
            name="Large MoE",
            source_topic="large MoE models",
            aion_use=(
                "Aion soll klar zwischen Gesamt-Experten und aktiven Experten pro "
                "Token unterscheiden und MoE-Kapazitaet messbar dokumentieren."
            ),
        ),
        MaxTextCapability(
            name="Sharding",
            source_topic="sharding",
            aion_use=(
                "Forschungsanker fuer spaetere Tensor-, Daten- und Expert-Parallelitaet; "
                "der aktuelle lokale Lauf bleibt bewusst single-process."
            ),
        ),
        MaxTextCapability(
            name="Quantization",
            source_topic="quantization",
            aion_use=(
                "Speicher- und Inference-Strategie fuer spaetere Export-/Eval-Pfade, "
                "nicht als stiller Trainingsmoduswechsel."
            ),
        ),
        MaxTextCapability(
            name="Checkpointing",
            source_topic="checkpointing",
            aion_use=(
                "Orbax-artige robuste Checkpoint-Vertraege als Referenz fuer grosse "
                "Runs, Wiederaufnahme und Artefaktintegritaet."
            ),
        ),
        MaxTextCapability(
            name="Vocabulary tiling",
            source_topic="vocabulary tiling",
            aion_use=(
                "Memory-aware Vokabularprojektion als Report-/Roadmap-Knopf fuer "
                "grosse Vokabulare und knappe VRAM-Budgets."
            ),
        ),
        MaxTextCapability(
            name="Multi-Token Prediction",
            source_topic="multi-token prediction",
            aion_use=(
                "Aion besitzt bereits `mtp_depth` und `mtp_loss_weight`; MaxText "
                "bestaetigt, dass MTP als Effizienzthema sichtbar geloggt werden soll."
            ),
        ),
        MaxTextCapability(
            name="Multimodal training",
            source_topic="multimodal training",
            aion_use=(
                "Gemma-/Llama-VLM-Support ist ein Roadmap-Signal fuer Bild/Video/Audio, "
                "aber in diesem Schritt kein implementierter Multimodal-Backendwechsel."
            ),
        ),
        MaxTextCapability(
            name="Performance metrics",
            source_topic="performance metrics",
            aion_use=(
                "MFU, Tokens/s und Aufmerksamkeitsvarianten werden als spaeterer "
                "Messvertrag fuer grosse Kontexte und lange Sequenzen vorgemerkt."
            ),
        ),
    )
    return MaxTextReadinessReport(
        runtime=runtime or maxtext_runtime_info(),
        source_url=MAXTEXT_SOURCE_URL,
        docs_url=MAXTEXT_DOCS_URL,
        source_topics=_SOURCE_TOPICS,
        capabilities=capabilities,
        aion_position=(
            "PyTorch bleibt der aktive Trainingspfad. MaxText wird als quellenbasierter "
            "Skalierungs-, MoE-, Post-Training- und Multimodal-Referenzvertrag sichtbar "
            "gemacht, damit ein spaeterer JAX/MaxText-Pfad bewusst geplant und getestet wird."
        ),
    )


def format_maxtext_runtime_summary(report: MaxTextReadinessReport | None = None) -> str:
    """Format MaxText scaling readiness for doctor output and the GUI hardware panel."""

    current = report or build_maxtext_readiness_report()
    runtime = current.runtime
    lines = [
        "MaxText Scaling Reference:",
        f"Quelle: {current.source_url}",
        f"Docs: {current.docs_url}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
    ]
    if runtime.maxtext_version is not None:
        lines.append(f"maxtext: {runtime.maxtext_version}")
    if runtime.jax_version is not None:
        lines.append(f"jax: {runtime.jax_version}")
    if runtime.flax_version is not None:
        lines.append(f"flax: {runtime.flax_version}")
    if runtime.optax_version is not None:
        lines.append(f"optax: {runtime.optax_version}")
    if runtime.orbax_checkpoint_version is not None:
        lines.append(f"orbax-checkpoint: {runtime.orbax_checkpoint_version}")
    if runtime.grain_version is not None:
        lines.append(f"grain: {runtime.grain_version}")
    if runtime.tunix_version is not None:
        lines.append(f"tunix: {runtime.tunix_version}")
    if runtime.vllm_version is not None:
        lines.append(f"vllm: {runtime.vllm_version}")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Faehigkeiten: " + "; ".join(item.name for item in current.capabilities),
            "Aion-Report: aion maxtext-report --output-dir reports/maxtext",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append("Install-Hinweis: pip install maxtext")
    return "\n".join(lines)


def maxtext_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a MaxText scaling report."""

    return output_dir / MAXTEXT_REPORT_FILE


def maxtext_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a MaxText scaling report."""

    return output_dir / MAXTEXT_MARKDOWN_FILE


def write_maxtext_readiness_report(
    report: MaxTextReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a MaxText scaling report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or maxtext_report_path(output_dir)
    markdown_path = markdown_output or maxtext_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_maxtext_readiness_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_maxtext_readiness_report_markdown(report: MaxTextReadinessReport) -> str:
    """Render a compact Markdown report for Aion's MaxText scaling readiness."""

    runtime = report.runtime
    lines = [
        "# MaxText Scaling Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Docs: {report.docs_url}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- MaxText: {runtime.maxtext_version or 'missing'}",
        f"- JAX: {runtime.jax_version or 'missing'}",
        f"- Flax: {runtime.flax_version or 'missing'}",
        f"- Optax: {runtime.optax_version or 'missing'}",
        f"- Orbax checkpoint: {runtime.orbax_checkpoint_version or 'missing'}",
        f"- Grain: {runtime.grain_version or 'missing'}",
        f"- Tunix: {runtime.tunix_version or 'missing'}",
        f"- vLLM: {runtime.vllm_version or 'missing'}",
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
    lines.extend(["", "## Aion Position", "", report.aion_position, ""])
    if runtime.error is not None:
        lines.extend(["## Runtime Error", "", runtime.error, ""])
    return "\n".join(lines)


def _distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
