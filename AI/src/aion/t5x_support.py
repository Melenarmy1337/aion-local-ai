"""Report T5X and SeqIO readiness for Aion diagnostics."""

from __future__ import annotations

import importlib.metadata as metadata
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "T5X_DOCS_URL",
    "T5X_MARKDOWN_FILE",
    "T5X_PAPER_URL",
    "T5X_REPORT_FILE",
    "T5X_SOURCE_URL",
    "T5XCapability",
    "T5XReadinessReport",
    "T5XRuntimeInfo",
    "build_t5x_readiness_report",
    "format_t5x_runtime_summary",
    "render_t5x_readiness_report_markdown",
    "t5x_markdown_path",
    "t5x_report_path",
    "t5x_runtime_info",
    "write_t5x_readiness_report",
]

T5X_SOURCE_URL = "https://github.com/google-research/t5x"
T5X_DOCS_URL = "https://t5x.readthedocs.io/"
T5X_PAPER_URL = "https://arxiv.org/abs/2203.17189"
T5X_REPORT_FILE = "t5x_readiness_report.json"
T5X_MARKDOWN_FILE = "t5x_readiness_report.md"
_SOURCE_TOPICS = (
    "modular composable research-friendly sequence models",
    "high-performance training evaluation inference",
    "JAX and Flax",
    "T5 codebase and Mesh TensorFlow migration",
    "SeqIO tasks and mixtures",
    "Gin configuration and dependency injection",
    "XManager and Vertex AI TPU training",
    "single-host and multi-host TPU quota",
    "GPU single-node and multi-node SLURM pyxis",
    "TFDS data preparation",
    "config.gin reproducibility",
    "model-info parameter shapes axes partitioning optimizer state",
    "PjitPartitioner num_partitions",
    "offline evaluation",
    "inference JSON predictions",
    "TensorFlow SavedModel export",
    "native T5X checkpoints",
    "Mesh TensorFlow checkpoint compatibility",
    "checkpoint conversion",
)


@dataclass(frozen=True, slots=True)
class T5XRuntimeInfo:
    """Describe locally visible T5X, SeqIO, and adjacent JAX stack packages."""

    is_installed: bool
    t5x_version: str | None
    seqio_version: str | None
    jax_version: str | None
    flax_version: str | None
    gin_config_version: str | None
    tensorflow_datasets_version: str | None
    tensorflow_version: str | None
    tensorboard_version: str | None
    xmanager_version: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible T5X runtime description."""

        return {
            "is_installed": self.is_installed,
            "t5x_version": self.t5x_version,
            "seqio_version": self.seqio_version,
            "jax_version": self.jax_version,
            "flax_version": self.flax_version,
            "gin_config_version": self.gin_config_version,
            "tensorflow_datasets_version": self.tensorflow_datasets_version,
            "tensorflow_version": self.tensorflow_version,
            "tensorboard_version": self.tensorboard_version,
            "xmanager_version": self.xmanager_version,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class T5XCapability:
    """Map one T5X source topic to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible T5X capability mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class T5XReadinessReport:
    """Represent the T5X source-derived sequence-model view for Aion."""

    runtime: T5XRuntimeInfo
    source_url: str
    docs_url: str
    paper_url: str
    source_topics: tuple[str, ...]
    capabilities: tuple[T5XCapability, ...]
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible T5X readiness report."""

        return {
            "format": "aion-t5x-readiness-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "docs_url": self.docs_url,
            "paper_url": self.paper_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "capabilities": [capability.to_dict() for capability in self.capabilities],
            "aion_position": self.aion_position,
        }


def t5x_runtime_info() -> T5XRuntimeInfo:
    """Return local T5X/SeqIO/JAX stack versions without heavy imports."""

    t5x_version = _distribution_version("t5x")
    return T5XRuntimeInfo(
        is_installed=t5x_version is not None,
        t5x_version=t5x_version,
        seqio_version=_distribution_version("seqio"),
        jax_version=_distribution_version("jax"),
        flax_version=_distribution_version("flax"),
        gin_config_version=_distribution_version("gin-config"),
        tensorflow_datasets_version=_distribution_version("tensorflow-datasets")
        or _distribution_version("tfds-nightly"),
        tensorflow_version=_distribution_version("tensorflow"),
        tensorboard_version=_distribution_version("tensorboard"),
        xmanager_version=_distribution_version("xmanager"),
    )


def build_t5x_readiness_report(runtime: T5XRuntimeInfo | None = None) -> T5XReadinessReport:
    """Build a source-derived T5X and SeqIO readiness report for Aion."""

    capabilities = (
        T5XCapability(
            name="Sequence-model workflow",
            source_topic="training, evaluation, and inference of sequence models",
            aion_use=(
                "Aion soll train/eval/generate weiterhin als getrennte, "
                "reproduzierbare Befehle mit eigenen Artefakten fuehren."
            ),
        ),
        T5XCapability(
            name="SeqIO task contract",
            source_topic="SeqIO tasks and mixtures",
            aion_use=(
                "Zukuenftige Datenpipelines sollen Task/Mixture, Features, "
                "Vokabular, Preprocessors, Cache-Platzhalter und Metriken "
                "explizit im Report festhalten."
            ),
        ),
        T5XCapability(
            name="Gin reproducibility",
            source_topic="Gin configuration and dependency injection",
            aion_use=(
                "Aion nutzt Hydra/OmegaConf; T5X bestaerkt versionierte "
                "Konfig-Exports und klare Regeln fuer zitierte String-, "
                "Dict-, List- und Tuple-Overrides."
            ),
        ),
        T5XCapability(
            name="Model-info manifest",
            source_topic="model-info parameter shapes axes partitioning optimizer state",
            aion_use=(
                "Trainingsrezepte und Exporte sollen Shape-, Achsen-, "
                "Partitionierungs- und Optimizer-State-Zusammenfassungen "
                "sichtbar machen."
            ),
        ),
        T5XCapability(
            name="Pjit partitioning",
            source_topic="PjitPartitioner num_partitions",
            aion_use=(
                "Ein spaeterer JAX-Pfad kann Partitionen und Mesh-Plan "
                "konfigurierbar machen; der aktuelle PyTorch-Pfad bleibt aktiv."
            ),
        ),
        T5XCapability(
            name="TPU and GPU scaling",
            source_topic="XManager Vertex AI TPU and GPU SLURM pyxis",
            aion_use=(
                "Der Report trennt lokale Readiness von Cloud-/TPU-/SLURM-Starts, "
                "damit keine versteckten externen Jobs ausgelöst werden."
            ),
        ),
        T5XCapability(
            name="TFDS preparation",
            source_topic="TFDS data preparation",
            aion_use=(
                "Quellen- und Datenvorbereitung soll Cache-Pfade, Vorab-Downloads "
                "und wiederholbare Build-Schritte protokollieren."
            ),
        ),
        T5XCapability(
            name="Train eval infer scripts",
            source_topic="t5x/train.py t5x/eval.py t5x/infer.py",
            aion_use=(
                "Aions getrennte Trainings-, Evaluations- und Prompting-Befehle "
                "passen zum T5X-Muster separater Scripts und Artefakte."
            ),
        ),
        T5XCapability(
            name="SavedModel export",
            source_topic="TensorFlow SavedModel export",
            aion_use=(
                "Ein spaeterer Exportpfad soll dtype, Feature-Laengen, Beam-Size, "
                "Batch-Size und Backend-Grenzen explizit deklarieren."
            ),
        ),
        T5XCapability(
            name="Checkpoint migration",
            source_topic="native T5X checkpoints and Mesh TensorFlow conversion",
            aion_use=(
                "Fuer wiederholte grosse Runs sollte ein natives Checkpoint-Format "
                "bevorzugt und jede Konvertierung als eigener Schritt geplant werden."
            ),
        ),
        T5XCapability(
            name="TensorBoard artifacts",
            source_topic="TensorBoard model_dir artifacts",
            aion_use=(
                "Aion protokolliert bereits TensorBoard-nahe Artefakte; T5X "
                "bestaerkt ein festes Modellverzeichnis als Log- und Report-Anker."
            ),
        ),
    )
    return T5XReadinessReport(
        runtime=runtime or t5x_runtime_info(),
        source_url=T5X_SOURCE_URL,
        docs_url=T5X_DOCS_URL,
        paper_url=T5X_PAPER_URL,
        source_topics=_SOURCE_TOPICS,
        capabilities=capabilities,
        aion_position=(
            "PyTorch bleibt der aktive Trainingspfad. T5X wird als "
            "quellenbasierter JAX/SeqIO/Gin/Checkpoint/Partitioning- und "
            "Export-Referenzvertrag sichtbar gemacht, damit ein spaeterer "
            "T5X-Pfad bewusst geplant und getestet wird."
        ),
    )


def format_t5x_runtime_summary(report: T5XReadinessReport | None = None) -> str:
    """Format T5X readiness for doctor output and the GUI hardware panel."""

    current = report or build_t5x_readiness_report()
    runtime = current.runtime
    lines = [
        "T5X/SeqIO Runtime:",
        f"Quelle: {current.source_url}",
        f"Docs: {current.docs_url}",
        f"Paper: {current.paper_url}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
    ]
    if runtime.t5x_version is not None:
        lines.append(f"t5x: {runtime.t5x_version}")
    if runtime.seqio_version is not None:
        lines.append(f"seqio: {runtime.seqio_version}")
    if runtime.jax_version is not None:
        lines.append(f"jax: {runtime.jax_version}")
    if runtime.flax_version is not None:
        lines.append(f"flax: {runtime.flax_version}")
    if runtime.gin_config_version is not None:
        lines.append(f"gin-config: {runtime.gin_config_version}")
    if runtime.tensorflow_datasets_version is not None:
        lines.append(f"tensorflow-datasets: {runtime.tensorflow_datasets_version}")
    if runtime.tensorflow_version is not None:
        lines.append(f"tensorflow: {runtime.tensorflow_version}")
    if runtime.tensorboard_version is not None:
        lines.append(f"tensorboard: {runtime.tensorboard_version}")
    if runtime.xmanager_version is not None:
        lines.append(f"xmanager: {runtime.xmanager_version}")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Faehigkeiten: " + "; ".join(item.name for item in current.capabilities),
            "Aion-Report: aion t5x-report --output-dir reports/t5x",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append(
            "Install-Hinweis: T5X nach Zielhardware aus der Quelle installieren, "
            "z.B. pip install -e '.[tpu]' fuer TPU-VMs."
        )
    return "\n".join(lines)


def t5x_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a T5X readiness report."""

    return output_dir / T5X_REPORT_FILE


def t5x_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a T5X readiness report."""

    return output_dir / T5X_MARKDOWN_FILE


def write_t5x_readiness_report(
    report: T5XReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a T5X readiness report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or t5x_report_path(output_dir)
    markdown_path = markdown_output or t5x_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_t5x_readiness_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_t5x_readiness_report_markdown(report: T5XReadinessReport) -> str:
    """Render a compact Markdown report for Aion's T5X readiness."""

    runtime = report.runtime
    lines = [
        "# T5X/SeqIO Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Docs: {report.docs_url}",
        f"- Paper: {report.paper_url}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- T5X: {runtime.t5x_version or 'missing'}",
        f"- SeqIO: {runtime.seqio_version or 'missing'}",
        f"- JAX: {runtime.jax_version or 'missing'}",
        f"- Flax: {runtime.flax_version or 'missing'}",
        f"- Gin config: {runtime.gin_config_version or 'missing'}",
        f"- TensorFlow Datasets: {runtime.tensorflow_datasets_version or 'missing'}",
        f"- TensorFlow: {runtime.tensorflow_version or 'missing'}",
        f"- TensorBoard: {runtime.tensorboard_version or 'missing'}",
        f"- XManager: {runtime.xmanager_version or 'missing'}",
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
