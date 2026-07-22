"""Report optional Flax NNX readiness for Aion diagnostics."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "FLAX_DOCUMENTATION_URL",
    "FLAX_MARKDOWN_FILE",
    "FLAX_REPORT_FILE",
    "FlaxConcept",
    "FlaxReadinessReport",
    "FlaxRuntimeInfo",
    "build_flax_readiness_report",
    "flax_markdown_path",
    "flax_report_path",
    "flax_runtime_info",
    "format_flax_runtime_summary",
    "render_flax_readiness_report_markdown",
    "write_flax_readiness_report",
]

FLAX_DOCUMENTATION_URL = "https://flax.readthedocs.io/en/latest/"
FLAX_REPORT_FILE = "flax_readiness_report.json"
FLAX_MARKDOWN_FILE = "flax_readiness_report.md"
_SOURCE_TOPICS = (
    "JAX neural networks",
    "Flax NNX",
    "regular Python objects",
    "Python reference semantics",
    "inspect/debug/analyze neural networks",
    "fine-grained model state via filters",
    "Functional API for regular JAX code",
    "Rngs and eager initialization",
    "nnx.Optimizer with Optax",
    "nnx.jit and automatic state propagation",
    "nnx.value_and_grad",
    "checkpointing",
    "Linen to NNX migration",
)


@dataclass(frozen=True, slots=True)
class FlaxRuntimeInfo:
    """Describe the locally importable Flax NNX runtime."""

    is_installed: bool
    flax_version: str | None
    has_nnx: bool
    jax_version: str | None
    optax_version: str | None
    orbax_checkpoint_version: str | None
    import_path: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Flax runtime description."""

        return {
            "is_installed": self.is_installed,
            "flax_version": self.flax_version,
            "has_nnx": self.has_nnx,
            "jax_version": self.jax_version,
            "optax_version": self.optax_version,
            "orbax_checkpoint_version": self.orbax_checkpoint_version,
            "import_path": self.import_path,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class FlaxConcept:
    """Map one Flax documentation concept to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible concept mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class FlaxReadinessReport:
    """Represent the Flax source-derived readiness view for Aion."""

    runtime: FlaxRuntimeInfo
    source_url: str
    source_topics: tuple[str, ...]
    concepts: tuple[FlaxConcept, ...]
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Flax readiness report."""

        return {
            "format": "aion-flax-readiness-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "concepts": [concept.to_dict() for concept in self.concepts],
            "aion_position": self.aion_position,
        }


def flax_runtime_info(
    flax_module: object | None = None,
    nnx_module: object | None = None,
) -> FlaxRuntimeInfo:
    """Return local Flax and NNX availability without requiring Flax."""

    flax_version = _distribution_version("flax")
    jax_version = _distribution_version("jax")
    optax_version = _distribution_version("optax")
    orbax_version = _distribution_version("orbax-checkpoint")
    module = flax_module

    if module is None:
        if importlib.util.find_spec("flax") is None:
            return FlaxRuntimeInfo(
                is_installed=False,
                flax_version=flax_version,
                has_nnx=False,
                jax_version=jax_version,
                optax_version=optax_version,
                orbax_checkpoint_version=orbax_version,
                import_path=None,
            )
        try:
            module = importlib.import_module("flax")
        except Exception as exc:  # pragma: no cover - depends on local optional runtime.
            return FlaxRuntimeInfo(
                is_installed=False,
                flax_version=flax_version,
                has_nnx=False,
                jax_version=jax_version,
                optax_version=optax_version,
                orbax_checkpoint_version=orbax_version,
                import_path=None,
                error=f"{type(exc).__name__}: {exc}",
            )

    has_nnx = _has_nnx(module, nnx_module)
    return FlaxRuntimeInfo(
        is_installed=True,
        flax_version=flax_version or _module_version(module),
        has_nnx=has_nnx,
        jax_version=jax_version,
        optax_version=optax_version,
        orbax_checkpoint_version=orbax_version,
        import_path=_module_path(module),
    )


def build_flax_readiness_report(
    runtime: FlaxRuntimeInfo | None = None,
) -> FlaxReadinessReport:
    """Build a source-derived Flax NNX readiness report for Aion."""

    concepts = (
        FlaxConcept(
            name="nnx.Module",
            source_topic="regular Python objects",
            aion_use="Referenz fuer einen spaeteren JAX-Modellgraph mit Python-Objektsemantik.",
        ),
        FlaxConcept(
            name="Filter/state",
            source_topic="fine-grained model state via filters",
            aion_use=(
                "Vorlage fuer explizite Trennung von Parametern, Buffern und Trainingszustand."
            ),
        ),
        FlaxConcept(
            name="Functional API",
            source_topic="Functional API for regular JAX code",
            aion_use=(
                "Bruecke zwischen objektorientierter Modellstruktur und transformierbarem JAX-Code."
            ),
        ),
        FlaxConcept(
            name="nnx.Rngs",
            source_topic="Rngs and eager initialization",
            aion_use=(
                "Expliziter Zufallszustand fuer reproduzierbare Initialisierung und Dropout-Pfade."
            ),
        ),
        FlaxConcept(
            name="nnx.Optimizer",
            source_topic="nnx.Optimizer with Optax",
            aion_use="Optax-basierter Optimizer-Vertrag fuer einen spaeteren Flax-Trainingspfad.",
        ),
        FlaxConcept(
            name="nnx.jit",
            source_topic="nnx.jit and automatic state propagation",
            aion_use="Kompilierter Trainingsschritt mit bewusstem State-Propagation-Vertrag.",
        ),
        FlaxConcept(
            name="value_and_grad",
            source_topic="nnx.value_and_grad",
            aion_use="Autodiff-Trainingsschritt fuer kontrollierte JAX/Flax-Experimente.",
        ),
        FlaxConcept(
            name="Linen bridge",
            source_topic="Linen to NNX migration",
            aion_use=(
                "Migrationshinweis: Linen bleibt moeglich, neue Aion-Forschung "
                "sollte NNX bevorzugen."
            ),
        ),
    )
    return FlaxReadinessReport(
        runtime=runtime or flax_runtime_info(),
        source_url=FLAX_DOCUMENTATION_URL,
        source_topics=_SOURCE_TOPICS,
        concepts=concepts,
        aion_position=(
            "PyTorch bleibt der aktive Trainingspfad. Flax NNX wird als optionaler "
            "Readiness- und Architekturvertrag fuer einen spaeteren JAX/Flax-Pfad "
            "sichtbar gemacht, statt das bestehende Training ungetestet umzubauen."
        ),
    )


def format_flax_runtime_summary(report: FlaxReadinessReport | None = None) -> str:
    """Format Flax NNX readiness for doctor output and the GUI hardware panel."""

    current = report or build_flax_readiness_report()
    runtime = current.runtime
    lines = [
        "Flax NNX Runtime:",
        f"Quelle: {current.source_url}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
        f"NNX verfuegbar: {'ja' if runtime.has_nnx else 'nein'}",
    ]
    if runtime.flax_version is not None:
        lines.append(f"flax: {runtime.flax_version}")
    if runtime.jax_version is not None:
        lines.append(f"jax: {runtime.jax_version}")
    if runtime.optax_version is not None:
        lines.append(f"optax: {runtime.optax_version}")
    if runtime.orbax_checkpoint_version is not None:
        lines.append(f"orbax-checkpoint: {runtime.orbax_checkpoint_version}")
    if runtime.import_path is not None:
        lines.append(f"Import-Pfad: {runtime.import_path}")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Konzepte: " + "; ".join(concept.name for concept in current.concepts),
            "Aion-Report: aion flax-report --output-dir reports/flax",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append("Install-Hinweis: pip install flax")
    elif not runtime.has_nnx:
        lines.append("Hinweis: Flax ist installiert, aber `flax.nnx` wurde nicht gefunden.")
    return "\n".join(lines)


def flax_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a Flax readiness report."""

    return output_dir / FLAX_REPORT_FILE


def flax_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a Flax readiness report."""

    return output_dir / FLAX_MARKDOWN_FILE


def write_flax_readiness_report(
    report: FlaxReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a Flax readiness report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or flax_report_path(output_dir)
    markdown_path = markdown_output or flax_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_flax_readiness_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_flax_readiness_report_markdown(report: FlaxReadinessReport) -> str:
    """Render a compact Markdown report for Aion's Flax NNX readiness."""

    runtime = report.runtime
    lines = [
        "# Flax NNX Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- NNX available: {'yes' if runtime.has_nnx else 'no'}",
        f"- Flax: {runtime.flax_version or 'missing'}",
        f"- JAX: {runtime.jax_version or 'missing'}",
        f"- Optax: {runtime.optax_version or 'missing'}",
        f"- Orbax checkpoint: {runtime.orbax_checkpoint_version or 'missing'}",
        "",
        "## Source Topics",
        "",
    ]
    lines.extend(f"- {topic}" for topic in report.source_topics)
    lines.extend(
        [
            "",
            "## Concepts",
            "",
            "| Name | Source topic | Aion use |",
            "| --- | --- | --- |",
        ]
    )
    for concept in report.concepts:
        lines.append(f"| {concept.name} | {concept.source_topic} | {concept.aion_use} |")
    lines.extend(["", "## Aion Position", "", report.aion_position, ""])
    if runtime.error is not None:
        lines.extend(["## Runtime Error", "", runtime.error, ""])
    return "\n".join(lines)


def _distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def _module_version(module: object) -> str | None:
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def _module_path(module: object) -> str | None:
    path = getattr(module, "__file__", None)
    return str(path) if path is not None else None


def _has_nnx(module: object, nnx_module: object | None) -> bool:
    if nnx_module is not None or hasattr(module, "nnx"):
        return True
    try:
        importlib.import_module("flax.nnx")
    except Exception:
        return False
    return True
