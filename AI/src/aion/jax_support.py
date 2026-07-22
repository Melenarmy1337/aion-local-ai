"""Report optional JAX runtime readiness for Aion diagnostics."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import SupportsIndex, SupportsInt, cast

__all__ = [
    "JAX_DOCUMENTATION_URL",
    "JAX_MARKDOWN_FILE",
    "JAX_REPORT_FILE",
    "JaxReadinessReport",
    "JaxRuntimeInfo",
    "JaxTransformation",
    "build_jax_readiness_report",
    "format_jax_runtime_summary",
    "jax_markdown_path",
    "jax_report_path",
    "jax_runtime_info",
    "render_jax_readiness_report_markdown",
    "write_jax_readiness_report",
]

JAX_DOCUMENTATION_URL = "https://docs.jax.dev/en/latest/"
JAX_REPORT_FILE = "jax_readiness_report.json"
JAX_MARKDOWN_FILE = "jax_readiness_report.md"
_SOURCE_TOPICS = (
    "accelerator-oriented array computation",
    "NumPy-style API",
    "jit compilation",
    "batching with vmap",
    "automatic differentiation",
    "parallelization",
    "CPU/GPU/TPU backends",
    "pytrees",
    "pseudorandom numbers",
    "checkpointing/remat",
    "debugging and benchmarking",
    "ecosystem: Flax/Optax/Orbax/MaxText",
)


@dataclass(frozen=True, slots=True)
class JaxRuntimeInfo:
    """Describe the locally importable JAX runtime and accelerator view."""

    is_installed: bool
    jax_version: str | None
    jaxlib_version: str | None
    default_backend: str | None
    devices: tuple[str, ...]
    local_device_count: int | None
    process_count: int | None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible runtime description."""

        return {
            "is_installed": self.is_installed,
            "jax_version": self.jax_version,
            "jaxlib_version": self.jaxlib_version,
            "default_backend": self.default_backend,
            "devices": list(self.devices),
            "local_device_count": self.local_device_count,
            "process_count": self.process_count,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class JaxTransformation:
    """Map one JAX documentation topic to an Aion engineering use."""

    name: str
    source_topic: str
    aion_use: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible transformation mapping."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_use": self.aion_use,
        }


@dataclass(frozen=True, slots=True)
class JaxReadinessReport:
    """Represent the JAX source-derived readiness view for Aion."""

    runtime: JaxRuntimeInfo
    source_url: str
    source_topics: tuple[str, ...]
    transformations: tuple[JaxTransformation, ...]
    aion_position: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible JAX readiness report."""

        return {
            "format": "aion-jax-readiness-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "source_topics": list(self.source_topics),
            "runtime": self.runtime.to_dict(),
            "transformations": [
                transformation.to_dict() for transformation in self.transformations
            ],
            "aion_position": self.aion_position,
        }


def jax_runtime_info(jax_module: object | None = None) -> JaxRuntimeInfo:
    """Return local JAX installation and device information without requiring JAX."""

    jax_version = _distribution_version("jax")
    jaxlib_version = _distribution_version("jaxlib")
    module = jax_module
    if module is None:
        if importlib.util.find_spec("jax") is None:
            return JaxRuntimeInfo(
                is_installed=False,
                jax_version=jax_version,
                jaxlib_version=jaxlib_version,
                default_backend=None,
                devices=(),
                local_device_count=None,
                process_count=None,
            )
        try:
            module = importlib.import_module("jax")
        except Exception as exc:  # pragma: no cover - depends on local optional runtime.
            return JaxRuntimeInfo(
                is_installed=False,
                jax_version=jax_version,
                jaxlib_version=jaxlib_version,
                default_backend=None,
                devices=(),
                local_device_count=None,
                process_count=None,
                error=f"{type(exc).__name__}: {exc}",
            )

    try:
        backend = _call_text(module, "default_backend")
        devices = _call_devices(module)
        local_device_count = _call_int(module, "local_device_count")
        process_count = _call_int(module, "process_count")
    except Exception as exc:  # pragma: no cover - defensive around optional runtime internals.
        return JaxRuntimeInfo(
            is_installed=True,
            jax_version=jax_version or _module_version(module),
            jaxlib_version=jaxlib_version,
            default_backend=None,
            devices=(),
            local_device_count=None,
            process_count=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    return JaxRuntimeInfo(
        is_installed=True,
        jax_version=jax_version or _module_version(module),
        jaxlib_version=jaxlib_version,
        default_backend=backend,
        devices=devices,
        local_device_count=local_device_count,
        process_count=process_count,
    )


def build_jax_readiness_report(
    runtime: JaxRuntimeInfo | None = None,
) -> JaxReadinessReport:
    """Build a source-derived JAX readiness report for Aion."""

    transformations = (
        JaxTransformation(
            name="jit",
            source_topic="jit compilation",
            aion_use=(
                "Kandidat fuer kompilierbare numerische Hotpaths, sobald ein JAX-Backend "
                "explizit eingefuehrt wird."
            ),
        ),
        JaxTransformation(
            name="vmap",
            source_topic="batching with vmap",
            aion_use="Konzeptuelle Vorlage fuer Batch-Transformationen ohne manuelle Schleifen.",
        ),
        JaxTransformation(
            name="grad",
            source_topic="automatic differentiation",
            aion_use="Referenzpunkt fuer differenzierbare Experimente und Gradientenpruefungen.",
        ),
        JaxTransformation(
            name="pmap/sharding",
            source_topic="parallelization",
            aion_use="Forschungsanker fuer spaetere Multi-Device- oder Multi-Host-Pfade.",
        ),
        JaxTransformation(
            name="pytrees",
            source_topic="pytrees",
            aion_use="Strukturidee fuer verschachtelte Parameter- und Zustandsbaeume.",
        ),
        JaxTransformation(
            name="checkpoint/remat",
            source_topic="checkpointing/remat",
            aion_use="Speicherstrategie fuer VRAM-sparende Aktivierungs-Neuberechnung.",
        ),
    )
    return JaxReadinessReport(
        runtime=runtime or jax_runtime_info(),
        source_url=JAX_DOCUMENTATION_URL,
        source_topics=_SOURCE_TOPICS,
        transformations=transformations,
        aion_position=(
            "PyTorch bleibt der aktive Trainingspfad. JAX wird als optionaler, "
            "quellenbasierter Readiness- und Forschungsbericht sichtbar gemacht, "
            "damit ein spaeterer Backend-Wechsel bewusst getestet wird."
        ),
    )


def format_jax_runtime_summary(report: JaxReadinessReport | None = None) -> str:
    """Format JAX readiness for doctor output and the GUI hardware panel."""

    current = report or build_jax_readiness_report()
    runtime = current.runtime
    lines = [
        "JAX Runtime:",
        f"Quelle: {current.source_url}",
        f"Installiert: {'ja' if runtime.is_installed else 'nein'}",
    ]
    if runtime.jax_version is not None:
        lines.append(f"jax: {runtime.jax_version}")
    if runtime.jaxlib_version is not None:
        lines.append(f"jaxlib: {runtime.jaxlib_version}")
    if runtime.default_backend is not None:
        lines.append(f"Default-Backend: {runtime.default_backend}")
    if runtime.devices:
        lines.append("Devices: " + "; ".join(runtime.devices))
    if runtime.local_device_count is not None:
        lines.append(f"Lokale Devices: {runtime.local_device_count}")
    if runtime.process_count is not None:
        lines.append(f"Prozesse: {runtime.process_count}")
    if runtime.error is not None:
        lines.append(f"Runtime-Fehler: {runtime.error}")
    lines.extend(
        [
            "Quellenthemen: " + "; ".join(current.source_topics),
            "Transformationen: " + "; ".join(item.name for item in current.transformations),
            "Aion-Report: aion jax-report --output-dir reports/jax",
            "Aion-Status: " + current.aion_position,
        ]
    )
    if not runtime.is_installed:
        lines.append(
            "Install-Hinweis: JAX-Installation backend-spezifisch nach CPU/GPU/TPU-Ziel "
            "aus der offiziellen Dokumentation waehlen."
        )
    return "\n".join(lines)


def jax_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a JAX readiness report."""

    return output_dir / JAX_REPORT_FILE


def jax_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a JAX readiness report."""

    return output_dir / JAX_MARKDOWN_FILE


def write_jax_readiness_report(
    report: JaxReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a JAX readiness report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or jax_report_path(output_dir)
    markdown_path = markdown_output or jax_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_jax_readiness_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_jax_readiness_report_markdown(report: JaxReadinessReport) -> str:
    """Render a compact Markdown report for Aion's JAX readiness."""

    runtime = report.runtime
    lines = [
        "# JAX Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Installed: {'yes' if runtime.is_installed else 'no'}",
        f"- JAX: {runtime.jax_version or 'missing'}",
        f"- jaxlib: {runtime.jaxlib_version or 'missing'}",
        f"- Default backend: {runtime.default_backend or 'unknown'}",
        (
            "- Local devices: "
            f"{runtime.local_device_count if runtime.local_device_count is not None else 'unknown'}"
        ),
        (
            "- Process count: "
            f"{runtime.process_count if runtime.process_count is not None else 'unknown'}"
        ),
        "",
        "## Source Topics",
        "",
    ]
    lines.extend(f"- {topic}" for topic in report.source_topics)
    lines.extend(
        [
            "",
            "## Transformations",
            "",
            "| Name | Source topic | Aion use |",
            "| --- | --- | --- |",
        ]
    )
    for transformation in report.transformations:
        lines.append(
            f"| {transformation.name} | {transformation.source_topic} | {transformation.aion_use} |"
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


def _module_version(module: object) -> str | None:
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def _call_text(module: object, name: str) -> str | None:
    value = _call(module, name)
    return str(value) if value is not None else None


def _call_int(module: object, name: str) -> int | None:
    value = _call(module, name)
    if value is None:
        return None
    numeric_value = cast(SupportsInt | SupportsIndex | str | bytes | bytearray, value)
    return int(numeric_value)


def _call_devices(module: object) -> tuple[str, ...]:
    value = _call(module, "devices")
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(device) for device in cast(Iterable[object], value))


def _call(module: object, name: str) -> object | None:
    candidate = getattr(module, name, None)
    if not callable(candidate):
        return None
    function = cast(Callable[[], object], candidate)
    return function()
