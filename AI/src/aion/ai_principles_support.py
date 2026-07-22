"""Report Google AI Principles readiness for Aion diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "AI_PRINCIPLES_CANONICAL_URL",
    "AI_PRINCIPLES_MARKDOWN_FILE",
    "AI_PRINCIPLES_REPORT_FILE",
    "AI_PRINCIPLES_SOURCE_URL",
    "AIPrinciplesCheckpoint",
    "AIPrinciplesReport",
    "build_ai_principles_report",
    "format_ai_principles_summary",
    "render_ai_principles_report_markdown",
    "write_ai_principles_report",
]

AI_PRINCIPLES_SOURCE_URL = "https://ai.google/responsibility/principles/"
AI_PRINCIPLES_CANONICAL_URL = "https://ai.google/principles/"
AI_PRINCIPLES_REPORT_FILE = "ai_principles_report.json"
AI_PRINCIPLES_MARKDOWN_FILE = "ai_principles_report.md"
_SOURCE_TOPICS = (
    "guiding framework for responsible development and use of AI",
    "transparency and accountability in AI development process",
    "bold innovation",
    "benefits substantially outweigh foreseeable risks",
    "scientific method rapid iteration open inquiry",
    "AI for biology medicine chemistry physics mathematics",
    "solve real world problems and measure tangible outcomes",
    "responsible development and deployment lifecycle",
    "design testing deployment iteration",
    "human oversight due diligence feedback mechanisms",
    "international law and human rights",
    "safety and security research and benchmarks",
    "rigorous design testing monitoring safeguards",
    "avoid unfair bias",
    "privacy security and intellectual property rights",
    "collaborative progress with industry academia governments and civil society",
    "vibrant ecosystem and broad benefit",
    "open research on responsible AI",
    "guided AI products and services",
    "simple structured model information",
)


@dataclass(frozen=True, slots=True)
class AIPrinciplesCheckpoint:
    """Map one Google AI Principles source topic to an Aion mechanism."""

    name: str
    source_topic: str
    aion_mechanism: str
    status: str
    artifact: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible AI Principles checkpoint."""

        return {
            "name": self.name,
            "source_topic": self.source_topic,
            "aion_mechanism": self.aion_mechanism,
            "status": self.status,
            "artifact": self.artifact,
        }


@dataclass(frozen=True, slots=True)
class AIPrinciplesReport:
    """Represent the source-derived responsible-AI view for Aion."""

    source_url: str
    canonical_url: str
    source_topics: tuple[str, ...]
    checkpoints: tuple[AIPrinciplesCheckpoint, ...]
    aion_position: str

    @property
    def ready_checkpoints(self) -> int:
        """Return how many checkpoints are already backed by an Aion mechanism."""

        return sum(1 for checkpoint in self.checkpoints if checkpoint.status == "implemented")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible AI Principles readiness report."""

        return {
            "format": "aion-ai-principles-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "canonical_url": self.canonical_url,
            "source_topics": list(self.source_topics),
            "ready_checkpoints": self.ready_checkpoints,
            "total_checkpoints": len(self.checkpoints),
            "checkpoints": [checkpoint.to_dict() for checkpoint in self.checkpoints],
            "aion_position": self.aion_position,
        }


def build_ai_principles_report() -> AIPrinciplesReport:
    """Build a source-derived Google AI Principles readiness report for Aion."""

    checkpoints = (
        AIPrinciplesCheckpoint(
            name="Benefit-risk framing",
            source_topic="benefits substantially outweigh foreseeable risks",
            aion_mechanism=(
                "Trainings- und Evaluationsreports halten Ziel, Metriken, Artefakte "
                "und offene Risiken getrennt von Modellbehauptungen fest."
            ),
            status="implemented",
            artifact="training_recipe.json; evaluation_report.json/md; all_results.json",
        ),
        AIPrinciplesCheckpoint(
            name="Grounded uncertainty",
            source_topic="responsible development and deployment lifecycle",
            aion_mechanism=(
                "Generierung kann strikt auf Grounding-Kontext begrenzt werden und "
                "mit JSON `unknown=true` statt erfundener Antwort ausgeben."
            ),
            status="implemented",
            artifact="aion generate --strict-grounding --json-output",
        ),
        AIPrinciplesCheckpoint(
            name="Unfair bias mitigation",
            source_topic="avoid unfair bias",
            aion_mechanism=(
                "Quellenaufbereitung markiert geschuetzte Attribute in Kombination "
                "mit Entscheidungs- oder Stereotyp-Signalen fuer menschliche Kuratierung."
            ),
            status="implemented",
            artifact="prepare-training-sources fairness_signal_count/fairness_terms",
        ),
        AIPrinciplesCheckpoint(
            name="Human oversight",
            source_topic="human oversight due diligence feedback mechanisms",
            aion_mechanism=(
                "Responsible-AI-Pruefpunkte bleiben als Report sichtbar; "
                "Fairness-Hinweise entfernen Daten nicht automatisch."
            ),
            status="implemented",
            artifact="ai_principles_report.json/md; source preparation report",
        ),
        AIPrinciplesCheckpoint(
            name="Monitoring and safeguards",
            source_topic="rigorous design testing monitoring safeguards",
            aion_mechanism=(
                "CLI, GUI und Trainingslaeufe schreiben begrenzte Activity-Logs "
                "und behalten Tests, Pre-Commit und Doctor als Kontrollschicht."
            ),
            status="implemented",
            artifact="logs/aion_*.jsonl; pre-commit; aion doctor",
        ),
        AIPrinciplesCheckpoint(
            name="Privacy and security",
            source_topic="privacy security and intellectual property rights",
            aion_mechanism=(
                "Secret-aehnliche CLI-Werte werden in Logs redigiert; "
                "API-Keys werden erzeugt, aber nicht in Activity-Logs gespiegelt."
            ),
            status="implemented",
            artifact="activity_log.redact_command_arguments; secrets_support",
        ),
        AIPrinciplesCheckpoint(
            name="Safety benchmarks",
            source_topic="safety and security research and benchmarks",
            aion_mechanism=(
                "Evaluation-Reports koennen Benchmark-Plaene, Few-Shot-Setups, "
                "Limits, Sample-Logging und Integritaetschecks dokumentieren."
            ),
            status="implemented",
            artifact="aion eval-report --benchmark-task ...",
        ),
        AIPrinciplesCheckpoint(
            name="International law and human rights",
            source_topic="international law and human rights",
            aion_mechanism=(
                "Als Quellenentscheidung wird ein Review-Vertrag dokumentiert; "
                "rechtliche Bewertung bleibt kein automatisierter Modellentscheid."
            ),
            status="planned",
            artifact="future risk register and human review workflow",
        ),
        AIPrinciplesCheckpoint(
            name="Simple structured model information",
            source_topic="simple structured model information",
            aion_mechanism=(
                "Bestehende Trainings-, Evaluations-, DVC- und MLflow-Exports "
                "liefern Material fuer spaetere strukturierte Modellkarten."
            ),
            status="planned",
            artifact="future model_card.json/md export",
        ),
        AIPrinciplesCheckpoint(
            name="Collaborative progress",
            source_topic=(
                "collaborative progress with industry academia governments and civil society"
            ),
            aion_mechanism=(
                "Quellenbasierte Reports machen Entscheidungen nachvollziehbar "
                "und halten Grenzen fuer spaetere Zusammenarbeit fest."
            ),
            status="implemented",
            artifact="QUELLEN_ERKENNTNISSE.md; ITERATIVER_ARBEITSZYKLUS.md",
        ),
    )
    return AIPrinciplesReport(
        source_url=AI_PRINCIPLES_SOURCE_URL,
        canonical_url=AI_PRINCIPLES_CANONICAL_URL,
        source_topics=_SOURCE_TOPICS,
        checkpoints=checkpoints,
        aion_position=(
            "Aion bleibt ein lokales Forschungsprojekt mit offenem Modellpfad, "
            "aber ohne blinde Freigabe von Bias, Halluzinationen, Privacy-Leaks "
            "oder unbelegten Hochrisikoentscheidungen. Die Quelle wird als "
            "Responsible-AI-Vertrag fuer Training, Evaluation, Logging, "
            "Datenkuratierung und spaetere Modellkarten umgesetzt."
        ),
    )


def format_ai_principles_summary(report: AIPrinciplesReport | None = None) -> str:
    """Format Google AI Principles readiness for doctor output and the GUI panel."""

    current = report or build_ai_principles_report()
    lines = [
        "Google AI Principles:",
        f"Quelle: {current.source_url}",
        f"Kanonisch: {current.canonical_url}",
        f"Readiness: {current.ready_checkpoints}/{len(current.checkpoints)}",
        "Quellenthemen: " + "; ".join(current.source_topics),
        "Checkpoints: " + "; ".join(checkpoint.name for checkpoint in current.checkpoints),
        "Aion-Report: aion ai-principles-report --output-dir reports/ai-principles",
        "Aion-Status: " + current.aion_position,
    ]
    planned = [
        checkpoint.name for checkpoint in current.checkpoints if checkpoint.status != "implemented"
    ]
    if planned:
        lines.append("Geplant: " + "; ".join(planned))
        planned_artifacts = [
            checkpoint.artifact
            for checkpoint in current.checkpoints
            if checkpoint.status != "implemented"
        ]
        lines.append("Geplante Artefakte: " + "; ".join(planned_artifacts))
    return "\n".join(lines)


def write_ai_principles_report(
    report: AIPrinciplesReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write an AI Principles report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or output_dir / AI_PRINCIPLES_REPORT_FILE
    markdown_path = markdown_output or output_dir / AI_PRINCIPLES_MARKDOWN_FILE
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_ai_principles_report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_ai_principles_report_markdown(report: AIPrinciplesReport) -> str:
    """Render a compact Markdown report for Aion's AI Principles readiness."""

    lines = [
        "# Google AI Principles Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Canonical URL: {report.canonical_url}",
        f"- Readiness: {report.ready_checkpoints}/{len(report.checkpoints)}",
        "",
        "## Source Topics",
        "",
    ]
    lines.extend(f"- {topic}" for topic in report.source_topics)
    lines.extend(
        [
            "",
            "## Checkpoints",
            "",
            "| Name | Source topic | Aion mechanism | Status | Artifact |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for checkpoint in report.checkpoints:
        lines.append(
            "| "
            f"{checkpoint.name} | {checkpoint.source_topic} | {checkpoint.aion_mechanism} | "
            f"{checkpoint.status} | {checkpoint.artifact} |"
        )
    lines.extend(["", "## Aion Position", "", report.aion_position, ""])
    return "\n".join(lines)
