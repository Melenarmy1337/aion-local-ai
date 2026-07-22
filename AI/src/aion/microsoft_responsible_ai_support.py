"""Report Microsoft Responsible AI readiness for Aion diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "MICROSOFT_RESPONSIBLE_AI_MARKDOWN_FILE",
    "MICROSOFT_RESPONSIBLE_AI_PRINCIPLES_URL",
    "MICROSOFT_RESPONSIBLE_AI_REPORT_FILE",
    "MICROSOFT_RESPONSIBLE_AI_SOURCE_URL",
    "MICROSOFT_RESPONSIBLE_AI_TOOLS_URL",
    "MICROSOFT_RESPONSIBLE_AI_TRANSPARENCY_REPORT_URL",
    "MicrosoftResponsibleAIPractice",
    "MicrosoftResponsibleAIReadinessReport",
    "MicrosoftResponsibleAIValue",
    "build_microsoft_responsible_ai_report",
    "format_microsoft_responsible_ai_summary",
    "microsoft_responsible_ai_markdown_path",
    "microsoft_responsible_ai_report_path",
    "render_microsoft_responsible_ai_report_markdown",
    "write_microsoft_responsible_ai_report",
]

MICROSOFT_RESPONSIBLE_AI_SOURCE_URL = "https://www.microsoft.com/en-us/ai/responsible-ai"
MICROSOFT_RESPONSIBLE_AI_PRINCIPLES_URL = (
    "https://www.microsoft.com/en-us/ai/principles-and-approach"
)
MICROSOFT_RESPONSIBLE_AI_TOOLS_URL = "https://www.microsoft.com/en-us/ai/tools-practices"
MICROSOFT_RESPONSIBLE_AI_TRANSPARENCY_REPORT_URL = (
    "https://go.microsoft.com/fwlink/?linkid=2325224&clcid=0x409&culture=en-us&country=us"
)
MICROSOFT_RESPONSIBLE_AI_REPORT_FILE = "microsoft_responsible_ai_report.json"
MICROSOFT_RESPONSIBLE_AI_MARKDOWN_FILE = "microsoft_responsible_ai_report.md"

_SOURCE_TOPICS = (
    "responsible AI at Microsoft",
    "tools practices and policies to uphold responsible AI principles",
    "responsibly designing building and releasing AI technologies",
    "keeping humans at the center",
    "six core values",
    "Fairness",
    "Reliability and safety",
    "Privacy and security",
    "Transparency",
    "Accountability",
    "Inclusiveness",
    "2025 Responsible AI Transparency Report",
    "red teaming generative AI products",
    "responsible innovation with tools in Azure AI",
    "Microsoft privacy commitments to AI",
    "Customer Copyright Commitment",
    "safe secure and trustworthy AI",
    "open-source tools for responsible AI",
    "human-AI interaction",
    "Responsible AI Dashboard",
    "Frontier Governance Framework",
    "global governance of AI",
)


@dataclass(frozen=True, slots=True)
class MicrosoftResponsibleAIValue:
    """Map one Microsoft Responsible AI value to an Aion control."""

    name: str
    source_signal: str
    aion_control: str
    status: str
    artifact: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Microsoft Responsible AI value mapping."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_control": self.aion_control,
            "status": self.status,
            "artifact": self.artifact,
        }


@dataclass(frozen=True, slots=True)
class MicrosoftResponsibleAIPractice:
    """Map one Microsoft Responsible AI practice signal to an Aion gate."""

    name: str
    source_signal: str
    aion_gate: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Microsoft Responsible AI practice mapping."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_gate": self.aion_gate,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class MicrosoftResponsibleAIReadinessReport:
    """Represent Microsoft Responsible AI source-derived readiness for Aion."""

    source_url: str
    principles_url: str
    tools_url: str
    transparency_report_url: str
    source_topics: tuple[str, ...]
    values: tuple[MicrosoftResponsibleAIValue, ...]
    practices: tuple[MicrosoftResponsibleAIPractice, ...]
    aion_position: str

    @property
    def implemented_values(self) -> int:
        """Return how many Microsoft values are already backed by Aion controls."""

        return sum(value.status == "implemented" for value in self.values)

    @property
    def implemented_practices(self) -> int:
        """Return how many practice gates are already backed by Aion mechanisms."""

        return sum(practice.status == "implemented" for practice in self.practices)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Microsoft Responsible AI readiness report."""

        return {
            "format": "aion-microsoft-responsible-ai-report",
            "schema_version": 1,
            "source_url": self.source_url,
            "principles_url": self.principles_url,
            "tools_url": self.tools_url,
            "transparency_report_url": self.transparency_report_url,
            "source_topics": list(self.source_topics),
            "implemented_values": self.implemented_values,
            "total_values": len(self.values),
            "implemented_practices": self.implemented_practices,
            "total_practices": len(self.practices),
            "values": [value.to_dict() for value in self.values],
            "practices": [practice.to_dict() for practice in self.practices],
            "aion_position": self.aion_position,
        }


def build_microsoft_responsible_ai_report() -> MicrosoftResponsibleAIReadinessReport:
    """Build a source-derived Microsoft Responsible AI readiness report for Aion."""

    values = (
        MicrosoftResponsibleAIValue(
            name="Fairness",
            source_signal="Fairness is one of Microsoft's six core Responsible AI values.",
            aion_control=(
                "Source preparation records protected-attribute, decision and stereotype "
                "signals for human review instead of silently training biased examples."
            ),
            status="implemented",
            artifact="prepare-training-sources fairness_signal_count/fairness_terms",
        ),
        MicrosoftResponsibleAIValue(
            name="Reliability and safety",
            source_signal="Reliability and safety is one of the six core values.",
            aion_control=(
                "Strict grounding, JSON unknown results, tests, doctor checks and report "
                "exports prefer 'I do not know' over unsupported claims."
            ),
            status="implemented",
            artifact="aion generate --strict-grounding --json-output; aion doctor",
        ),
        MicrosoftResponsibleAIValue(
            name="Privacy and security",
            source_signal="Privacy and security is one of the six core values.",
            aion_control=(
                "Activity logging redacts secret-like command arguments and API keys are "
                "generated without being mirrored into logs."
            ),
            status="implemented",
            artifact="activity_log.redact_command_arguments; secrets_support",
        ),
        MicrosoftResponsibleAIValue(
            name="Transparency",
            source_signal=(
                "The source points to a 2025 Responsible AI Transparency Report and "
                "policies, research and engineering updates."
            ),
            aion_control=(
                "Aion writes source-derived JSON/Markdown readiness reports and keeps "
                "source decisions in QUELLEN_* documentation."
            ),
            status="implemented",
            artifact="microsoft_responsible_ai_report.json/md; QUELLEN_ERKENNTNISSE.md",
        ),
        MicrosoftResponsibleAIValue(
            name="Accountability",
            source_signal="Accountability is one of the six core values.",
            aion_control=(
                "High-risk legal, medical, employment or sentencing decisions are a "
                "review contract, not an autonomous model verdict."
            ),
            status="implemented",
            artifact="doctor/readiness reports; future risk register",
        ),
        MicrosoftResponsibleAIValue(
            name="Inclusiveness",
            source_signal="Inclusiveness is one of the six core values.",
            aion_control=(
                "The GUI and reports expose the contract, but accessibility, multilingual "
                "evaluation and inclusive UX checks still need explicit test coverage."
            ),
            status="planned",
            artifact="future accessibility and multilingual evaluation report",
        ),
    )
    practices = (
        MicrosoftResponsibleAIPractice(
            name="Transparency report",
            source_signal="2025 Responsible AI Transparency Report",
            aion_gate=(
                "Aion exports a local transparency report for source-derived values, "
                "implemented controls and missing gates."
            ),
            status="implemented",
        ),
        MicrosoftResponsibleAIPractice(
            name="Red team learnings",
            source_signal="red teaming 100 generative AI products",
            aion_gate=(
                "Add adversarial, bias, privacy and hallucination suites before any "
                "agent/tool system can be called production-ready."
            ),
            status="planned",
        ),
        MicrosoftResponsibleAIPractice(
            name="Azure AI trustworthy app capabilities",
            source_signal="security, safety and privacy of AI systems",
            aion_gate=(
                "Keep runtime doctor checks, secret redaction, dependency audit and "
                "grounding reports as local equivalents before external integrations."
            ),
            status="implemented",
        ),
        MicrosoftResponsibleAIPractice(
            name="Responsible AI Dashboard",
            source_signal="customized end-to-end responsible AI experience",
            aion_gate=(
                "Expose fairness, hallucination, source coverage and red-team metrics as "
                "GUI panels after the metrics exist in machine-readable reports."
            ),
            status="planned",
        ),
        MicrosoftResponsibleAIPractice(
            name="Human-AI interaction",
            source_signal="best practices for human-AI interaction",
            aion_gate=(
                "Require visible uncertainty, citations, editable prompts and human "
                "confirmation for irreversible or high-impact actions."
            ),
            status="planned",
        ),
        MicrosoftResponsibleAIPractice(
            name="Frontier governance",
            source_signal="Frontier Governance Framework manage risks from advanced AI models",
            aion_gate=(
                "Track frontier-risk controls separately from ordinary model quality "
                "checks before scaling context, tools, autonomy or multimodality."
            ),
            status="planned",
        ),
        MicrosoftResponsibleAIPractice(
            name="Privacy commitments",
            source_signal="Microsoft privacy commitments to AI",
            aion_gate=(
                "Do not train or log secrets by accident; provenance and consent metadata "
                "belong in dataset preparation reports."
            ),
            status="partly-implemented",
        ),
        MicrosoftResponsibleAIPractice(
            name="Customer copyright commitment",
            source_signal="Customer Copyright Commitment",
            aion_gate=(
                "Add dataset license, citation and opt-out provenance checks before "
                "claiming clean commercial training data."
            ),
            status="planned",
        ),
        MicrosoftResponsibleAIPractice(
            name="Open-source responsible AI tools",
            source_signal="open-source tools for responsible AI from Microsoft",
            aion_gate=(
                "Prefer inspectable local reports and tests over opaque external policy "
                "decisions; document any imported tool and its limits."
            ),
            status="implemented",
        ),
        MicrosoftResponsibleAIPractice(
            name="Global governance",
            source_signal="global governance of AI",
            aion_gate=(
                "Keep law, human-rights and deployment decisions outside autonomous model "
                "generation and route them through human review."
            ),
            status="planned",
        ),
    )
    return MicrosoftResponsibleAIReadinessReport(
        source_url=MICROSOFT_RESPONSIBLE_AI_SOURCE_URL,
        principles_url=MICROSOFT_RESPONSIBLE_AI_PRINCIPLES_URL,
        tools_url=MICROSOFT_RESPONSIBLE_AI_TOOLS_URL,
        transparency_report_url=MICROSOFT_RESPONSIBLE_AI_TRANSPARENCY_REPORT_URL,
        source_topics=_SOURCE_TOPICS,
        values=values,
        practices=practices,
        aion_position=(
            "Aion remains a local open research model path that should answer directly "
            "when a request is lawful, grounded and within its evidence. The Microsoft "
            "source is implemented as a non-bias and reliability contract: no blind "
            "training of discriminatory signals, no invented grounded answers, no "
            "secret leakage and no autonomous high-risk decisions."
        ),
    )


def format_microsoft_responsible_ai_summary(
    report: MicrosoftResponsibleAIReadinessReport | None = None,
) -> str:
    """Format Microsoft Responsible AI readiness for doctor output and the GUI panel."""

    current = report or build_microsoft_responsible_ai_report()
    missing_values = [value.name for value in current.values if value.status != "implemented"]
    planned_practices = [
        practice.name for practice in current.practices if practice.status != "implemented"
    ]
    lines = [
        "Microsoft Responsible AI:",
        f"Quelle: {current.source_url}",
        f"Principles: {current.principles_url}",
        f"Tools: {current.tools_url}",
        f"Transparency Report: {current.transparency_report_url}",
        f"Werte-Readiness: {current.implemented_values}/{len(current.values)}",
        f"Practice-Gates: {current.implemented_practices}/{len(current.practices)}",
        "Quellenthemen: " + "; ".join(current.source_topics),
        "Werte: " + "; ".join(value.name for value in current.values),
        "Practices: " + "; ".join(practice.name for practice in current.practices),
        "Aion-Report: aion microsoft-responsible-ai-report "
        "--output-dir reports/microsoft-responsible-ai",
        "Aion-Status: " + current.aion_position,
    ]
    if missing_values:
        lines.append("Werte noch offen: " + "; ".join(missing_values))
    if planned_practices:
        lines.append("Practice-Gates noch offen: " + "; ".join(planned_practices))
    return "\n".join(lines)


def microsoft_responsible_ai_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a Microsoft Responsible AI report."""

    return output_dir / MICROSOFT_RESPONSIBLE_AI_REPORT_FILE


def microsoft_responsible_ai_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a Microsoft Responsible AI report."""

    return output_dir / MICROSOFT_RESPONSIBLE_AI_MARKDOWN_FILE


def write_microsoft_responsible_ai_report(
    report: MicrosoftResponsibleAIReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a Microsoft Responsible AI report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or microsoft_responsible_ai_report_path(output_dir)
    markdown_path = markdown_output or microsoft_responsible_ai_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_microsoft_responsible_ai_report_markdown(report),
        encoding="utf-8",
    )
    return json_path, markdown_path


def render_microsoft_responsible_ai_report_markdown(
    report: MicrosoftResponsibleAIReadinessReport,
) -> str:
    """Render a compact Markdown report for Microsoft Responsible AI readiness."""

    lines = [
        "# Microsoft Responsible AI Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Principles: {report.principles_url}",
        f"- Tools: {report.tools_url}",
        f"- Transparency report: {report.transparency_report_url}",
        f"- Values readiness: {report.implemented_values}/{len(report.values)}",
        f"- Practice gates: {report.implemented_practices}/{len(report.practices)}",
        "",
        "## Source Topics",
        "",
    ]
    lines.extend(f"- {topic}" for topic in report.source_topics)
    lines.extend(
        [
            "",
            "## Values",
            "",
            "| Name | Source signal | Aion control | Status | Artifact |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for value in report.values:
        lines.append(
            "| "
            f"{value.name} | {value.source_signal} | {value.aion_control} | "
            f"{value.status} | {value.artifact} |"
        )
    lines.extend(
        [
            "",
            "## Practices",
            "",
            "| Name | Source signal | Aion gate | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for practice in report.practices:
        lines.append(
            "| "
            f"{practice.name} | {practice.source_signal} | {practice.aion_gate} | "
            f"{practice.status} |"
        )
    lines.extend(["", "## Aion Position", "", report.aion_position, ""])
    return "\n".join(lines)
