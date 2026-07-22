"""Report Meta Llama ecosystem readiness for Aion diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "META_LLAMA_COOKBOOK_URL",
    "META_LLAMA_MARKDOWN_FILE",
    "META_LLAMA_ORG_URL",
    "META_LLAMA_REPORT_FILE",
    "MetaLlamaCookbookRecipe",
    "MetaLlamaReadinessGate",
    "MetaLlamaReadinessReport",
    "MetaLlamaRepository",
    "build_meta_llama_readiness_report",
    "format_meta_llama_summary",
    "meta_llama_markdown_path",
    "meta_llama_report_path",
    "render_meta_llama_readiness_report_markdown",
    "write_meta_llama_readiness_report",
]

META_LLAMA_ORG_URL = "https://github.com/meta-llama"
META_LLAMA_COOKBOOK_URL = "https://github.com/meta-llama/llama-cookbook"
META_LLAMA_REPORT_FILE = "meta_llama_ecosystem_report.json"
META_LLAMA_MARKDOWN_FILE = "meta_llama_ecosystem_report.md"

_SOURCE_TOPICS = (
    "Meta Llama GitHub organization",
    "12 repositories available",
    "Inference code for Llama models",
    "official Meta Llama 3 GitHub site archive",
    "Llama Cookbook for inference fine-tuning and RAG",
    "CodeLlama inference archive",
    "utilities intended for use with Llama models",
    "LLM security tools",
    "official TypeScript library for the Llama API",
    "official Python library for the Llama API",
    "LLM prompt optimization",
    "functional tests and benchmarks for verifying Llama model providers",
    "high quality synthetic datasets",
    "ops files for llama-stack",
)


@dataclass(frozen=True, slots=True)
class MetaLlamaRepository:
    """Map one visible Meta Llama repository to an Aion engineering use."""

    name: str
    url: str
    description: str
    source_signal: str
    aion_use: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Meta Llama repository mapping."""

        return {
            "name": self.name,
            "url": self.url,
            "description": self.description,
            "source_signal": self.source_signal,
            "aion_use": self.aion_use,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class MetaLlamaReadinessGate:
    """Map one Meta Llama ecosystem signal to an Aion activation gate."""

    name: str
    source_signal: str
    aion_gate: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Meta Llama readiness gate."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_gate": self.aion_gate,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class MetaLlamaCookbookRecipe:
    """Map one visible Llama Cookbook recipe area to an Aion contract."""

    name: str
    source_signal: str
    aion_contract: str
    status: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-compatible Cookbook recipe mapping."""

        return {
            "name": self.name,
            "source_signal": self.source_signal,
            "aion_contract": self.aion_contract,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class MetaLlamaReadinessReport:
    """Represent source-derived Meta Llama ecosystem readiness for Aion."""

    source_url: str
    cookbook_source_url: str
    organization_description: str
    source_topics: tuple[str, ...]
    repositories: tuple[MetaLlamaRepository, ...]
    cookbook_recipes: tuple[MetaLlamaCookbookRecipe, ...]
    gates: tuple[MetaLlamaReadinessGate, ...]
    aion_position: str

    @property
    def implemented_gates(self) -> int:
        """Return how many Meta Llama gates are already backed by Aion mechanisms."""

        return sum(gate.status == "implemented" for gate in self.gates)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Meta Llama ecosystem readiness report."""

        return {
            "format": "aion-meta-llama-ecosystem-report",
            "schema_version": 2,
            "source_url": self.source_url,
            "cookbook_source_url": self.cookbook_source_url,
            "organization_description": self.organization_description,
            "source_topics": list(self.source_topics),
            "repository_count": len(self.repositories),
            "repositories": [repository.to_dict() for repository in self.repositories],
            "cookbook_recipe_count": len(self.cookbook_recipes),
            "cookbook_recipes": [recipe.to_dict() for recipe in self.cookbook_recipes],
            "implemented_gates": self.implemented_gates,
            "total_gates": len(self.gates),
            "gates": [gate.to_dict() for gate in self.gates],
            "aion_position": self.aion_position,
        }


def build_meta_llama_readiness_report() -> MetaLlamaReadinessReport:
    """Build a source-derived Meta Llama ecosystem readiness report for Aion."""

    repositories = (
        MetaLlamaRepository(
            name="llama",
            url="https://github.com/meta-llama/llama",
            description="Inference code for Llama models",
            source_signal="Inference code for Llama models",
            aion_use=(
                "Reference boundary for Llama-style inference code; Aion must keep "
                "checkpoint, tokenizer, license and hardware checks explicit before "
                "any Llama-compatible backend is enabled."
            ),
            status="reference",
        ),
        MetaLlamaRepository(
            name="llama3",
            url="https://github.com/meta-llama/llama3",
            description="The official Meta Llama 3 GitHub site",
            source_signal="Public archive for the official Meta Llama 3 GitHub site",
            aion_use=(
                "Versioned model-family reference only; archived repositories are not "
                "treated as active dependency sources."
            ),
            status="archived-reference",
        ),
        MetaLlamaRepository(
            name="llama-cookbook",
            url="https://github.com/meta-llama/llama-cookbook",
            description=(
                "Guide for building with Llama: inference, fine-tuning, RAG and "
                "end-to-end provider examples."
            ),
            source_signal="Getting started with Inference, Fine-Tuning, RAG",
            aion_use=(
                "Roadmap source for Aion recipes: inference examples, adapter tuning, "
                "RAG retrieval contracts and provider portability tests."
            ),
            status="reference",
        ),
        MetaLlamaRepository(
            name="codellama",
            url="https://github.com/meta-llama/codellama",
            description="Inference code for CodeLlama models",
            source_signal="Public archive with CodeLlama inference code",
            aion_use=(
                "Code-specialized inference reference; archived status keeps it a "
                "research comparison, not an active runtime dependency."
            ),
            status="archived-reference",
        ),
        MetaLlamaRepository(
            name="llama-models",
            url="https://github.com/meta-llama/llama-models",
            description="Utilities intended for use with Llama models.",
            source_signal="Utilities intended for use with Llama models",
            aion_use=(
                "Potential source for model metadata, config and tokenizer utility "
                "contracts; Aion must validate schema compatibility before reuse."
            ),
            status="reference",
        ),
        MetaLlamaRepository(
            name="PurpleLlama",
            url="https://github.com/meta-llama/PurpleLlama",
            description="Set of tools to assess and improve LLM security.",
            source_signal="tools to assess and improve LLM security",
            aion_use=(
                "Security and red-team benchmark anchor for prompt injection, unsafe "
                "tool use, cyber-abuse checks and model/provider hardening."
            ),
            status="required-before-agent-production",
        ),
        MetaLlamaRepository(
            name="llama-api-typescript",
            url="https://github.com/meta-llama/llama-api-typescript",
            description="The official Typescript library for the Llama API",
            source_signal="official TypeScript library for the Llama API",
            aion_use=(
                "Client boundary for UI/web integrations; Aion's Python core should not "
                "depend on a TypeScript client for local inference."
            ),
            status="reference",
        ),
        MetaLlamaRepository(
            name="llama-api-python",
            url="https://github.com/meta-llama/llama-api-python",
            description="The official Python library for the Llama API",
            source_signal="official Python library for the Llama API",
            aion_use=(
                "Cloud/API client boundary; use only behind explicit credentials, "
                "request logging, rate limits and privacy review."
            ),
            status="planned-gate",
        ),
        MetaLlamaRepository(
            name="prompt-ops",
            url="https://github.com/meta-llama/prompt-ops",
            description="An open-source tool for LLM prompt optimization.",
            source_signal="LLM prompt optimization",
            aion_use=(
                "Prompt experiments should be versioned, scored and regression-tested "
                "instead of hand-edited without evidence."
            ),
            status="planned-gate",
        ),
        MetaLlamaRepository(
            name="llama-verifications",
            url="https://github.com/meta-llama/llama-verifications",
            description="Functional tests and benchmarks for verifying Llama model providers.",
            source_signal="functional tests and benchmarks for verifying Llama model providers",
            aion_use=(
                "Provider/back-end acceptance tests must precede any claim that a local "
                "or remote Llama backend is compatible."
            ),
            status="planned-gate",
        ),
        MetaLlamaRepository(
            name="synthetic-data-kit",
            url="https://github.com/meta-llama/synthetic-data-kit",
            description="Tool for generating high quality Synthetic datasets",
            source_signal="high quality Synthetic datasets",
            aion_use=(
                "Synthetic data needs provenance, quality filters, deduplication and "
                "fairness review before it enters training."
            ),
            status="planned-gate",
        ),
        MetaLlamaRepository(
            name="llama-stack-ops",
            url="https://github.com/meta-llama/llama-stack-ops",
            description="Ops files for llama-stack",
            source_signal="Ops files for https://github.com/meta-llama/llama-stack",
            aion_use=(
                "Deployment and stack operations stay outside the training path until "
                "config, secrets, observability and rollback contracts exist."
            ),
            status="planned-gate",
        ),
    )
    cookbook_recipes = (
        MetaLlamaCookbookRecipe(
            name="Inference",
            source_signal="Getting Started includes inferencing references",
            aion_contract=(
                "Pin model, tokenizer, revision, device, precision and generation settings; "
                "record latency, memory and output-quality checks before reuse."
            ),
            status="planned-recipe-contract",
        ),
        MetaLlamaCookbookRecipe(
            name="Fine-tuning",
            source_signal="Getting Started and src include fine-tuning examples and FAQs",
            aion_contract=(
                "Map recipes only to explicit Aion configs with dataset provenance, trainable "
                "parameter counts, checkpoints, evaluation and reproducible resume behavior."
            ),
            status="partly-covered-by-aion-training-and-lora",
        ),
        MetaLlamaCookbookRecipe(
            name="RAG",
            source_signal="Getting Started is a reference for RAG examples",
            aion_contract=(
                "Preserve retrieved source windows, citations and unknown behavior; measure "
                "retrieval and answer quality separately."
            ),
            status="grounding-foundation-implemented",
        ),
        MetaLlamaCookbookRecipe(
            name="Text and vision",
            source_signal="The repository covers recipes for Llama Text and Vision models",
            aion_contract=(
                "Require explicit modality adapters, typed input schemas, preprocessing, "
                "resource budgets and modality-specific tests. This source does not establish "
                "audio or video support for Aion."
            ),
            status="planned",
        ),
        MetaLlamaCookbookRecipe(
            name="Long context",
            source_signal="A Llama 4 Scout recipe advertises a 5M long-context example",
            aion_contract=(
                "Treat context length as model-specific evidence, not a generic capability. "
                "Aion must benchmark effective retrieval, memory use and output limits at each "
                "claimed target before exposing it in the GUI."
            ),
            status="reference-only",
        ),
        MetaLlamaCookbookRecipe(
            name="Third-party integrations",
            source_signal="3P Integrations contains provider recipes and end-to-end use cases",
            aion_contract=(
                "Keep providers behind explicit opt-in, credential redaction, capability tests, "
                "privacy review, rate limits and an offline fallback."
            ),
            status="planned-gate",
        ),
        MetaLlamaCookbookRecipe(
            name="End-to-end use cases",
            source_signal="The repository includes domain-spanning end-to-end use cases",
            aion_contract=(
                "Turn examples into isolated evaluations with declared inputs, expected outputs, "
                "failure cases and human review for high-risk domains."
            ),
            status="planned-evaluation-contract",
        ),
    )
    gates = (
        MetaLlamaReadinessGate(
            name="Llama inference boundary",
            source_signal="llama repository provides inference code for Llama models",
            aion_gate=(
                "No Llama backend activation without explicit checkpoint format, "
                "tokenizer compatibility, license check, device budget and regression tests."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Recipe workflow",
            source_signal="llama-cookbook covers inference fine-tuning RAG and provider examples",
            aion_gate=(
                "Cookbook patterns become Aion recipes only after they are reduced to "
                "reproducible CLI commands, configs, metrics and rollback notes."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="RAG grounding",
            source_signal="llama-cookbook includes RAG workflows",
            aion_gate=(
                "Retrieval must preserve citations, source windows and `unknown` behavior "
                "instead of letting the model invent missing evidence."
            ),
            status="implemented",
        ),
        MetaLlamaReadinessGate(
            name="Security assessment",
            source_signal="PurpleLlama assesses and improves LLM security",
            aion_gate=(
                "Agent/tool use and public serving need prompt-injection, unsafe-tool, "
                "privacy and abuse-case tests before production claims."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Provider verification",
            source_signal="llama-verifications provides functional tests and benchmarks",
            aion_gate=(
                "Aion must verify local and remote providers with functional tests, "
                "benchmarks and capability manifests before switching backend labels."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Prompt optimization",
            source_signal="prompt-ops is an LLM prompt optimization tool",
            aion_gate=(
                "Prompt changes should be tracked as experiments with task metrics, "
                "safety probes and regression examples."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Synthetic data provenance",
            source_signal="synthetic-data-kit generates high quality synthetic datasets",
            aion_gate=(
                "Synthetic examples need generator metadata, filtering, deduplication, "
                "fairness review and separation from human-authored corpora."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="API client isolation",
            source_signal="official Python and TypeScript libraries for the Llama API",
            aion_gate=(
                "Remote Llama API calls need explicit credentials, endpoint selection, "
                "redacted logging, request limits and offline fallbacks."
            ),
            status="partly-covered-by-secrets-logging",
        ),
        MetaLlamaReadinessGate(
            name="Operations boundary",
            source_signal="llama-stack-ops contains operations files for llama-stack",
            aion_gate=(
                "Stack deployments require config validation, secret boundaries, "
                "observability and rollback; they do not belong in the core trainer."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Long-context evidence",
            source_signal="Llama 4 Scout recipe advertises a 5M long-context example",
            aion_gate=(
                "Do not infer Aion context capability from a different model. Each target needs "
                "tokenizer-compatible tests for effective recall, KV-cache or alternative memory "
                "costs, latency and bounded output generation."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Text and vision boundary",
            source_signal="Cookbook covers Llama Text and Vision model recipes",
            aion_gate=(
                "Vision requires an explicit adapter, preprocessing contract, modality tests and "
                "resource limits. Audio and video remain separate unimplemented roadmap items."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Recipe revision pinning",
            source_signal="Cookbook documents a repository refactor and an archive-main snapshot",
            aion_gate=(
                "Every adopted recipe must record source URL, commit or release, local config and "
                "migration notes so refactors cannot silently change behavior."
            ),
            status="planned",
        ),
        MetaLlamaReadinessGate(
            name="Model license and use policy",
            source_signal="Cookbook links model-family licenses and acceptable-use policies",
            aion_gate=(
                "Any external checkpoint needs a recorded model card, license and use-policy "
                "review before download, conversion, training or distribution."
            ),
            status="planned",
        ),
    )
    return MetaLlamaReadinessReport(
        source_url=META_LLAMA_ORG_URL,
        cookbook_source_url=META_LLAMA_COOKBOOK_URL,
        organization_description=(
            "Meta Llama has 12 repositories available. Follow their code on GitHub."
        ),
        source_topics=_SOURCE_TOPICS,
        repositories=repositories,
        cookbook_recipes=cookbook_recipes,
        gates=gates,
        aion_position=(
            "Aion keeps its local PyTorch/MoE training and inference path. The Meta Llama "
            "organization is implemented as an ecosystem contract for future compatibility: "
            "Llama-style inference, Cookbook recipes, RAG, fine-tuning, security assessment, "
            "provider verification, synthetic data and API clients must be gated, measured "
            "and documented before they become active runtime behavior. Cookbook claims such as "
            "5M context and Text/Vision recipes stay model-specific references until Aion has "
            "measured local implementations; they do not establish audio, video or million-token "
            "output support."
        ),
    )


def format_meta_llama_summary(report: MetaLlamaReadinessReport | None = None) -> str:
    """Format Meta Llama ecosystem readiness for doctor output and the GUI panel."""

    current = report or build_meta_llama_readiness_report()
    planned = [gate.name for gate in current.gates if gate.status != "implemented"]
    lines = [
        "Meta Llama Ecosystem:",
        f"Quelle: {current.source_url}",
        f"Cookbook-Quelle: {current.cookbook_source_url}",
        f"Organisation: {current.organization_description}",
        f"Repos: {len(current.repositories)}",
        f"Cookbook-Rezepte: {len(current.cookbook_recipes)}",
        f"Gates: {current.implemented_gates}/{len(current.gates)}",
        "Quellenthemen: " + "; ".join(current.source_topics),
        "Repositories: " + "; ".join(repository.name for repository in current.repositories),
        "Cookbook-Bereiche: " + "; ".join(recipe.name for recipe in current.cookbook_recipes),
        "Readiness-Gates: " + "; ".join(gate.name for gate in current.gates),
        "Aion-Report: aion meta-llama-report --output-dir reports/meta-llama",
        "Aion-Status: " + current.aion_position,
    ]
    if planned:
        lines.append("Offene Gates: " + "; ".join(planned))
    return "\n".join(lines)


def meta_llama_report_path(output_dir: Path) -> Path:
    """Return the default JSON path for a Meta Llama ecosystem report."""

    return output_dir / META_LLAMA_REPORT_FILE


def meta_llama_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a Meta Llama ecosystem report."""

    return output_dir / META_LLAMA_MARKDOWN_FILE


def write_meta_llama_readiness_report(
    report: MetaLlamaReadinessReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a Meta Llama ecosystem report as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or meta_llama_report_path(output_dir)
    markdown_path = markdown_output or meta_llama_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_meta_llama_readiness_report_markdown(report),
        encoding="utf-8",
    )
    return json_path, markdown_path


def render_meta_llama_readiness_report_markdown(
    report: MetaLlamaReadinessReport,
) -> str:
    """Render a compact Markdown report for Meta Llama ecosystem readiness."""

    lines = [
        "# Meta Llama Ecosystem Readiness Report",
        "",
        f"- Source: {report.source_url}",
        f"- Cookbook source: {report.cookbook_source_url}",
        f"- Organization: {report.organization_description}",
        f"- Repositories: {len(report.repositories)}",
        f"- Cookbook recipes: {len(report.cookbook_recipes)}",
        f"- Gates: {report.implemented_gates}/{len(report.gates)}",
        "",
        "## Source Topics",
        "",
    ]
    lines.extend(f"- {topic}" for topic in report.source_topics)
    lines.extend(
        [
            "",
            "## Repositories",
            "",
            "| Name | URL | Description | Source signal | Aion use | Status |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for repository in report.repositories:
        lines.append(
            "| "
            f"{repository.name} | {repository.url} | {repository.description} | "
            f"{repository.source_signal} | {repository.aion_use} | {repository.status} |"
        )
    lines.extend(
        [
            "",
            "## Cookbook Recipe Contracts",
            "",
            "| Name | Source signal | Aion contract | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for recipe in report.cookbook_recipes:
        lines.append(
            f"| {recipe.name} | {recipe.source_signal} | {recipe.aion_contract} | {recipe.status} |"
        )
    lines.extend(
        [
            "",
            "## Readiness Gates",
            "",
            "| Name | Source signal | Aion gate | Status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for gate in report.gates:
        lines.append(f"| {gate.name} | {gate.source_signal} | {gate.aion_gate} | {gate.status} |")
    lines.extend(["", "## Aion Position", "", report.aion_position, ""])
    return "\n".join(lines)
