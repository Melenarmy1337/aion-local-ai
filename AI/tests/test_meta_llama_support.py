from __future__ import annotations

from pathlib import Path

import aion.meta_llama_support as meta_llama_support


def test_build_meta_llama_report_maps_visible_repositories() -> None:
    report = meta_llama_support.build_meta_llama_readiness_report()

    names = {repository.name for repository in report.repositories}

    assert report.source_url == meta_llama_support.META_LLAMA_ORG_URL
    assert report.cookbook_source_url == meta_llama_support.META_LLAMA_COOKBOOK_URL
    assert "12 repositories available" in report.source_topics
    assert "llama" in names
    assert "llama-cookbook" in names
    assert "PurpleLlama" in names
    assert "llama-verifications" in names
    assert "synthetic-data-kit" in names
    assert len(report.repositories) == 12
    assert len(report.cookbook_recipes) == 7
    assert report.implemented_gates == 1


def test_meta_llama_cookbook_contracts_keep_claims_model_specific() -> None:
    report = meta_llama_support.build_meta_llama_readiness_report()
    recipes = {recipe.name: recipe for recipe in report.cookbook_recipes}
    gates = {gate.name: gate for gate in report.gates}

    assert "5M" in recipes["Long context"].source_signal
    assert recipes["Long context"].status == "reference-only"
    assert "does not establish audio or video support" in recipes["Text and vision"].aion_contract
    assert "Audio and video remain separate" in gates["Text and vision boundary"].aion_gate
    assert "license" in gates["Model license and use policy"].aion_gate


def test_format_meta_llama_summary_mentions_ecosystem_gates() -> None:
    summary = meta_llama_support.format_meta_llama_summary()

    assert "Meta Llama Ecosystem:" in summary
    assert "llama-cookbook" in summary
    assert "Provider verification" in summary
    assert "Synthetic data provenance" in summary
    assert "Cookbook-Rezepte: 7" in summary
    assert "Long context" in summary
    assert "meta-llama-report" in summary
    assert "local PyTorch/MoE" in summary


def test_meta_llama_report_to_dict_is_stable() -> None:
    payload = meta_llama_support.build_meta_llama_readiness_report().to_dict()

    assert payload["format"] == "aion-meta-llama-ecosystem-report"
    assert payload["schema_version"] == 2
    assert payload["repository_count"] == 12
    assert payload["implemented_gates"] == 1
    assert payload["cookbook_recipe_count"] == 7
    assert payload["total_gates"] == 13
    assert payload["repositories"][0]["name"] == "llama"


def test_write_meta_llama_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = meta_llama_support.build_meta_llama_readiness_report()

    json_path, markdown_path = meta_llama_support.write_meta_llama_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "meta_llama_ecosystem_report.json"
    assert markdown_path == tmp_path / "reports" / "meta_llama_ecosystem_report.md"
    assert "aion-meta-llama-ecosystem-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Meta Llama Ecosystem Readiness Report" in markdown
    assert "| Name | URL | Description | Source signal | Aion use | Status |" in markdown
    assert "## Cookbook Recipe Contracts" in markdown
    assert "5M long-context example" in markdown
