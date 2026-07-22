from __future__ import annotations

import pytest

import aion.hydra_support as hydra_support


def test_parse_hydra_override_parses_dotlist_and_values() -> None:
    override = hydra_support.parse_hydra_override("model.use_moe=false")

    assert override.key_path == ("model", "use_moe")
    assert override.value is False

    override = hydra_support.parse_hydra_override(
        'model.lora_target_modules=["attn.qkv", "attn.proj"]'
    )

    assert override.value == ["attn.qkv", "attn.proj"]


def test_apply_model_config_overrides_validates_with_pydantic() -> None:
    config = hydra_support.apply_model_config_overrides(
        overrides=(
            "model.embed_dim=192",
            "model.num_heads=6",
            "model.use_moe=false",
            'model.lora_target_modules=["attn.qkv", "attn.proj"]',
        )
    )

    assert config.embed_dim == 192
    assert config.num_heads == 6
    assert config.use_moe is False
    assert config.lora_target_modules == ("attn.qkv", "attn.proj")


def test_apply_model_config_overrides_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="unbekannt"):
        hydra_support.apply_model_config_overrides(overrides=("model.unbekannt=1",))


def test_expand_hydra_multirun_overrides_builds_cartesian_product() -> None:
    runs = hydra_support.expand_hydra_multirun_overrides(
        ("model.embed_dim=128,256", "model.num_heads=4,8")
    )

    assert runs == (
        ("model.embed_dim=128", "model.num_heads=4"),
        ("model.embed_dim=128", "model.num_heads=8"),
        ("model.embed_dim=256", "model.num_heads=4"),
        ("model.embed_dim=256", "model.num_heads=8"),
    )


def test_format_hydra_config_summary_reports_contract(monkeypatch) -> None:
    monkeypatch.setattr(hydra_support.metadata, "version", lambda name: "1.3.2")

    summary = hydra_support.format_hydra_config_summary()

    assert "Hydra Config Composition:" in summary
    assert "Distribution: hydra-core" in summary
    assert "Version: 1.3.2" in summary
    assert "dotlist Overrides" in summary
