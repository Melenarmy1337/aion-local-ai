from __future__ import annotations

import pytest

import aion.omegaconf_support as omegaconf_support


def test_compose_model_config_with_omegaconf_loads_yaml_and_overrides(tmp_path) -> None:
    config_path = tmp_path / "model.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model:",
                "  embed_dim: 192",
                "  num_heads: 6",
                "  use_moe: false",
            ]
        ),
        encoding="utf-8",
    )

    config = omegaconf_support.compose_model_config_with_omegaconf(
        config_path=config_path,
        overrides=("model.num_heads=3",),
    )

    assert config.embed_dim == 192
    assert config.num_heads == 3
    assert config.use_moe is False


def test_compose_model_config_with_omegaconf_accepts_flat_yaml(tmp_path) -> None:
    config_path = tmp_path / "flat-model.yaml"
    config_path.write_text("embed_dim: 128\nnum_heads: 4\n", encoding="utf-8")

    config = omegaconf_support.compose_model_config_with_omegaconf(config_path=config_path)

    assert config.embed_dim == 128
    assert config.num_heads == 4


def test_compose_model_config_with_omegaconf_resolves_interpolation(tmp_path) -> None:
    config_path = tmp_path / "interpolation.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model:",
                "  embed_dim: 128",
                "  num_heads: ${model.embed_dim}",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="RoPE"):
        omegaconf_support.compose_model_config_with_omegaconf(config_path=config_path)


def test_compose_model_config_with_omegaconf_rejects_missing_values(tmp_path) -> None:
    config_path = tmp_path / "missing.yaml"
    config_path.write_text("model:\n  embed_dim: ???\n", encoding="utf-8")

    with pytest.raises(ValueError, match="OmegaConf ModelConfig"):
        omegaconf_support.compose_model_config_with_omegaconf(config_path=config_path)


def test_compose_model_config_with_omegaconf_accepts_unprefixed_dotlist() -> None:
    config = omegaconf_support.compose_model_config_with_omegaconf(
        overrides=("embed_dim=160", "num_heads=5"),
    )

    assert config.embed_dim == 160
    assert config.num_heads == 5


def test_format_omegaconf_config_summary_reports_dependency(monkeypatch) -> None:
    monkeypatch.setattr(omegaconf_support.metadata, "version", lambda name: "2.3.1")

    summary = omegaconf_support.format_omegaconf_config_summary()

    assert "OmegaConf ModelConfig Composition:" in summary
    assert "Distribution: omegaconf" in summary
    assert "Version: 2.3.1" in summary
    assert "YAML" in summary
