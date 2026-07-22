import pytest

from aion.config import (
    ModelConfig,
    format_model_config_schema_summary,
    model_config_json_schema,
    validate_model_config_data,
)


def test_model_config_validates_head_dimensions() -> None:
    config = ModelConfig(embed_dim=250, num_heads=8)
    with pytest.raises(ValueError):
        config.validate()


def test_model_config_validates_position_encoding() -> None:
    config = ModelConfig(position_encoding="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="position_encoding"):
        config.validate()

    config = ModelConfig(embed_dim=30, num_heads=2, position_encoding="rope")
    with pytest.raises(ValueError, match="RoPE"):
        config.validate()

    config = ModelConfig(rope_theta=0)
    with pytest.raises(ValueError, match="rope_theta"):
        config.validate()


def test_model_config_validates_feed_forward_variant() -> None:
    config = ModelConfig(feed_forward_variant="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feed_forward_variant"):
        config.validate()


def test_model_config_validates_sparse_moe_routing() -> None:
    config = ModelConfig(num_experts=2, experts_per_token=3)
    with pytest.raises(ValueError):
        config.validate()


def test_model_config_validates_moe_regularization() -> None:
    config = ModelConfig(num_shared_experts=-1)
    with pytest.raises(ValueError):
        config.validate()

    config = ModelConfig(moe_router_z_loss_weight=-0.1)
    with pytest.raises(ValueError):
        config.validate()

    config = ModelConfig(routed_expert_hidden_multiplier=0)
    with pytest.raises(ValueError):
        config.validate()

    config = ModelConfig(shared_expert_hidden_multiplier=0)
    with pytest.raises(ValueError):
        config.validate()

    config = ModelConfig(mtp_depth=0)
    with pytest.raises(ValueError):
        config.validate()

    config = ModelConfig(mtp_loss_weight=-0.1)
    with pytest.raises(ValueError):
        config.validate()


def test_model_config_validates_lora_settings() -> None:
    config = ModelConfig(lora_rank=-1)
    with pytest.raises(ValueError, match="lora_rank"):
        config.validate()

    config = ModelConfig(lora_alpha=0)
    with pytest.raises(ValueError, match="lora_alpha"):
        config.validate()

    config = ModelConfig(lora_dropout=1.0)
    with pytest.raises(ValueError, match="lora_dropout"):
        config.validate()

    config = ModelConfig(lora_target_modules=())
    with pytest.raises(ValueError, match="lora_target_modules"):
        config.validate()


def test_model_config_validation_uses_pydantic_strict_types() -> None:
    with pytest.raises(ValueError, match="embed_dim"):
        validate_model_config_data({"embed_dim": "256"})


def test_model_config_validation_forbids_unknown_fields() -> None:
    with pytest.raises(ValueError, match="unbekannt"):
        validate_model_config_data({"unbekannt": 1})


def test_model_config_validation_normalizes_lora_targets() -> None:
    config = ModelConfig(lora_target_modules="attn.qkv, attn.proj")  # type: ignore[arg-type]

    config.validate()

    assert config.lora_target_modules == ("attn.qkv", "attn.proj")

    with pytest.raises(ValueError, match="lora_target_modules"):
        validate_model_config_data({"lora_target_modules": [123]})  # type: ignore[list-item]


def test_model_config_json_schema_exposes_model_fields() -> None:
    schema = model_config_json_schema()
    properties = schema["properties"]

    assert schema["additionalProperties"] is False
    assert properties["experts_per_token"]["minimum"] == 1
    assert properties["num_experts"]["minimum"] == 1
    assert properties["lora_dropout"]["exclusiveMaximum"] == 1.0
    assert properties["feed_forward_variant"]["enum"] == [
        "swiglu",
        "geglu",
        "glu",
        "bilinear",
        "gelu",
    ]


def test_model_config_schema_summary_reports_pydantic_contract() -> None:
    summary = format_model_config_schema_summary()

    assert "Pydantic Config Schema:" in summary
    assert "Distribution: pydantic" in summary
    assert "BaseModel + TypeAdapter" in summary
    assert "strict=True" in summary
    assert "extra=forbid" in summary
    assert "JSON Schema: ja" in summary
