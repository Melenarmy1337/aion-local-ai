import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from aion.checkpoint import (
    MODEL_STATE_SAFETENSORS_KEY,
    load_model_from_checkpoint,
    safetensors_path_for_checkpoint,
    save_checkpoint,
)
from aion.config import ModelConfig, TrainConfig
from aion.model import AionGPT


def test_load_legacy_dense_checkpoint_without_moe_config(tmp_path: Path) -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        feed_forward_variant="gelu",
    )
    model = AionGPT(config)
    model_config = asdict(config)
    for key in (
        "use_moe",
        "num_experts",
        "experts_per_token",
        "num_shared_experts",
        "moe_layer_frequency",
        "moe_aux_loss_weight",
        "moe_router_z_loss_weight",
        "expert_hidden_multiplier",
        "routed_expert_hidden_multiplier",
        "shared_expert_hidden_multiplier",
        "gradient_checkpointing",
        "feed_forward_variant",
        "mtp_depth",
        "mtp_loss_weight",
    ):
        model_config.pop(key)

    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model_config": model_config, "model_state": model.state_dict()}, checkpoint)

    loaded, _payload = load_model_from_checkpoint(checkpoint)

    assert loaded.config.use_moe is False
    assert loaded.config.feed_forward_variant == "gelu"


def test_load_legacy_checkpoint_ignores_persistent_causal_mask(tmp_path: Path) -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    model = AionGPT(config)
    legacy_state = dict(model.state_dict())
    legacy_state["blocks.0.attn.causal_mask"] = torch.ones(1, 1, 8, 8)
    checkpoint = tmp_path / "legacy_mask.pt"
    torch.save({"model_config": asdict(config), "model_state": legacy_state}, checkpoint)

    loaded, _payload = load_model_from_checkpoint(checkpoint)

    assert loaded.config.context_length == 8


def test_load_legacy_checkpoint_without_position_encoding_uses_learned_table(
    tmp_path: Path,
) -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        position_encoding="learned",
    )
    model = AionGPT(config)
    model_config = asdict(config)
    model_config.pop("position_encoding")
    model_config.pop("rope_theta")
    checkpoint = tmp_path / "legacy_position.pt"
    torch.save({"model_config": model_config, "model_state": model.state_dict()}, checkpoint)

    loaded, _payload = load_model_from_checkpoint(checkpoint)

    assert loaded.config.position_encoding == "learned"
    assert "position_embedding.weight" in loaded.state_dict()


def test_load_legacy_safetensors_ignores_persistent_causal_mask(tmp_path: Path) -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    model = AionGPT(config)
    legacy_state = {key: value.clone() for key, value in model.state_dict().items()}
    # Aion's production Safetensors writer stores the tied output-head side once.
    legacy_state.pop("token_embedding.weight")
    legacy_state["blocks.0.attn.causal_mask"] = torch.ones(1, 1, 8, 8)
    weights_path = tmp_path / "legacy.safetensors"
    save_file(legacy_state, str(weights_path))
    checkpoint = tmp_path / "legacy.pt"
    torch.save(
        {
            "model_config": asdict(config),
            MODEL_STATE_SAFETENSORS_KEY: weights_path.name,
        },
        checkpoint,
    )

    loaded, _payload = load_model_from_checkpoint(checkpoint)

    assert loaded.config.context_length == 8


def test_save_checkpoint_writes_lightweight_sidecar(tmp_path: Path) -> None:
    train_config = TrainConfig()
    train_config.model = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    model = AionGPT(train_config.model)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = tmp_path / "latest.pt"

    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        step=7,
        train_config=train_config,
        loss=1.25,
    )

    sidecar = checkpoint.with_suffix(".json")
    safetensors_path = safetensors_path_for_checkpoint(checkpoint)
    assert checkpoint.exists()
    assert sidecar.exists()
    assert safetensors_path.exists()
    state = json.loads(sidecar.read_text(encoding="utf-8"))
    assert state["step"] == 7
    assert state[MODEL_STATE_SAFETENSORS_KEY] == "latest.safetensors"
    assert state["distributed"]["world_size"] == 1
    assert state["distributed"]["description"] == "single process"

    payload = torch.load(checkpoint, map_location="cpu")
    assert "model_state" not in payload
    assert payload[MODEL_STATE_SAFETENSORS_KEY] == "latest.safetensors"


def test_load_safetensors_checkpoint_restores_weights(tmp_path: Path) -> None:
    train_config = TrainConfig()
    train_config.model = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    model = AionGPT(train_config.model)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.125)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = tmp_path / "latest.pt"

    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        step=9,
        train_config=train_config,
        loss=0.5,
    )

    loaded_from_pt, payload = load_model_from_checkpoint(checkpoint)
    loaded_from_safe, safe_payload = load_model_from_checkpoint(
        safetensors_path_for_checkpoint(checkpoint)
    )

    assert payload[MODEL_STATE_SAFETENSORS_KEY] == "latest.safetensors"
    assert safe_payload[MODEL_STATE_SAFETENSORS_KEY] == "latest.safetensors"
    for original, from_pt, from_safe in zip(
        model.parameters(),
        loaded_from_pt.parameters(),
        loaded_from_safe.parameters(),
        strict=True,
    ):
        assert torch.equal(original, from_pt)
        assert torch.equal(original, from_safe)
