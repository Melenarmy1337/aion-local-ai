from __future__ import annotations

import json
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from safetensors.torch import load_model, save_file

from aion.config import ModelConfig, TrainConfig, validate_model_config_data
from aion.distributed import distributed_environment_as_dict
from aion.model import AionGPT

CHECKPOINT_FORMAT = "torch-metadata+safetensors-model"
MODEL_STATE_SAFETENSORS_KEY = "model_state_safetensors"
LEGACY_CAUSAL_MASK_SUFFIX = ".attn.causal_mask"


def safetensors_path_for_checkpoint(path: Path) -> Path:
    return path.with_suffix(".safetensors")


def _relative_to_checkpoint(path: Path, target: Path) -> str:
    try:
        return target.relative_to(path.parent).as_posix()
    except ValueError:
        return str(target)


def _resolve_safetensors_path(checkpoint_path: Path, payload: dict[str, Any]) -> Path | None:
    safetensors_value = payload.get(MODEL_STATE_SAFETENSORS_KEY)
    if isinstance(safetensors_value, str) and safetensors_value:
        safetensors_path = Path(safetensors_value)
        if not safetensors_path.is_absolute():
            safetensors_path = checkpoint_path.parent / safetensors_path
        return safetensors_path

    sibling = safetensors_path_for_checkpoint(checkpoint_path)
    if sibling.exists():
        return sibling
    return None


def _load_payload(path: Path, map_location: str | torch.device) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.exists():
            raise FileNotFoundError(
                f"Safetensors-Metadaten fehlen: {sidecar_path}. "
                "Nutze den zugehoerigen .pt-Checkpoint oder speichere erneut."
            )
        raw_payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError(f"Safetensors-Metadaten sind kein JSON-Objekt: {sidecar_path}")
        payload = cast(dict[str, Any], raw_payload)
        payload[MODEL_STATE_SAFETENSORS_KEY] = path.name
        return payload
    raw_payload = torch.load(path, map_location=map_location)
    if not isinstance(raw_payload, dict):
        raise ValueError(f"Checkpoint-Payload ist kein Mapping: {path}")
    return cast(dict[str, Any], raw_payload)


def _state_dict_for_safetensors(model: AionGPT) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    state_dict = model.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    metadata: dict[str, str] = {"checkpoint_format": CHECKPOINT_FORMAT}
    seen_storage: dict[tuple[str, int, int, tuple[int, ...]], str] = {}
    for name, tensor in state_dict.items():
        key = (
            str(tensor.device),
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
        )
        if key in seen_storage:
            metadata[name] = seen_storage[key]
            continue
        seen_storage[key] = name
        tensors[name] = tensor.detach().cpu().contiguous()
    return tensors, metadata


def save_checkpoint(
    path: Path,
    *,
    model: AionGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    train_config: TrainConfig,
    loss: float | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_at = datetime.now(UTC).isoformat()
    distributed = distributed_environment_as_dict()
    model_state_path = safetensors_path_for_checkpoint(path)
    model_state, model_state_metadata = _state_dict_for_safetensors(model)
    save_file(model_state, str(model_state_path), metadata=model_state_metadata)
    model_state_reference = _relative_to_checkpoint(path, model_state_path)
    payload: dict[str, Any] = {
        "step": step,
        "loss": loss,
        "saved_at": saved_at,
        "checkpoint_format": CHECKPOINT_FORMAT,
        "distributed": distributed,
        "model_config": asdict(train_config.model),
        "train_config": train_config.as_dict(),
        MODEL_STATE_SAFETENSORS_KEY: model_state_reference,
        "optimizer_state": optimizer.state_dict(),
    }
    torch.save(payload, path)
    state_path = path.with_suffix(".json")
    state_path.write_text(
        json.dumps(
            {
                "checkpoint": str(path),
                "saved_at": saved_at,
                "checkpoint_format": CHECKPOINT_FORMAT,
                "step": step,
                "loss": loss,
                "distributed": distributed,
                "model_config": asdict(train_config.model),
                "train_config": train_config.as_dict(),
                MODEL_STATE_SAFETENSORS_KEY: model_state_reference,
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )


def load_model_from_checkpoint(
    path: Path,
    map_location: str | torch.device = "cpu",
) -> tuple[AionGPT, dict[str, Any]]:
    payload = _load_payload(path, map_location)
    model_config = dict(payload["model_config"])
    if "use_moe" not in model_config:
        model_config["use_moe"] = False
    if "position_encoding" not in model_config:
        model_config["position_encoding"] = "learned"
    if "feed_forward_variant" not in model_config:
        model_config["feed_forward_variant"] = "gelu"
    defaults = ModelConfig()
    if "routed_expert_hidden_multiplier" not in model_config:
        model_config["routed_expert_hidden_multiplier"] = model_config.get(
            "expert_hidden_multiplier",
            defaults.routed_expert_hidden_multiplier,
        )
    if "shared_expert_hidden_multiplier" not in model_config:
        model_config["shared_expert_hidden_multiplier"] = model_config.get(
            "expert_hidden_multiplier",
            defaults.shared_expert_hidden_multiplier,
        )
    for field in fields(ModelConfig):
        model_config.setdefault(field.name, getattr(defaults, field.name))
    config = validate_model_config_data(model_config)
    model = AionGPT(config)
    if "model_state" in payload:
        legacy_state = dict(payload["model_state"])
        _discard_legacy_causal_mask(legacy_state)
        model.load_state_dict(legacy_state)
    else:
        model_state_path = _resolve_safetensors_path(path, payload)
        if model_state_path is None:
            raise FileNotFoundError(
                "Checkpoint enthaelt keine Modellgewichte. Erwartet wurde entweder "
                "`model_state` im Legacy-.pt-Checkpoint oder eine "
                f"Safetensors-Datei neben {path}."
            )
        missing, unexpected = load_model(model, str(model_state_path), strict=False, device="cpu")
        unexpected = [key for key in unexpected if not key.endswith(LEGACY_CAUSAL_MASK_SUFFIX)]
        if unexpected or missing:
            raise RuntimeError(
                "Safetensors-Checkpoint passt nicht zum Modell: "
                f"missing={missing}, unexpected={unexpected}"
            )
        payload[MODEL_STATE_SAFETENSORS_KEY] = _relative_to_checkpoint(path, model_state_path)
    return model, payload


def _discard_legacy_causal_mask(state_dict: dict[str, Any]) -> None:
    """Drop the old persistent attention mask saved by pre-ai34 checkpoints."""

    for key in list(state_dict):
        if key.endswith(LEGACY_CAUSAL_MASK_SUFFIX):
            state_dict.pop(key)
