import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aion.config import ModelConfig
from aion.hardware import DevicePlacement
from aion.perplexity import evaluate_checkpoint_perplexity


class DummyTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    vocab_size = 64

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        del text
        ids = list(range(4, 37))
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(map(str, ids))


class ConstantLossModel(torch.nn.Module):
    def __init__(self, loss_value: float = 1.5) -> None:
        super().__init__()
        self.config = ModelConfig(
            vocab_size=64,
            context_length=8,
            embed_dim=16,
            num_layers=1,
            num_heads=4,
            use_moe=False,
        )
        self.loss_value = loss_value

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.zeros(
            x.shape[0],
            x.shape[1],
            self.config.vocab_size,
            device=x.device,
        )
        return logits, torch.tensor(self.loss_value, device=x.device)


def patch_perplexity_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "aion.perplexity.select_device",
        lambda _choice: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "aion.perplexity.load_model_from_checkpoint",
        lambda _checkpoint, map_location="cpu": (ConstantLossModel(), {"model_config": {}}),
    )
    monkeypatch.setattr(
        "aion.perplexity.load_tokenizer_for_checkpoint",
        lambda _checkpoint, _payload: DummyTokenizer(),
    )
    monkeypatch.setattr(
        "aion.perplexity.place_model_on_devices",
        lambda _model, **_kwargs: DevicePlacement(
            primary_device=torch.device("cpu"),
            cpu_offload_enabled=False,
            cpu_offloaded_blocks=0,
            description="single:cpu",
        ),
    )


def test_evaluate_checkpoint_perplexity_uses_eval_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_perplexity_runtime(monkeypatch)
    data = tmp_path / "eval.txt"
    data.write_text("Das ist ein Validierungstext.\n", encoding="utf-8")

    result = evaluate_checkpoint_perplexity(
        tmp_path / "latest.pt",
        data,
        device_choice="auto",
        batch_size=2,
        max_batches=1,
        amp=False,
    )

    assert result.loss == pytest.approx(1.5)
    assert result.perplexity == pytest.approx(math.exp(1.5))
    assert result.evaluated_batches == 1
    assert result.available_batches == 2
    assert result.context_length == 8
    assert result.data_stride == 8
    assert result.device == "cpu"
    assert result.placement == "single:cpu"


def test_evaluate_checkpoint_perplexity_rejects_longer_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_perplexity_runtime(monkeypatch)
    data = tmp_path / "eval.txt"
    data.write_text("Text", encoding="utf-8")

    with pytest.raises(ValueError, match="Checkpoint-Kontext"):
        evaluate_checkpoint_perplexity(
            tmp_path / "latest.pt",
            data,
            context_length=16,
            amp=False,
        )


def test_perplexity_result_as_dict_is_json_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_perplexity_runtime(monkeypatch)
    data = tmp_path / "eval.txt"
    data.write_text("Text", encoding="utf-8")

    result = evaluate_checkpoint_perplexity(tmp_path / "latest.pt", data, amp=False)
    payload: dict[str, Any] = result.as_dict()

    assert payload["checkpoint"] == str(tmp_path / "latest.pt")
    assert payload["data"] == str(data)
    assert payload["perplexity"] == pytest.approx(math.exp(1.5))
