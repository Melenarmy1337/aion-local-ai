from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from torch.utils.data import DataLoader

from aion.checkpoint import load_model_from_checkpoint
from aion.config import AmpDtypeChoice
from aion.data import build_dataset, resolve_data_stride
from aion.hardware import place_model_on_devices, select_device
from aion.tokenizer import load_tokenizer_for_checkpoint
from aion.train import (
    evaluate_loss,
    loss_to_perplexity,
    resolve_amp_settings,
)


@dataclass(frozen=True, slots=True)
class PerplexityResult:
    checkpoint: Path
    data: Path
    loss: float
    perplexity: float
    evaluated_batches: int
    available_batches: int
    context_length: int
    data_stride: int
    device: str
    placement: str

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["checkpoint"] = str(self.checkpoint)
        data["data"] = str(self.data)
        return data


def _resolve_eval_context_length(
    requested_context_length: int | None,
    checkpoint_context_length: int,
) -> int:
    if checkpoint_context_length <= 1:
        raise ValueError("Checkpoint enthaelt eine ungueltige Kontextlaenge.")
    if requested_context_length is None:
        return checkpoint_context_length
    if requested_context_length <= 1:
        raise ValueError("context_length muss groesser als 1 sein.")
    if requested_context_length > checkpoint_context_length:
        raise ValueError(
            "Perplexity-Kontext darf den Checkpoint-Kontext nicht uebersteigen: "
            f"{requested_context_length} > {checkpoint_context_length}."
        )
    return requested_context_length


def evaluate_checkpoint_perplexity(
    checkpoint: Path,
    data: Path,
    *,
    device_choice: str = "auto",
    cpu_offload_layers: int = 1,
    batch_size: int = 8,
    context_length: int | None = None,
    data_stride: int = 0,
    max_batches: int = 100,
    data_start_char: int = 0,
    data_max_chars: int | None = None,
    amp: bool = True,
    amp_dtype: AmpDtypeChoice = "auto",
) -> PerplexityResult:
    """Measure causal-LM perplexity for one checkpoint on a UTF-8 text file."""

    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein.")
    if max_batches < 1:
        raise ValueError("max_batches muss mindestens 1 sein.")

    checkpoint = Path(checkpoint)
    data = Path(data)
    device = select_device(device_choice)
    model, payload = load_model_from_checkpoint(checkpoint, map_location="cpu")
    tokenizer = load_tokenizer_for_checkpoint(checkpoint, payload)

    resolved_context = _resolve_eval_context_length(
        context_length,
        model.config.context_length,
    )
    stride = resolve_data_stride(data_stride, resolved_context)
    dataset = build_dataset(
        data,
        tokenizer,
        resolved_context,
        start_char=data_start_char,
        max_chars=data_max_chars,
        stride=stride,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    available_batches = len(loader)
    evaluated_batches = min(max_batches, available_batches)
    if evaluated_batches < 1:
        raise RuntimeError("Perplexity-Daten haben keine Batches erzeugt.")

    placement = place_model_on_devices(
        model,
        device_choice=device_choice,
        primary_device=device,
        cpu_offload_layers=cpu_offload_layers,
    )
    amp_settings = resolve_amp_settings(
        enabled=amp,
        device=device,
        dtype_choice=amp_dtype,
    )
    loss = evaluate_loss(
        model,
        loader,
        device=device,
        amp_settings=amp_settings,
        max_batches=max_batches,
    )
    return PerplexityResult(
        checkpoint=checkpoint,
        data=data,
        loss=loss,
        perplexity=loss_to_perplexity(loss),
        evaluated_batches=evaluated_batches,
        available_batches=available_batches,
        context_length=resolved_context,
        data_stride=stride,
        device=str(device),
        placement=placement.description,
    )
