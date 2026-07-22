from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from aion.checkpoint import load_model_from_checkpoint
from aion.generate_sampling import sample_next_token
from aion.model import merge_lora_adapters
from aion.tokenizer import load_tokenizer_for_checkpoint


class OpenVINOUnavailableError(RuntimeError):
    """Raised when the optional OpenVINO runtime is not installed."""


class OpenVINOCompileError(RuntimeError):
    """Raised when OpenVINO sees a device but cannot compile the current graph."""


@dataclass(frozen=True, slots=True)
class OpenVINOArtifact:
    xml_path: Path
    bin_path: Path
    exported: bool


class _LogitsOnlyModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _loss = self.model(input_ids)
        return cast(torch.Tensor, logits)


def _import_openvino() -> Any:
    try:
        import openvino as ov
    except Exception as exc:
        raise OpenVINOUnavailableError(
            "OpenVINO ist in dieser Python-Runtime nicht installiert. "
            "Installiere spaeter optional: python -m pip install openvino"
        ) from exc
    return ov


def openvino_available_devices() -> list[str]:
    ov = _import_openvino()
    core = ov.Core()
    devices = getattr(core, "available_devices", None)
    if devices is not None:
        return list(devices)
    return list(core.get_available_devices())


def nncf_runtime_summary() -> str:
    try:
        import nncf
    except Exception:
        return "NNCF: nicht installiert (OpenVINO-Training-Optimierung spaeter per PyTorch-QAT/PTQ)"
    version = getattr(nncf, "__version__", "unbekannt")
    return f"NNCF: {version} (Training-time Optimierung in PyTorch verfuegbar)"


def openvino_runtime_summary() -> str:
    try:
        ov = _import_openvino()
        version = getattr(ov, "__version__", "unbekannt")
        devices = ", ".join(openvino_available_devices()) or "keine"
        return f"OpenVINO: {version}\nOpenVINO Devices: {devices}\n{nncf_runtime_summary()}"
    except OpenVINOUnavailableError as exc:
        return f"OpenVINO: nicht verfuegbar ({exc})"
    except Exception as exc:
        return f"OpenVINO: Fehler bei der Runtime-Pruefung ({exc})"


def openvino_artifact_path(checkpoint: Path) -> Path:
    return checkpoint.parent / "openvino" / f"{checkpoint.stem}.xml"


def export_checkpoint_to_openvino(
    checkpoint: Path,
    output_xml: Path | None = None,
    *,
    force: bool = False,
) -> OpenVINOArtifact:
    ov = _import_openvino()
    xml_path = output_xml or openvino_artifact_path(checkpoint)
    bin_path = xml_path.with_suffix(".bin")
    if (
        not force
        and xml_path.exists()
        and bin_path.exists()
        and xml_path.stat().st_mtime >= checkpoint.stat().st_mtime
    ):
        return OpenVINOArtifact(xml_path=xml_path, bin_path=bin_path, exported=False)

    model, payload = load_model_from_checkpoint(checkpoint, map_location=torch.device("cpu"))
    tokenizer = load_tokenizer_for_checkpoint(checkpoint, payload)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            "Tokenizer-Vokabular passt nicht zum Checkpoint: "
            f"Tokenizer={tokenizer.vocab_size}, Modell={model.config.vocab_size}."
        )
    model.eval()
    model.config.gradient_checkpointing = False
    merge_lora_adapters(model)
    wrapper = _LogitsOnlyModel(model)
    dummy_input = torch.full(
        (1, model.config.context_length),
        tokenizer.pad_token_id,
        dtype=torch.long,
    )
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(
        wrapper,
        example_input=(dummy_input,),
        input=[(1, model.config.context_length)],
    )
    ov.save_model(ov_model, xml_path, compress_to_fp16=True)
    return OpenVINOArtifact(xml_path=xml_path, bin_path=bin_path, exported=True)


def _openvino_device_root(device: str) -> str:
    root = device.upper().split(":", maxsplit=1)[0]
    return root.split(".", maxsplit=1)[0]


def _device_is_available(requested_device: str, available_devices: list[str]) -> bool:
    root = _openvino_device_root(requested_device)
    if root in {"AUTO", "MULTI", "HETERO"}:
        return True
    for available in available_devices:
        available_root = _openvino_device_root(available)
        if root == available_root:
            return True
    return False


def _format_compile_error(device: str, exc: Exception) -> str:
    detail = str(exc).strip().replace("\n", " ")
    if len(detail) > 900:
        detail = f"{detail[:900]}..."
    root = _openvino_device_root(device)
    if root == "NPU":
        return (
            "OpenVINO erkennt die NPU, kann dieses Aion-Modell aber noch nicht "
            "fuer NPU kompilieren. Wahrscheinliche Ursache ist das dynamische "
            "Sparse-MoE-Routing mit Gather/Index-Operationen und statischen "
            "Shape-Anforderungen der NPU. Nutze fuer dieses Modell OpenVINO "
            "CPU/GPU oder PyTorch CPU/XPU; ein spaeteres NPU-Profil braucht "
            "einen statischeren Exportpfad. OpenVINO-Detail: "
            f"{detail}"
        )
    return (
        f"OpenVINO konnte das Modell nicht fuer {device} kompilieren. "
        "Pruefe OpenVINO-Device, Treiber und Modell-Export oder versuche "
        f"--openvino-device CPU. OpenVINO-Detail: {detail}"
    )


def generate_text_openvino(
    checkpoint: Path,
    prepared_prompt: str,
    *,
    openvino_device: str = "AUTO",
    openvino_model_path: Path | None = None,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = None,
    decoding_strategy: str = "sample",
    num_beams: int = 1,
) -> str:
    ov = _import_openvino()
    artifact = export_checkpoint_to_openvino(checkpoint, openvino_model_path)
    model, payload = load_model_from_checkpoint(checkpoint, map_location=torch.device("cpu"))
    tokenizer = load_tokenizer_for_checkpoint(checkpoint, payload)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            "Tokenizer-Vokabular passt nicht zum Checkpoint: "
            f"Tokenizer={tokenizer.vocab_size}, Modell={model.config.vocab_size}."
        )
    context_length = model.config.context_length
    if _openvino_device_root(openvino_device) == "NPU" and model.config.use_moe:
        raise OpenVINOCompileError(
            "OpenVINO erkennt die NPU, aber der aktuelle Aion-Checkpoint nutzt "
            "Sparse-MoE. Dieser Graph enthaelt dynamisches Expert-Routing mit "
            "Gather/Index-Operationen und wird vorerst nicht auf NPU kompiliert. "
            "Nutze fuer dieses Modell OpenVINO CPU/GPU oder PyTorch CPU/XPU. "
            "Fuer NPU braucht Aion spaeter ein dichtes oder statischeres "
            "Exportprofil."
        )
    token_ids = tokenizer.encode(prepared_prompt, add_bos=True)[-context_length:]

    core = ov.Core()
    available_devices = openvino_available_devices()
    if not _device_is_available(openvino_device, available_devices):
        available = ", ".join(available_devices) or "keine"
        raise RuntimeError(
            f"OpenVINO-Device {openvino_device!r} ist nicht verfuegbar. Erkannt: {available}."
        )
    try:
        compiled = core.compile_model(str(artifact.xml_path), openvino_device)
    except Exception as exc:
        raise OpenVINOCompileError(_format_compile_error(openvino_device, exc)) from exc
    input_port = compiled.input(0)
    output_port = compiled.output(0)

    def infer_next_logits(sequence: list[int]) -> torch.Tensor:
        context = sequence[-context_length:]
        padded = [tokenizer.pad_token_id] * (context_length - len(context)) + context
        input_tensor = torch.tensor([padded], dtype=torch.long).numpy()
        result = compiled({input_port.any_name: input_tensor})
        return torch.from_numpy(result[output_port])[:, -1, :].float()

    if decoding_strategy == "beam":
        if num_beams < 2:
            raise ValueError("num_beams muss fuer Beam Search mindestens 2 sein.")
        beams: list[tuple[list[int], float]] = [(list(token_ids), 0.0)]
        for _ in range(max_new_tokens):
            candidates: list[tuple[list[int], float]] = []
            for sequence, score in beams:
                log_probs = torch.log_softmax(infer_next_logits(sequence), dim=-1)
                top_scores, top_ids = torch.topk(
                    log_probs,
                    min(num_beams, log_probs.size(-1)),
                    dim=-1,
                )
                for beam_index in range(top_ids.size(-1)):
                    candidates.append(
                        (
                            [*sequence, int(top_ids[0, beam_index].item())],
                            score + float(top_scores[0, beam_index].item()),
                        )
                    )
            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[:num_beams]
        return tokenizer.decode(beams[0][0])

    for _ in range(max_new_tokens):
        logits = infer_next_logits(token_ids)
        next_id = sample_next_token(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            greedy=decoding_strategy == "greedy",
        )
        token_ids.append(int(next_id.item()))

    return tokenizer.decode(token_ids)
