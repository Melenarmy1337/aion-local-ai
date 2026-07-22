from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch

from aion.checkpoint import load_model_from_checkpoint
from aion.hardware import place_model_on_devices, select_device
from aion.model import merge_lora_adapters
from aion.openvino_backend import generate_text_openvino
from aion.sources import read_text_file
from aion.tokenizer import load_tokenizer_for_checkpoint

DEFAULT_TEMPERATURE = 0.8
REASONING_TEMPERATURE = 0.6
REASONING_TOP_P = 0.95
REASONING_PREFIX = "<think>\n"
UNKNOWN_ANSWER = "Ich weiss es nicht."
DECODING_STRATEGIES: tuple[str, ...] = ("auto", "greedy", "sample", "beam")
JSON_FORMAT_INSTRUCTION = (
    "Antworte ausschliesslich als kompaktes JSON-Objekt mit den Feldern "
    '"answer", "confidence" und "unknown". Wenn die Antwort nicht aus dem '
    f'Kontext belegt ist, setze "unknown": true und "answer": "{UNKNOWN_ANSWER}".'
)
_COLLAPSE_SPACES = re.compile(r"[ \f\r\v]+")


@dataclass(frozen=True, slots=True)
class DecodingSettings:
    strategy: str
    num_beams: int


FewShotExample = tuple[str, str]


def clean_generated_text(text: str) -> str:
    """Remove invalid decoding artifacts while preserving normal Unicode."""

    cleaned: list[str] = []
    for char in text:
        if char == "\ufffd":
            continue
        if char in "\n\t":
            cleaned.append(char)
            continue
        if unicodedata.category(char) == "Cc":
            cleaned.append(" ")
            continue
        cleaned.append(char)
    lines = [_COLLAPSE_SPACES.sub(" ", line).strip() for line in "".join(cleaned).splitlines()]
    return "\n".join(line for line in lines if line).strip()


def resolve_generation_settings(
    *,
    temperature: float | None,
    top_p: float | None,
    reasoning_mode: bool,
) -> tuple[float, float | None]:
    """Apply DeepSeek-R1-style defaults when reasoning mode is enabled."""

    if temperature is not None:
        resolved_temperature = temperature
    elif reasoning_mode:
        resolved_temperature = REASONING_TEMPERATURE
    else:
        resolved_temperature = DEFAULT_TEMPERATURE
    resolved_top_p = REASONING_TOP_P if reasoning_mode and top_p is None else top_p
    return resolved_temperature, resolved_top_p


def resolve_decoding_settings(
    *,
    decoding_strategy: str,
    temperature: float,
    num_beams: int,
) -> DecodingSettings:
    """Resolve Aion's generation strategy into one explicit decoding mode."""

    normalized = decoding_strategy.lower().strip()
    if normalized not in DECODING_STRATEGIES:
        raise ValueError(f"decoding_strategy muss eines von {', '.join(DECODING_STRATEGIES)} sein.")
    if num_beams < 1:
        raise ValueError("num_beams muss mindestens 1 sein.")

    if normalized == "auto":
        if num_beams > 1:
            return DecodingSettings("beam", num_beams)
        if temperature <= 0:
            return DecodingSettings("greedy", 1)
        return DecodingSettings("sample", 1)

    if normalized == "beam":
        if num_beams < 2:
            raise ValueError("num_beams muss fuer Beam Search mindestens 2 sein.")
        return DecodingSettings("beam", num_beams)

    if num_beams > 1:
        raise ValueError("num_beams > 1 ist nur mit decoding_strategy='beam' erlaubt.")
    if normalized == "sample" and temperature <= 0:
        raise ValueError("Sampling braucht eine Temperatur groesser als 0.")
    return DecodingSettings(normalized, 1)


def build_generation_prompt(
    prompt: str,
    *,
    reasoning_mode: bool = False,
    force_think_prefix: bool = False,
) -> str:
    """Optionally force a reasoning prefix for models trained to use it."""

    if not reasoning_mode and not force_think_prefix:
        return prompt

    stripped = prompt.rstrip()
    if stripped.endswith("<think>") or stripped.endswith(REASONING_PREFIX.rstrip()):
        return f"{stripped}\n"
    separator = "\n" if stripped else ""
    return f"{stripped}{separator}{REASONING_PREFIX}"


def build_json_output_prompt(prompt: str) -> str:
    """Add an API-style JSON contract before model-specific prompt shaping."""

    stripped = prompt.strip()
    separator = "\n\n" if stripped else ""
    return f"{JSON_FORMAT_INSTRUCTION}{separator}{stripped}"


def read_few_shot_examples(path: Path, *, max_examples: int = 0) -> list[FewShotExample]:
    """Load ordered prompt/completion demonstrations from a JSONL file."""

    if max_examples < 0:
        raise ValueError("few_shot_max_examples darf nicht negativ sein.")

    examples: list[FewShotExample] = []
    for line_number, raw_line in enumerate(read_text_file(path).splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Few-Shot-Datei {path} hat in Zeile {line_number} kein gueltiges JSON."
            ) from exc
        if not isinstance(record, dict):
            raise ValueError(
                f"Few-Shot-Datei {path} braucht in Zeile {line_number} ein JSON-Objekt."
            )
        example_prompt = record.get("prompt")
        completion = record.get("completion")
        if not isinstance(example_prompt, str) or not example_prompt.strip():
            raise ValueError(
                f"Few-Shot-Datei {path} braucht in Zeile {line_number} "
                "ein nicht leeres Feld 'prompt'."
            )
        if not isinstance(completion, str) or not completion.strip():
            raise ValueError(
                f"Few-Shot-Datei {path} braucht in Zeile {line_number} "
                "ein nicht leeres Feld 'completion'."
            )
        examples.append((example_prompt, completion))
        if max_examples and len(examples) >= max_examples:
            break

    if not examples:
        raise ValueError(f"Few-Shot-Datei {path} enthaelt keine prompt/completion-Beispiele.")
    return examples


def build_few_shot_prompt(prompt: str, examples: list[FewShotExample]) -> str:
    """Prefix a task with ordered demonstrations without changing model weights."""

    if not examples:
        return prompt
    demonstrations = [f"{example_prompt}{completion}" for example_prompt, completion in examples]
    return f"{'\n\n'.join(demonstrations)}\n\n{prompt}"


def coerce_json_output(text: str, *, unknown: bool = False) -> str:
    """Return a compact JSON object even when the local model emits plain text."""

    cleaned = clean_generated_text(text).strip()
    if cleaned:
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            parsed.setdefault("answer", "")
            parsed.setdefault("confidence", None)
            parsed.setdefault("unknown", False)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))

    payload = {
        "answer": UNKNOWN_ANSWER if unknown else cleaned,
        "confidence": None,
        "unknown": unknown,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def read_grounding_context_files(paths: list[Path], max_chars: int) -> list[tuple[Path, str]]:
    """Read grounding files and keep the total context inside a predictable budget."""

    if max_chars < 1:
        raise ValueError("grounding_max_chars muss mindestens 1 sein.")

    contexts: list[tuple[Path, str]] = []
    remaining = max_chars
    for path in paths:
        if remaining <= 0:
            break
        text = read_text_file(path).strip()
        if not text:
            continue
        clipped = text[:remaining]
        contexts.append((path, clipped))
        remaining -= len(clipped)
    return contexts


def build_grounded_prompt(
    question: str,
    contexts: list[tuple[Path, str]],
    *,
    strict_grounding: bool,
) -> str:
    """Build a context-grounded prompt that encourages admitting missing knowledge."""

    if not contexts:
        return question

    instruction = (
        "Beantworte die Frage nur mit Informationen aus den Kontextquellen. "
        f"Wenn die Antwort nicht im Kontext steht, sage exakt: {UNKNOWN_ANSWER}"
        if strict_grounding
        else "Nutze die Kontextquellen bevorzugt und trenne belegte Aussagen von Vermutungen."
    )
    context_blocks = []
    for index, (path, text) in enumerate(contexts, start=1):
        context_blocks.append(f"[Quelle {index}: {path.name}]\n{text}\n[/Quelle {index}]")
    joined_context = "\n\n".join(context_blocks)
    return f"{instruction}\n\n{joined_context}\n\nFrage:\n{question}"


def generate_text(
    checkpoint: Path,
    prompt: str,
    *,
    device_choice: str = "auto",
    cpu_offload_layers: int = 1,
    max_new_tokens: int = 80,
    temperature: float | None = None,
    top_k: int | None = 40,
    top_p: float | None = None,
    decoding_strategy: str = "auto",
    num_beams: int = 1,
    reasoning_mode: bool = False,
    force_think_prefix: bool = False,
    context_files: list[Path] | None = None,
    grounding_max_chars: int = 16_000,
    few_shot_file: Path | None = None,
    few_shot_max_examples: int = 0,
    strict_grounding: bool = False,
    json_output: bool = False,
    inference_backend: str = "torch",
    openvino_device: str = "AUTO",
    openvino_model_path: Path | None = None,
) -> str:
    if cpu_offload_layers < 0:
        raise ValueError("cpu_offload_layers darf nicht negativ sein.")
    contexts = read_grounding_context_files(context_files or [], grounding_max_chars)
    if strict_grounding and not contexts:
        return coerce_json_output(UNKNOWN_ANSWER, unknown=True) if json_output else UNKNOWN_ANSWER
    few_shot_examples = (
        read_few_shot_examples(few_shot_file, max_examples=few_shot_max_examples)
        if few_shot_file is not None
        else []
    )
    resolved_backend = inference_backend.lower().strip()
    if resolved_backend not in {"torch", "openvino"}:
        raise ValueError("inference_backend muss 'torch' oder 'openvino' sein.")
    resolved_temperature, resolved_top_p = resolve_generation_settings(
        temperature=temperature,
        top_p=top_p,
        reasoning_mode=reasoning_mode,
    )
    resolved_decoding = resolve_decoding_settings(
        decoding_strategy=decoding_strategy,
        temperature=resolved_temperature,
        num_beams=num_beams,
    )
    grounded_prompt = build_grounded_prompt(
        prompt,
        contexts,
        strict_grounding=strict_grounding,
    )
    few_shot_prompt = build_few_shot_prompt(grounded_prompt, few_shot_examples)
    if json_output:
        few_shot_prompt = build_json_output_prompt(few_shot_prompt)
    prepared_prompt = build_generation_prompt(
        few_shot_prompt,
        reasoning_mode=reasoning_mode,
        force_think_prefix=force_think_prefix,
    )
    if resolved_backend == "openvino":
        generated_text = clean_generated_text(
            generate_text_openvino(
                checkpoint,
                prepared_prompt,
                openvino_device=openvino_device,
                openvino_model_path=openvino_model_path,
                max_new_tokens=max_new_tokens,
                temperature=resolved_temperature,
                top_k=top_k,
                top_p=resolved_top_p,
                decoding_strategy=resolved_decoding.strategy,
                num_beams=resolved_decoding.num_beams,
            )
        )
        if json_output:
            return coerce_json_output(generated_text)
        return generated_text

    device = select_device(device_choice)
    model, payload = load_model_from_checkpoint(checkpoint, map_location=device)
    tokenizer = load_tokenizer_for_checkpoint(checkpoint, payload)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            "Tokenizer-Vokabular passt nicht zum Checkpoint: "
            f"Tokenizer={tokenizer.vocab_size}, Modell={model.config.vocab_size}."
        )
    place_model_on_devices(
        model,
        device_choice=device_choice,
        primary_device=device,
        cpu_offload_layers=cpu_offload_layers,
    )
    model.eval()
    merge_lora_adapters(model)
    token_ids = tokenizer.encode(prepared_prompt, add_bos=True)
    token_ids = token_ids[-model.config.context_length :]
    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device,
    )
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=resolved_temperature,
        top_k=top_k,
        top_p=resolved_top_p,
        decoding_strategy=resolved_decoding.strategy,
        num_beams=resolved_decoding.num_beams,
    )
    generated_text = clean_generated_text(tokenizer.decode(output[0].tolist()))
    if json_output:
        return coerce_json_output(generated_text)
    return generated_text
