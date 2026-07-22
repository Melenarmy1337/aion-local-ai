from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from aion.tokenizer import AionTokenizer


def resolve_data_stride(data_stride: int, context_length: int) -> int:
    """Resolve Aion's public data-stride setting to a concrete token stride."""

    if data_stride < 0:
        raise ValueError("data_stride darf nicht negativ sein.")
    if context_length < 1:
        raise ValueError("context_length muss mindestens 1 sein.")
    if data_stride == 0:
        return context_length
    return data_stride


def _count_training_blocks(token_count: int, context_length: int, stride: int) -> int:
    if stride < 1:
        raise ValueError("data_stride muss mindestens 1 sein.")
    valid_start_count = token_count - context_length
    if valid_start_count <= 0:
        raise ValueError("Nicht genug Tokens fuer die gewaehlte Kontextlaenge.")
    return ((valid_start_count - 1) // stride) + 1


class TokenBlockDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, tokens: list[int], context_length: int, *, stride: int = 1) -> None:
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.context_length = context_length
        self.stride = stride
        self.block_count = _count_training_blocks(len(tokens), context_length, stride)

    def __len__(self) -> int:
        return self.block_count

    @property
    def token_count(self) -> int:
        return int(self.tokens.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index = len(self) + index
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = index * self.stride
        chunk = self.tokens[start : start + self.context_length + 1]
        return chunk[:-1], chunk[1:]


def read_training_text(
    path: Path,
    *,
    start_char: int = 0,
    max_chars: int | None = None,
) -> str:
    """Read a UTF-8 training file, optionally restricted to a character slice."""

    if start_char < 0:
        raise ValueError("data_start_char darf nicht negativ sein.")
    if max_chars is not None and max_chars <= 0:
        raise ValueError("data_max_chars muss groesser als 0 sein.")

    if max_chars is not None:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            if start_char:
                handle.read(start_char)
            text = handle.read(max_chars)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        if start_char:
            text = text[start_char:]
    if not text.strip():
        raise ValueError("Der gewaehlte Trainingsdaten-Ausschnitt ist leer.")
    return text


def load_text_tokens(
    path: Path,
    tokenizer: AionTokenizer,
    *,
    start_char: int = 0,
    max_chars: int | None = None,
) -> list[int]:
    text = read_training_text(path, start_char=start_char, max_chars=max_chars)
    return tokenizer.encode(text, add_bos=True, add_eos=True)


def build_dataset(
    path: Path,
    tokenizer: AionTokenizer,
    context_length: int,
    *,
    start_char: int = 0,
    max_chars: int | None = None,
    stride: int = 1,
) -> TokenBlockDataset:
    return TokenBlockDataset(
        load_text_tokens(path, tokenizer, start_char=start_char, max_chars=max_chars),
        context_length,
        stride=stride,
    )
