from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

AION_PAD_TOKEN = "[PAD]"
AION_BOS_TOKEN = "[BOS]"
AION_EOS_TOKEN = "[EOS]"
AION_UNK_TOKEN = "[UNK]"
AION_SPECIAL_TOKENS = (
    AION_PAD_TOKEN,
    AION_BOS_TOKEN,
    AION_EOS_TOKEN,
    AION_UNK_TOKEN,
)
STANDARD_TOKENIZER_PATH = Path("tokenizers/aion_bpe.json")
BYTE_LEVEL_ALPHABET_SIZE = 256
DEFAULT_TOKENIZER_INSPECTION_CHARS = 100_000
DEFAULT_RARE_SEGMENT_LIMIT = 10
DEFAULT_RARE_SEGMENT_MAX_CHARS = 80


@runtime_checkable
class AionTokenizer(Protocol):
    @property
    def pad_token_id(self) -> int: ...

    @property
    def bos_token_id(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    @property
    def unk_token_id(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class HfTokenizerAdapter:
    """Adapter for Hugging Face `tokenizers` JSON files."""

    tokenizer: Any
    path: Path
    pad_token_id: int
    bos_token_id: int
    eos_token_id: int
    unk_token_id: int
    vocab_size: int

    @classmethod
    def from_file(cls, path: Path) -> HfTokenizerAdapter:
        try:
            from tokenizers import Tokenizer
        except Exception as exc:  # pragma: no cover - dependency is installed in normal runtime
            raise RuntimeError(
                "HF Tokenizers ist nicht installiert. Installiere: python -m pip install tokenizers"
            ) from exc

        resolved = path.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Tokenizer fehlt: {resolved}")
        tokenizer = Tokenizer.from_file(str(resolved))
        token_ids = {token: tokenizer.token_to_id(token) for token in AION_SPECIAL_TOKENS}
        missing = [token for token, token_id in token_ids.items() if token_id is None]
        if missing:
            raise ValueError(
                "Tokenizer enthaelt nicht alle Aion-Spezialtokens: " + ", ".join(missing)
            )
        pad_id = token_ids[AION_PAD_TOKEN]
        bos_id = token_ids[AION_BOS_TOKEN]
        eos_id = token_ids[AION_EOS_TOKEN]
        unk_id = token_ids[AION_UNK_TOKEN]
        if pad_id is None or bos_id is None or eos_id is None or unk_id is None:
            raise ValueError("Tokenizer-Spezialtokens konnten nicht aufgeloest werden.")
        return cls(
            tokenizer=tokenizer,
            path=resolved,
            pad_token_id=int(pad_id),
            bos_token_id=int(bos_id),
            eos_token_id=int(eos_id),
            unk_token_id=int(unk_id),
            vocab_size=int(tokenizer.get_vocab_size()),
        )

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        try:
            encoded = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            encoded = self.tokenizer.encode(text)
        ids = [int(token_id) for token_id in encoded.ids]
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        specials = {
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.unk_token_id,
        }
        cleaned_ids = [int(token_id) for token_id in ids if int(token_id) not in specials]
        try:
            return str(self.tokenizer.decode(cleaned_ids, skip_special_tokens=True))
        except TypeError:
            return str(self.tokenizer.decode(cleaned_ids))


@dataclass(frozen=True, slots=True)
class TokenizerFragmentSample:
    """One raw-text segment that expands into many subword tokens."""

    source_file: Path
    start_character: int
    text: str
    character_count: int
    token_count: int
    unknown_tokens: int
    truncated: bool

    @property
    def tokens_per_character(self) -> float:
        if self.character_count == 0:
            return 0.0
        return self.token_count / self.character_count

    @property
    def contains_non_ascii(self) -> bool:
        return any(ord(char) > 127 for char in self.text)

    def as_dict(self) -> dict[str, object]:
        return {
            "source_file": str(self.source_file),
            "start_character": self.start_character,
            "text": self.text,
            "character_count": self.character_count,
            "token_count": self.token_count,
            "tokens_per_character": self.tokens_per_character,
            "unknown_tokens": self.unknown_tokens,
            "contains_non_ascii": self.contains_non_ascii,
            "truncated": self.truncated,
        }


@dataclass(frozen=True, slots=True)
class TokenizerInspectionReport:
    """Raw-text quality signals for one trained tokenizer and one or more files."""

    tokenizer_path: Path
    source_files: tuple[Path, ...]
    max_chars_per_file: int
    rare_segment_limit: int
    rare_segment_max_chars: int
    sampled_characters: int
    sampled_tokens: int
    sampled_segments: int
    unknown_tokens: int
    exact_roundtrip_files: int
    roundtrip_failures: int
    fragmented_segments: tuple[TokenizerFragmentSample, ...]

    @property
    def tokens_per_character(self) -> float:
        if self.sampled_characters == 0:
            return 0.0
        return self.sampled_tokens / self.sampled_characters

    @property
    def unknown_token_share(self) -> float:
        if self.sampled_tokens == 0:
            return 0.0
        return self.unknown_tokens / self.sampled_tokens

    def as_dict(self) -> dict[str, object]:
        return {
            "tokenizer": str(self.tokenizer_path),
            "source_files": [str(path) for path in self.source_files],
            "max_chars_per_file": self.max_chars_per_file,
            "rare_segment_limit": self.rare_segment_limit,
            "rare_segment_max_chars": self.rare_segment_max_chars,
            "sampled_characters": self.sampled_characters,
            "sampled_tokens": self.sampled_tokens,
            "sampled_segments": self.sampled_segments,
            "tokens_per_character": self.tokens_per_character,
            "unknown_tokens": self.unknown_tokens,
            "unknown_token_share": self.unknown_token_share,
            "exact_roundtrip_files": self.exact_roundtrip_files,
            "roundtrip_failures": self.roundtrip_failures,
            "fragmented_segments": [segment.as_dict() for segment in self.fragmented_segments],
        }


def load_tokenizer(path: Path | None = None) -> AionTokenizer:
    """Load Aion's standard Hugging Face ByteLevel-BPE tokenizer JSON."""

    tokenizer_path = Path(path) if path is not None else STANDARD_TOKENIZER_PATH
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            "Standard-Tokenizer fehlt: "
            f"{tokenizer_path}. Erstelle ihn zuerst mit "
            "`python -m aion.cli train-tokenizer --input <trainingsdatei>` "
            "oder waehle eine vorhandene tokenizer.json."
        )
    return HfTokenizerAdapter.from_file(tokenizer_path)


def train_bpe_tokenizer(
    files: list[Path],
    output: Path,
    *,
    vocab_size: int = 32_000,
    min_frequency: int = 2,
    max_token_length: int = 64,
    show_progress: bool = True,
    limit_alphabet: int | None = None,
) -> HfTokenizerAdapter:
    """Train and save a BPE tokenizer following the HF quicktour pipeline.

    Aion uses ByteLevel pre-tokenization/decoding so generated text can be
    decoded without artificial spaces inside words.
    """

    if vocab_size < len(AION_SPECIAL_TOKENS) + 8:
        raise ValueError("vocab_size ist zu klein fuer Aion-Spezialtokens.")
    if min_frequency < 1:
        raise ValueError("min_frequency muss mindestens 1 sein.")
    if max_token_length < 1:
        raise ValueError("max_token_length muss mindestens 1 sein.")
    if limit_alphabet is not None and limit_alphabet < BYTE_LEVEL_ALPHABET_SIZE:
        raise ValueError(
            "limit_alphabet muss bei ByteLevel-BPE mindestens "
            f"{BYTE_LEVEL_ALPHABET_SIZE} sein oder leer bleiben."
        )
    if not files:
        raise ValueError("Mindestens eine Trainingsdatei fuer den Tokenizer ist noetig.")

    paths = [path.expanduser() for path in files]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Tokenizer-Trainingsdatei fehlt: " + ", ".join(map(str, missing)))

    try:
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
        from tokenizers.trainers import BpeTrainer

        from tokenizers import Tokenizer
    except Exception as exc:  # pragma: no cover - dependency is installed in normal runtime
        raise RuntimeError(
            "HF Tokenizers ist nicht installiert. Installiere: python -m pip install tokenizers"
        ) from exc

    tokenizer = Tokenizer(BPE(unk_token=AION_UNK_TOKEN))
    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer_kwargs = {
        "vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "show_progress": show_progress,
        "special_tokens": list(AION_SPECIAL_TOKENS),
        "initial_alphabet": ByteLevelPreTokenizer.alphabet(),
        "max_token_length": max_token_length,
    }
    if limit_alphabet is not None:
        trainer_kwargs["limit_alphabet"] = limit_alphabet
    trainer = BpeTrainer(**trainer_kwargs)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.train([str(path) for path in paths], trainer)
    tokenizer.save(str(output))
    return HfTokenizerAdapter.from_file(output)


def inspect_tokenizer_raw_text(
    tokenizer: AionTokenizer,
    files: list[Path],
    *,
    max_chars_per_file: int = DEFAULT_TOKENIZER_INSPECTION_CHARS,
    rare_segment_limit: int = DEFAULT_RARE_SEGMENT_LIMIT,
    rare_segment_max_chars: int = DEFAULT_RARE_SEGMENT_MAX_CHARS,
) -> TokenizerInspectionReport:
    """Measure raw UTF-8 tokenization without word pre-segmentation or mutation."""

    if max_chars_per_file < 1:
        raise ValueError("max_chars_per_file muss mindestens 1 sein.")
    if rare_segment_limit < 0:
        raise ValueError("rare_segment_limit darf nicht negativ sein.")
    if rare_segment_max_chars < 1:
        raise ValueError("rare_segment_max_chars muss mindestens 1 sein.")
    if not files:
        raise ValueError("Mindestens eine Datei fuer die Tokenizer-Pruefung ist noetig.")

    paths = tuple(path.expanduser() for path in files)
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Tokenizer-Pruefdatei fehlt: " + ", ".join(map(str, missing)))

    sampled_characters = 0
    sampled_tokens = 0
    sampled_segments = 0
    unknown_tokens = 0
    exact_roundtrip_files = 0
    roundtrip_failures = 0
    fragmented_segments: list[TokenizerFragmentSample] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            text = handle.read(max_chars_per_file)
        token_ids = tokenizer.encode(text)
        sampled_characters += len(text)
        sampled_tokens += len(token_ids)
        unknown_tokens += sum(token_id == tokenizer.unk_token_id for token_id in token_ids)
        if tokenizer.decode(token_ids) == text:
            exact_roundtrip_files += 1
        else:
            roundtrip_failures += 1
        for match in re.finditer(r"\S+", text):
            segment = match.group(0)
            sampled_segments += 1
            segment_ids = tokenizer.encode(segment)
            segment_unknowns = sum(token_id == tokenizer.unk_token_id for token_id in segment_ids)
            if len(segment_ids) <= 1 and segment_unknowns == 0:
                continue
            sample_text = segment[:rare_segment_max_chars]
            sample = TokenizerFragmentSample(
                source_file=path,
                start_character=match.start(),
                text=sample_text,
                character_count=len(segment),
                token_count=len(segment_ids),
                unknown_tokens=segment_unknowns,
                truncated=len(segment) > len(sample_text),
            )
            _keep_top_fragment_sample(fragmented_segments, sample, rare_segment_limit)

    tokenizer_path = (
        tokenizer.path if isinstance(tokenizer, HfTokenizerAdapter) else Path("<custom>")
    )
    return TokenizerInspectionReport(
        tokenizer_path=tokenizer_path,
        source_files=paths,
        max_chars_per_file=max_chars_per_file,
        rare_segment_limit=rare_segment_limit,
        rare_segment_max_chars=rare_segment_max_chars,
        sampled_characters=sampled_characters,
        sampled_tokens=sampled_tokens,
        sampled_segments=sampled_segments,
        unknown_tokens=unknown_tokens,
        exact_roundtrip_files=exact_roundtrip_files,
        roundtrip_failures=roundtrip_failures,
        fragmented_segments=tuple(
            sorted(fragmented_segments, key=_fragment_sort_key, reverse=True)
        ),
    )


def _fragment_sort_key(sample: TokenizerFragmentSample) -> tuple[int, float, int]:
    return (sample.token_count, sample.tokens_per_character, sample.character_count)


def _keep_top_fragment_sample(
    samples: list[TokenizerFragmentSample],
    sample: TokenizerFragmentSample,
    limit: int,
) -> None:
    if limit == 0:
        return
    if len(samples) < limit:
        samples.append(sample)
        return
    weakest_index, weakest = min(
        enumerate(samples),
        key=lambda indexed: _fragment_sort_key(indexed[1]),
    )
    if _fragment_sort_key(sample) > _fragment_sort_key(weakest):
        samples[weakest_index] = sample


def format_tokenizer_inspection(report: TokenizerInspectionReport) -> str:
    """Format the raw-text inspection for CLI and GUI process logs."""

    summary = (
        "Tokenizer-Pruefung: "
        f"chars={report.sampled_characters:,} tokens={report.sampled_tokens:,} "
        f"segments={report.sampled_segments:,} "
        f"tokens_per_char={report.tokens_per_character:.4f} "
        f"unk={report.unknown_tokens:,} unk_share={report.unknown_token_share:.4%} "
        f"roundtrip_ok={report.exact_roundtrip_files}/{len(report.source_files)} "
        f"roundtrip_failures={report.roundtrip_failures} "
        f"fragmented_segments={len(report.fragmented_segments)}"
    )
    if not report.fragmented_segments:
        return summary

    preview = []
    for segment in report.fragmented_segments[:5]:
        text = segment.text + ("..." if segment.truncated else "")
        preview.append(
            f"{text!r} tokens={segment.token_count} "
            f"chars={segment.character_count} "
            f"tpc={segment.tokens_per_character:.3f}"
        )
    return summary + "\nTop-fragmentierte Segmente: " + "; ".join(preview)


def write_tokenizer_inspection_report(report: TokenizerInspectionReport, output: Path) -> Path:
    """Persist an inspection result as readable JSON without changing the tokenizer."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def checkpoint_tokenizer_path(checkpoint: Path) -> Path:
    return checkpoint.parent / "tokenizer.json"


def tokenizer_path_from_checkpoint_payload(
    checkpoint: Path,
    payload: dict[str, object],
) -> Path | None:
    """Resolve tokenizer location saved next to or inside a checkpoint payload."""

    sidecar = checkpoint_tokenizer_path(checkpoint)
    if sidecar.exists():
        return sidecar

    train_config = payload.get("train_config")
    if isinstance(train_config, dict):
        raw_path = train_config.get("tokenizer_path")
        if isinstance(raw_path, str) and raw_path:
            path = Path(raw_path)
            if path.exists():
                return path
    return None


def load_tokenizer_for_checkpoint(
    checkpoint: Path,
    payload: dict[str, object],
) -> AionTokenizer:
    tokenizer_path = tokenizer_path_from_checkpoint_payload(checkpoint, payload)
    if tokenizer_path is None:
        raise FileNotFoundError(
            "Checkpoint enthaelt keinen Aion-Tokenizer. Alte Checkpoints "
            "ohne Standard-Tokenizer werden nicht mehr fortgesetzt; trainiere einen "
            "Standard-ByteLevel-BPE-Tokenizer und starte ein neues Modell."
        )
    return load_tokenizer(tokenizer_path)


def copy_tokenizer_to_checkpoint_dir(tokenizer_path: Path, checkpoint_dir: Path) -> Path:
    """Copy a trained tokenizer beside checkpoints so resumes stay portable."""

    destination = checkpoint_dir / "tokenizer.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = tokenizer_path.expanduser()
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    return destination
