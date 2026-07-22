from pathlib import Path

import pytest

from aion.tokenizer import (
    BYTE_LEVEL_ALPHABET_SIZE,
    STANDARD_TOKENIZER_PATH,
    HfTokenizerAdapter,
    format_tokenizer_inspection,
    inspect_tokenizer_raw_text,
    load_tokenizer,
    train_bpe_tokenizer,
    write_tokenizer_inspection_report,
)


def test_load_tokenizer_requires_existing_standard_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Standard-Tokenizer"):
        load_tokenizer(tmp_path / "missing.json")


def test_train_bpe_tokenizer_roundtrip(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Hallo KI. Hallo Welt.\nEine kleine wissenschaftliche Trainingsdatei fuer Aion.\n",
        encoding="utf-8",
    )
    output = tmp_path / "tokenizer.json"

    tokenizer = train_bpe_tokenizer(
        [corpus],
        output,
        vocab_size=64,
        min_frequency=1,
        show_progress=False,
    )

    assert isinstance(tokenizer, HfTokenizerAdapter)
    assert output.exists()
    assert tokenizer.pad_token_id == 0
    assert tokenizer.bos_token_id == 1
    assert tokenizer.eos_token_id == 2
    assert tokenizer.unk_token_id == 3
    ids = tokenizer.encode("Hallo KI", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_token_id
    assert ids[-1] == tokenizer.eos_token_id
    assert "Hallo" in tokenizer.decode(ids)

    loaded = load_tokenizer(output)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.decode(loaded.encode("Hallo Welt")) == "Hallo Welt"


def test_train_bpe_tokenizer_rejects_too_small_alphabet_limit(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Aion Tokenizer\n", encoding="utf-8")

    with pytest.raises(ValueError, match="limit_alphabet"):
        train_bpe_tokenizer(
            [corpus],
            tmp_path / "tokenizer.json",
            vocab_size=512,
            min_frequency=1,
            limit_alphabet=BYTE_LEVEL_ALPHABET_SIZE - 1,
        )


def test_load_tokenizer_uses_standard_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Aion lernt einen Standard Tokenizer.\n", encoding="utf-8")
    output = tmp_path / STANDARD_TOKENIZER_PATH
    expected = train_bpe_tokenizer(
        [corpus],
        output,
        vocab_size=64,
        min_frequency=1,
        limit_alphabet=BYTE_LEVEL_ALPHABET_SIZE,
        show_progress=False,
    )

    monkeypatch.chdir(tmp_path)
    loaded = load_tokenizer()

    assert isinstance(loaded, HfTokenizerAdapter)
    assert loaded.path == expected.path
    assert loaded.decode(loaded.encode("Standard Tokenizer")) == "Standard Tokenizer"


def test_tokenizer_inspection_uses_raw_unicode_text_and_writes_report(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Hallo Welt\n日本語 und Emoji: 😀\n", encoding="utf-8")
    tokenizer = train_bpe_tokenizer(
        [corpus],
        tmp_path / "tokenizer.json",
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )

    report = inspect_tokenizer_raw_text(tokenizer, [corpus], max_chars_per_file=100)
    output = write_tokenizer_inspection_report(report, tmp_path / "inspection.json")

    assert report.sampled_characters == len(corpus.read_text(encoding="utf-8"))
    assert report.sampled_tokens > 0
    assert report.sampled_segments > 0
    assert report.unknown_tokens == 0
    assert report.exact_roundtrip_files == 1
    assert report.roundtrip_failures == 0
    assert "roundtrip_ok=1/1" in format_tokenizer_inspection(report)
    assert '"unknown_tokens": 0' in output.read_text(encoding="utf-8")


def test_tokenizer_inspection_validates_sample_size(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Aion\n", encoding="utf-8")
    tokenizer = train_bpe_tokenizer(
        [corpus],
        tmp_path / "tokenizer.json",
        vocab_size=64,
        min_frequency=1,
        show_progress=False,
    )

    with pytest.raises(ValueError, match="max_chars_per_file"):
        inspect_tokenizer_raw_text(tokenizer, [corpus], max_chars_per_file=0)


def test_tokenizer_inspection_reports_fragmented_rare_segments(tmp_path: Path) -> None:
    train_corpus = tmp_path / "train.txt"
    train_corpus.write_text("Hallo Welt normal normal\n", encoding="utf-8")
    tokenizer = train_bpe_tokenizer(
        [train_corpus],
        tmp_path / "tokenizer.json",
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )
    inspection_corpus = tmp_path / "inspect.txt"
    inspection_corpus.write_text(
        "Hallo Donaudampfschifffahrtsgesellschaftskapitaen\n",
        encoding="utf-8",
    )

    report = inspect_tokenizer_raw_text(
        tokenizer,
        [inspection_corpus],
        max_chars_per_file=200,
        rare_segment_limit=1,
        rare_segment_max_chars=20,
    )

    assert report.sampled_segments == 2
    assert len(report.fragmented_segments) == 1
    segment = report.fragmented_segments[0]
    assert segment.text == "Donaudampfschifffahr"
    assert segment.truncated is True
    assert segment.token_count > 1
    assert "fragmented_segments=1" in format_tokenizer_inspection(report)
    assert "Top-fragmentierte Segmente" in format_tokenizer_inspection(report)


def test_tokenizer_inspection_allows_disabling_fragment_report(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Aion SuperlangesKompositum\n", encoding="utf-8")
    tokenizer = train_bpe_tokenizer(
        [corpus],
        tmp_path / "tokenizer.json",
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )

    report = inspect_tokenizer_raw_text(
        tokenizer,
        [corpus],
        rare_segment_limit=0,
    )

    assert report.fragmented_segments == ()
