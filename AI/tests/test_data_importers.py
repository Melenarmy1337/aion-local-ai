import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aion.data import TokenBlockDataset, read_training_text
from aion.importers import (
    download_huggingface_dataset,
    extract_dataset_text,
    parse_data_files_spec,
)


def test_read_training_text_can_slice_by_character_range(tmp_path: Path) -> None:
    data = tmp_path / "corpus.txt"
    data.write_text("alpha beta gamma delta", encoding="utf-8")

    assert read_training_text(data, start_char=6, max_chars=4) == "beta"


def test_read_training_text_rejects_empty_slice(tmp_path: Path) -> None:
    data = tmp_path / "corpus.txt"
    data.write_text("alpha", encoding="utf-8")

    with pytest.raises(ValueError, match="Ausschnitt"):
        read_training_text(data, start_char=99)


def test_token_block_dataset_can_stride_full_windows() -> None:
    dataset = TokenBlockDataset([0, 1, 2, 3, 4, 5, 6], context_length=2, stride=2)

    x0, y0 = dataset[0]
    x1, y1 = dataset[1]
    x_last, y_last = dataset[-1]

    assert len(dataset) == 3
    assert x0.tolist() == [0, 1]
    assert y0.tolist() == [1, 2]
    assert x1.tolist() == [2, 3]
    assert y1.tolist() == [3, 4]
    assert x_last.tolist() == [4, 5]
    assert y_last.tolist() == [5, 6]


def test_token_block_dataset_rejects_invalid_stride() -> None:
    with pytest.raises(ValueError, match="data_stride"):
        TokenBlockDataset([0, 1, 2], context_length=1, stride=0)


def test_extract_dataset_text_prefers_common_text_columns() -> None:
    row = {"id": 1, "text": "Guter Trainingssatz.", "meta": "ignore"}

    assert extract_dataset_text(row) == "Guter Trainingssatz."


def test_extract_dataset_text_can_use_explicit_columns() -> None:
    row = {"instruction": "Erklaere MoE.", "output": "MoE aktiviert nur wenige Experten."}

    assert extract_dataset_text(row, ["instruction", "output"]) == (
        "Erklaere MoE.\nMoE aktiviert nur wenige Experten."
    )


def test_extract_dataset_text_handles_chat_messages() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "Was ist Grounding?"},
            {"role": "assistant", "content": "Antworten anhand belegter Quellen."},
        ]
    }

    assert "Was ist Grounding?" in extract_dataset_text(row)
    assert "belegter Quellen" in extract_dataset_text(row)


def test_download_hf_dataset_streaming_uses_shuffle_skip_take(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []

    class FakeIterableDataset:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self.rows = rows

        def shuffle(
            self,
            *,
            buffer_size: int,
            seed: int | None = None,
        ) -> FakeIterableDataset:
            calls.append(("shuffle", {"buffer_size": buffer_size, "seed": seed}))
            return FakeIterableDataset(list(reversed(self.rows)))

        def skip(self, count: int) -> FakeIterableDataset:
            calls.append(("skip", count))
            return FakeIterableDataset(self.rows[count:])

        def take(self, count: int) -> FakeIterableDataset:
            calls.append(("take", count))
            return FakeIterableDataset(self.rows[:count])

        def __iter__(self):
            yield from self.rows

    def load_dataset(
        dataset_name: str,
        config_name: str | None,
        *,
        split: str,
        streaming: bool,
        token: str | None,
        data_files: str | None = None,
        data_dir: str | None = None,
        revision: str | None = None,
        field: str | None = None,
    ) -> FakeIterableDataset:
        calls.append(
            (
                "load",
                {
                    "dataset": dataset_name,
                    "config": config_name,
                    "split": split,
                    "streaming": streaming,
                    "token": token,
                    "data_files": data_files,
                    "data_dir": data_dir,
                    "revision": revision,
                    "field": field,
                },
            )
        )
        return FakeIterableDataset(
            [
                {"text": "eins"},
                {"text": "zwei"},
                {"text": "drei"},
                {"text": "vier"},
            ]
        )

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    output = tmp_path / "hf.txt"

    report = download_huggingface_dataset(
        "fake/corpus",
        output,
        split="train",
        config_name="demo",
        max_rows=2,
        skip_rows=1,
        shuffle_buffer=16,
        shuffle_seed=42,
        streaming=True,
        token="secret",
    )

    assert report.written_items == 2
    assert "HF_SAMPLE 1: fake/corpus/train" in output.read_text(encoding="utf-8")
    assert "drei" in output.read_text(encoding="utf-8")
    assert "zwei" in output.read_text(encoding="utf-8")
    assert calls == [
        (
            "load",
            {
                "dataset": "fake/corpus",
                "config": "demo",
                "split": "train",
                "streaming": True,
                "token": "secret",
                "data_files": None,
                "data_dir": None,
                "revision": None,
                "field": None,
            },
        ),
        ("shuffle", {"buffer_size": 16, "seed": 42}),
        ("skip", 1),
        ("take", 2),
    ]


def test_download_hf_dataset_validates_streaming_controls(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="skip_rows"):
        download_huggingface_dataset("fake/corpus", tmp_path / "hf.txt", skip_rows=-1)
    with pytest.raises(ValueError, match="shuffle_buffer"):
        download_huggingface_dataset("fake/corpus", tmp_path / "hf.txt", shuffle_buffer=0)
    with pytest.raises(ValueError, match="shuffle_seed"):
        download_huggingface_dataset("fake/corpus", tmp_path / "hf.txt", shuffle_seed=-1)


def test_parse_data_files_spec_supports_split_mapping_and_json() -> None:
    assert parse_data_files_spec("train=train.jsonl;validation=valid.jsonl") == {
        "train": "train.jsonl",
        "validation": "valid.jsonl",
    }
    assert parse_data_files_spec("train=a.jsonl,b.jsonl") == {
        "train": ["a.jsonl", "b.jsonl"],
    }
    assert parse_data_files_spec('{"train": "train.csv", "test": ["a.csv", "b.csv"]}') == {
        "train": "train.csv",
        "test": ["a.csv", "b.csv"],
    }
    assert parse_data_files_spec("a.csv;b.csv") == ["a.csv", "b.csv"]
    assert parse_data_files_spec("data/*.jsonl") == "data/*.jsonl"


def test_download_hf_dataset_passes_loading_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeDataset:
        def __iter__(self):
            yield {"text": "geladen"}

    def load_dataset(dataset_name: str, *args: str, **kwargs: object) -> FakeDataset:
        captured["dataset"] = dataset_name
        captured["config"] = args[0] if args else None
        captured.update(kwargs)
        return FakeDataset()

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    output = tmp_path / "hf.txt"

    report = download_huggingface_dataset(
        "json",
        output,
        split="train",
        data_files="train=train.jsonl;validation=valid.jsonl",
        data_dir="en",
        revision="main",
        json_field="data",
        max_rows=1,
    )

    assert report.written_items == 1
    assert captured["dataset"] == "json"
    assert captured["config"] is None
    assert captured["data_files"] == {
        "train": "train.jsonl",
        "validation": "valid.jsonl",
    }
    assert captured["data_dir"] == "en"
    assert captured["revision"] == "main"
    assert captured["field"] == "data"
