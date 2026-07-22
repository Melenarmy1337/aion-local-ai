from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

type DataFilesSpec = str | list[str] | dict[str, str | list[str]]


@dataclass(frozen=True, slots=True)
class ImportReport:
    """Summary for imported external training data."""

    output_path: Path
    written_items: int
    written_chars: int
    source: str


def _value_to_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        if "content" in value:
            return _value_to_text(value["content"])
        if "text" in value:
            return _value_to_text(value["text"])
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, list):
        parts = [_value_to_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    return str(value).strip()


def extract_dataset_text(row: Mapping[str, object], text_columns: list[str] | None = None) -> str:
    """Extract useful text from common Hugging Face dataset row shapes."""

    selected_columns = [column for column in (text_columns or []) if column]
    if selected_columns:
        parts = [_value_to_text(row.get(column)) for column in selected_columns]
        return "\n".join(part for part in parts if part).strip()

    preferred = (
        "text",
        "content",
        "prompt",
        "completion",
        "response",
        "question",
        "answer",
        "instruction",
        "input",
        "output",
        "messages",
        "conversations",
    )
    parts = [_value_to_text(row[key]) for key in preferred if key in row]
    if parts:
        return "\n".join(part for part in parts if part).strip()

    fallback = [_value_to_text(value) for value in row.values()]
    return "\n".join(part for part in fallback if part).strip()


def _resolve_token(token: str | None, token_env: str | None) -> str | None:
    if token:
        return token
    if token_env:
        return os.environ.get(token_env)
    return None


def _parse_data_files_value(value: str) -> str | list[str]:
    paths = [item.strip() for item in value.split(",") if item.strip()]
    if not paths:
        raise ValueError("data_files enthaelt einen leeren Pfad.")
    return paths[0] if len(paths) == 1 else paths


def _validate_data_files_value(value: object) -> str | list[str]:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("data_files darf nicht leer sein.")
        return value
    if isinstance(value, list):
        paths = [item for item in value if isinstance(item, str) and item.strip()]
        if len(paths) != len(value) or not paths:
            raise ValueError("data_files-Liste darf nur nicht-leere Strings enthalten.")
        return paths
    raise ValueError("data_files muss String, Liste oder Split-Mapping sein.")


def _validate_data_files_spec(value: object) -> DataFilesSpec:
    if isinstance(value, str | list):
        return _validate_data_files_value(value)
    if isinstance(value, dict):
        parsed: dict[str, str | list[str]] = {}
        for split, files in value.items():
            if not isinstance(split, str) or not split.strip():
                raise ValueError("data_files-Splitnamen muessen nicht-leere Strings sein.")
            parsed[split.strip()] = _validate_data_files_value(files)
        if not parsed:
            raise ValueError("data_files-Mapping darf nicht leer sein.")
        return parsed
    raise ValueError("data_files muss String, Liste oder Split-Mapping sein.")


def parse_data_files_spec(spec: str | DataFilesSpec | None) -> DataFilesSpec | None:
    if spec is None:
        return None
    if not isinstance(spec, str):
        return _validate_data_files_spec(spec)

    cleaned = spec.strip()
    if not cleaned:
        return None
    if cleaned[0] in "[{":
        try:
            parsed_json = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"data_files ist kein gueltiges JSON: {exc}") from exc
        return _validate_data_files_spec(parsed_json)

    entries = [entry.strip() for entry in cleaned.split(";") if entry.strip()]
    if not entries:
        return None
    if any("=" in entry for entry in entries):
        mapping: dict[str, str | list[str]] = {}
        for entry in entries:
            if "=" not in entry:
                raise ValueError(
                    "data_files nutzt Split-Mapping; jeder Eintrag braucht split=pfad."
                )
            split, value = entry.split("=", 1)
            split = split.strip()
            if not split:
                raise ValueError("data_files-Splitname darf nicht leer sein.")
            mapping[split] = _parse_data_files_value(value)
        return mapping
    if len(entries) > 1:
        return entries
    return entries[0]


def download_huggingface_dataset(
    dataset_name: str,
    output_path: Path,
    *,
    split: str = "train",
    config_name: str | None = None,
    data_files: str | DataFilesSpec | None = None,
    data_dir: str | None = None,
    revision: str | None = None,
    json_field: str | None = None,
    text_columns: list[str] | None = None,
    max_rows: int | None = None,
    skip_rows: int = 0,
    shuffle_buffer: int | None = None,
    shuffle_seed: int | None = None,
    token: str | None = None,
    token_env: str | None = "HF_TOKEN",
    streaming: bool = False,
) -> ImportReport:
    """Download a Hugging Face dataset split and export it as plain UTF-8 text."""

    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows muss groesser als 0 sein.")
    if skip_rows < 0:
        raise ValueError("skip_rows darf nicht negativ sein.")
    if shuffle_buffer is not None and shuffle_buffer <= 0:
        raise ValueError("shuffle_buffer muss groesser als 0 sein.")
    if shuffle_seed is not None and shuffle_seed < 0:
        raise ValueError("shuffle_seed darf nicht negativ sein.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging-Face-Datasets benoetigt das Paket `datasets`. "
            "Installiere die Projekt-Abhaengigkeiten in der lokalen Python-3.14-Runtime."
        ) from exc

    load_kwargs: dict[str, object] = {
        "split": split,
        "streaming": streaming,
        "token": _resolve_token(token, token_env),
    }
    parsed_data_files = parse_data_files_spec(data_files)
    if parsed_data_files is not None:
        load_kwargs["data_files"] = parsed_data_files
    if data_dir:
        load_kwargs["data_dir"] = data_dir
    if revision:
        load_kwargs["revision"] = revision
    if json_field:
        load_kwargs["field"] = json_field
    load_args = (dataset_name, config_name) if config_name else (dataset_name,)
    dataset = load_dataset(*load_args, **load_kwargs)
    if shuffle_buffer is not None:
        if not hasattr(dataset, "shuffle"):
            raise RuntimeError("Dieses Dataset unterstuetzt kein Shuffle.")
        dataset = dataset.shuffle(buffer_size=shuffle_buffer, seed=shuffle_seed)
    if skip_rows and streaming and hasattr(dataset, "skip"):
        dataset = dataset.skip(skip_rows)
        skip_rows = 0
    if max_rows is not None and streaming and hasattr(dataset, "take"):
        dataset = dataset.take(max_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rows: Iterable[Mapping[str, object]] = dataset
    with output_path.open("w", encoding="utf-8") as handle:
        for row_index, row in enumerate(rows):
            if row_index < skip_rows:
                continue
            text = extract_dataset_text(row, text_columns)
            if not text:
                continue
            written += 1
            if written > 1:
                handle.write("\n\n")
            handle.write(f"=== HF_SAMPLE {written}: {dataset_name}/{split} ===\n\n{text}")
            if max_rows is not None and written >= max_rows:
                break
        if written:
            handle.write("\n")
    return ImportReport(
        output_path=output_path,
        written_items=written,
        written_chars=output_path.stat().st_size,
        source=f"huggingface:{dataset_name}:{split}",
    )


def download_web_source(
    url: str,
    output_path: Path,
    *,
    user_agent: str = "AionLocalAI/0.1",
    bearer_token: str | None = None,
    bearer_token_env: str | None = None,
    timeout_seconds: int = 120,
) -> ImportReport:
    """Download one URL to a local file for later source preparation."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    token = _resolve_token(bearer_token, bearer_token_env)
    headers = {"User-Agent": user_agent}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout_seconds) as response:
        data = response.read()
    output_path.write_bytes(data)
    return ImportReport(
        output_path=output_path,
        written_items=1,
        written_chars=output_path.stat().st_size,
        source=url,
    )
