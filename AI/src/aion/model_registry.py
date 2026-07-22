from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NewType

ModelId = NewType("ModelId", str)


@dataclass(frozen=True, slots=True)
class ModelRecord:
    id: ModelId
    name: str
    model_dir: str
    checkpoint_dir: str
    control_dir: str
    created_at: str
    updated_at: str
    first_started_at: str | None = None
    last_started_at: str | None = None
    last_finished_at: str | None = None
    last_checkpoint_at: str | None = None
    last_step: int = 0
    last_loss: float | None = None
    total_runs: int = 0
    status: str = "neu"
    notes: str = ""

    @property
    def latest_checkpoint(self) -> Path:
        return Path(self.checkpoint_dir) / "latest.pt"

    @property
    def latest_state(self) -> Path:
        return Path(self.checkpoint_dir) / "latest.json"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def slugify_model_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return cleaned or "aion-model"


def registry_path(models_root: Path) -> Path:
    return models_root / "models.json"


def _record_from_dict(data: dict[str, Any]) -> ModelRecord:
    defaults = {
        "first_started_at": None,
        "last_started_at": None,
        "last_finished_at": None,
        "last_checkpoint_at": None,
        "last_step": 0,
        "last_loss": None,
        "total_runs": 0,
        "status": "neu",
        "notes": "",
    }
    merged = {**defaults, **data}
    merged["id"] = ModelId(str(merged["id"]))
    return ModelRecord(**merged)


def load_model_registry(models_root: Path) -> list[ModelRecord]:
    path = registry_path(models_root)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("models", payload if isinstance(payload, list) else [])
    return [_record_from_dict(record) for record in records]


def save_model_registry(models_root: Path, records: list[ModelRecord]) -> None:
    models_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": utc_now(),
        "models": [asdict(record) for record in records],
    }
    registry_path(models_root).write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def unique_model_id(models_root: Path, name: str) -> ModelId:
    base = slugify_model_name(name)
    used = {str(record.id) for record in load_model_registry(models_root)}
    if base not in used:
        return ModelId(base)
    index = 2
    while f"{base}-{index}" in used:
        index += 1
    return ModelId(f"{base}-{index}")


def create_model_record(models_root: Path, name: str) -> ModelRecord:
    records = load_model_registry(models_root)
    model_id = unique_model_id(models_root, name)
    model_dir = models_root / model_id
    now = utc_now()
    record = ModelRecord(
        id=model_id,
        name=name.strip() or model_id,
        model_dir=str(model_dir),
        checkpoint_dir=str(model_dir / "checkpoints"),
        control_dir=str(model_dir / "control"),
        created_at=now,
        updated_at=now,
    )
    Path(record.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(record.control_dir).mkdir(parents=True, exist_ok=True)
    records.append(record)
    save_model_registry(models_root, records)
    return record


def update_model_record(models_root: Path, updated: ModelRecord) -> ModelRecord:
    records = load_model_registry(models_root)
    refreshed = replace(updated, updated_at=utc_now())
    for index, record in enumerate(records):
        if record.id == refreshed.id:
            records[index] = refreshed
            save_model_registry(models_root, records)
            return refreshed
    records.append(refreshed)
    save_model_registry(models_root, records)
    return refreshed


def find_model_record(models_root: Path, model_id: str) -> ModelRecord | None:
    for record in load_model_registry(models_root):
        if record.id == model_id:
            return record
    return None


def rename_model_record(models_root: Path, model_id: str, new_name: str) -> ModelRecord:
    record = find_model_record(models_root, model_id)
    if record is None:
        raise ValueError(f"Modell nicht gefunden: {model_id}")
    return update_model_record(
        models_root,
        replace(record, name=new_name.strip() or record.name),
    )


def archive_model_record(models_root: Path, model_id: str) -> ModelRecord:
    records = load_model_registry(models_root)
    record_index = next(
        (index for index, record in enumerate(records) if record.id == model_id),
        None,
    )
    if record_index is None:
        raise ValueError(f"Modell nicht gefunden: {model_id}")

    record = records.pop(record_index)
    archive_root = models_root / "_archiviert"
    archive_root.mkdir(parents=True, exist_ok=True)
    timestamp = re.sub(r"[^0-9TZ]+", "-", utc_now()).strip("-")
    archive_dir = archive_root / f"{record.id}-{timestamp}"
    suffix = 2
    while archive_dir.exists():
        archive_dir = archive_root / f"{record.id}-{timestamp}-{suffix}"
        suffix += 1

    model_dir = Path(record.model_dir)
    if model_dir.exists():
        model_dir.rename(archive_dir)
    else:
        archive_dir.mkdir(parents=True, exist_ok=True)

    archived_record = replace(
        record,
        model_dir=str(archive_dir),
        checkpoint_dir=str(archive_dir / "checkpoints"),
        control_dir=str(archive_dir / "control"),
        status="archiviert",
        updated_at=utc_now(),
    )

    save_model_registry(models_root, records)
    archived = load_archived_model_registry(models_root)
    archived.append(archived_record)
    save_archived_model_registry(models_root, archived)
    return archived_record


def archived_registry_path(models_root: Path) -> Path:
    return models_root / "_archiviert" / "models_archiv.json"


def load_archived_model_registry(models_root: Path) -> list[ModelRecord]:
    path = archived_registry_path(models_root)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("models", payload if isinstance(payload, list) else [])
    return [_record_from_dict(record) for record in records]


def save_archived_model_registry(models_root: Path, records: list[ModelRecord]) -> None:
    archive_root = models_root / "_archiviert"
    archive_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": utc_now(),
        "models": [asdict(record) for record in records],
    }
    archived_registry_path(models_root).write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def refresh_record_from_checkpoint(record: ModelRecord) -> ModelRecord:
    state_path = record.latest_state
    if not state_path.exists():
        return record
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return record
    loss = state.get("loss")
    return replace(
        record,
        last_checkpoint_at=state.get("saved_at") or record.last_checkpoint_at,
        last_step=int(state.get("step") or record.last_step or 0),
        last_loss=float(loss) if isinstance(loss, (int, float)) else record.last_loss,
        updated_at=utc_now(),
    )


def mark_training_started(models_root: Path, model_id: str) -> ModelRecord:
    record = find_model_record(models_root, model_id)
    if record is None:
        raise ValueError(f"Modell nicht gefunden: {model_id}")
    now = utc_now()
    started = replace(
        record,
        first_started_at=record.first_started_at or now,
        last_started_at=now,
        total_runs=record.total_runs + 1,
        status="training",
        updated_at=now,
    )
    return update_model_record(models_root, started)


def mark_training_finished(
    models_root: Path,
    model_id: str,
    *,
    target_steps: int | None,
    exit_code: int,
) -> ModelRecord:
    record = find_model_record(models_root, model_id)
    if record is None:
        raise ValueError(f"Modell nicht gefunden: {model_id}")
    record = refresh_record_from_checkpoint(record)
    if exit_code != 0:
        status = "fehler"
    elif target_steps is not None and record.last_step >= target_steps:
        status = "fertig"
    else:
        status = "pausiert"
    finished = replace(record, last_finished_at=utc_now(), status=status)
    return update_model_record(models_root, finished)


def model_summary(record: ModelRecord) -> str:
    checkpoint = record.latest_checkpoint
    return (
        f"{record.name} [{record.status}]\n"
        f"ID: {record.id}\n"
        f"Erstellt: {record.created_at}\n"
        f"Erster Start: {record.first_started_at or '-'}\n"
        f"Letzter Start: {record.last_started_at or '-'}\n"
        f"Letzter Abschluss: {record.last_finished_at or '-'}\n"
        f"Letzter Checkpoint: {record.last_checkpoint_at or '-'}\n"
        f"Step: {record.last_step}\n"
        f"Loss: {record.last_loss if record.last_loss is not None else '-'}\n"
        f"Runs: {record.total_runs}\n"
        f"Checkpoint: {checkpoint}\n"
        f"Checkpoint vorhanden: {'ja' if checkpoint.exists() else 'nein'}"
    )
