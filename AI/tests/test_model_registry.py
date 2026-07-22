from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import get_type_hints

import pytest

from aion.model_registry import (
    ModelId,
    ModelRecord,
    archive_model_record,
    create_model_record,
    load_archived_model_registry,
    load_model_registry,
    mark_training_finished,
    mark_training_started,
    model_summary,
    refresh_record_from_checkpoint,
    rename_model_record,
    unique_model_id,
)


def test_model_registry_creates_and_renames_model(tmp_path: Path) -> None:
    record = create_model_record(tmp_path, "Aion 1")

    assert record.id == "aion-1"
    assert Path(record.checkpoint_dir).exists()
    assert Path(record.control_dir).exists()
    assert load_model_registry(tmp_path)[0].name == "Aion 1"

    renamed = rename_model_record(tmp_path, record.id, "Aion Forschung")

    assert renamed.id == record.id
    assert renamed.name == "Aion Forschung"
    assert record.name == "Aion 1"


def test_model_record_is_immutable(tmp_path: Path) -> None:
    record = create_model_record(tmp_path, "Aion Stabil")

    with pytest.raises(FrozenInstanceError):
        record.status = "training"  # type: ignore[misc]


def test_model_id_newtype_is_static_only(tmp_path: Path) -> None:
    model_id = unique_model_id(tmp_path, "Aion 1")

    assert model_id == "aion-1"
    assert type(model_id) is str
    assert get_type_hints(ModelRecord)["id"] is ModelId


def test_model_registry_refreshes_checkpoint_state(tmp_path: Path) -> None:
    record = create_model_record(tmp_path, "Aion 2")
    state_path = Path(record.checkpoint_dir) / "latest.json"
    state_path.write_text(
        '{"saved_at":"2026-05-20T12:00:00+00:00","step":12,"loss":0.5}',
        encoding="utf-8",
    )

    refreshed = refresh_record_from_checkpoint(record)

    assert refreshed.last_step == 12
    assert refreshed.last_loss == 0.5
    assert refreshed.last_checkpoint_at == "2026-05-20T12:00:00+00:00"
    assert record.last_step == 0


def test_model_registry_marks_training_lifecycle(tmp_path: Path) -> None:
    record = create_model_record(tmp_path, "Aion 3")
    started = mark_training_started(tmp_path, record.id)

    assert started.status == "training"
    assert started.total_runs == 1

    state_path = Path(started.checkpoint_dir) / "latest.json"
    state_path.write_text(
        '{"saved_at":"2026-05-20T12:00:00+00:00","step":3,"loss":1.0}',
        encoding="utf-8",
    )
    finished = mark_training_finished(tmp_path, record.id, target_steps=10, exit_code=0)

    assert finished.status == "pausiert"
    assert "Aion 3" in model_summary(finished)


def test_model_registry_archives_model(tmp_path: Path) -> None:
    record = create_model_record(tmp_path, "Aion Alt")
    checkpoint = Path(record.checkpoint_dir) / "latest.pt"
    checkpoint.write_bytes(b"checkpoint")

    archived = archive_model_record(tmp_path, record.id)

    assert archived.status == "archiviert"
    assert load_model_registry(tmp_path) == []
    assert load_archived_model_registry(tmp_path)[0].id == record.id
    assert Path(archived.checkpoint_dir, "latest.pt").exists()
