from __future__ import annotations

from pathlib import Path

import pytest

from aion.tensorboard_logging import (
    TensorBoardLogger,
    create_tensorboard_logger,
    default_tensorboard_log_dir,
    tensorboard_scalar_items,
    write_tensorboard_scalars,
)


class FakeWriter:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float | int, int | None]] = []
        self.flushed = False
        self.closed = False

    def add_scalar(self, tag: str, scalar_value: float | int, global_step: int | None) -> None:
        self.scalars.append((tag, scalar_value, global_step))

    def flush(self) -> None:
        self.flushed = True

    def close(self) -> None:
        self.closed = True


def test_default_tensorboard_log_dir_is_checkpoint_local() -> None:
    assert default_tensorboard_log_dir(Path("models/test/checkpoints")) == Path(
        "models/test/checkpoints/tensorboard"
    )


def test_tensorboard_scalar_items_maps_known_training_metrics() -> None:
    items = tensorboard_scalar_items(
        {
            "split": "train",
            "step": 12,
            "loss": 1.5,
            "learning_rate": 0.0003,
            "eval_ppl": 42.0,
            "eval_train_loss_gap": 0.2,
            "run_tokens_seen": 4_096,
            "run_token_progress": 0.5,
            "moe_util": 0.75,
            "ignored_inf": float("inf"),
            "ignored_text": "x",
        }
    )

    assert ("Loss/train", 1.5) in items
    assert ("LearningRate/train", 0.0003) in items
    assert ("Perplexity/eval", 42.0) in items
    assert ("Loss/eval_train_gap", 0.2) in items
    assert ("Scale/run_tokens_seen", 4_096) in items
    assert ("Scale/run_token_progress", 0.5) in items
    assert ("MoE/utilization", 0.75) in items
    assert all(tag != "Metrics/ignored_inf" for tag, _ in items)
    assert all(tag != "Metrics/ignored_text" for tag, _ in items)


def test_write_tensorboard_scalars_uses_step_for_all_scalars() -> None:
    writer = FakeWriter()

    write_tensorboard_scalars(writer, {"step": 7, "loss": 2.0, "ram_gb": 1.25})

    assert writer.scalars == [
        ("Loss/train", 2.0, 7),
        ("Resources/ram_gb", 1.25, 7),
    ]


def test_tensorboard_logger_noops_when_disabled(tmp_path: Path) -> None:
    logger = create_tensorboard_logger(
        enabled=False,
        log_dir=tmp_path / "runs",
        checkpoint_dir=tmp_path / "checkpoints",
    )

    logger.add_metrics({"step": 1, "loss": 1.0})
    logger.flush()
    logger.close()

    assert not (tmp_path / "runs").exists()


def test_tensorboard_logger_forwards_flush_and_close() -> None:
    writer = FakeWriter()
    logger = TensorBoardLogger(writer=writer, log_dir=Path("runs"))

    logger.add_metrics({"step": 3, "loss": 0.9})
    logger.flush()
    logger.close()

    assert writer.scalars == [("Loss/train", 0.9, 3)]
    assert writer.flushed
    assert writer.closed


def test_tensorboard_import_error_is_clear(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import aion.tensorboard_logging as tb

    def fail_import() -> type[object]:
        raise RuntimeError("missing tensorboard")

    monkeypatch.setattr(tb, "_summary_writer_class", fail_import)

    with pytest.raises(RuntimeError, match="tensorboard"):
        create_tensorboard_logger(
            enabled=True,
            log_dir=tmp_path / "runs",
            checkpoint_dir=tmp_path / "checkpoints",
        )
