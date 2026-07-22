from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TENSORBOARD_SCALAR_TAGS: dict[str, str] = {
    "loss": "Loss/train",
    "train_loss": "Loss/train_final",
    "eval_loss": "Loss/eval",
    "best_eval_loss": "Loss/best_eval",
    "eval_ppl": "Perplexity/eval",
    "best_eval_ppl": "Perplexity/best_eval",
    "eval_train_loss_gap": "Loss/eval_train_gap",
    "learning_rate": "LearningRate/train",
    "elapsed_seconds": "Runtime/elapsed_seconds",
    "train_runtime": "Runtime/train_seconds",
    "ram_gb": "Resources/ram_gb",
    "run_tokens_seen": "Scale/run_tokens_seen",
    "run_token_progress": "Scale/run_token_progress",
    "run_tokens_per_total_parameter": "Scale/run_tokens_per_total_parameter",
    "run_tokens_per_active_parameter": "Scale/run_tokens_per_active_parameter",
    "moe_layers": "MoE/layers",
    "moe_routes": "MoE/routes",
    "moe_util": "MoE/utilization",
    "moe_dead": "MoE/dead_experts",
    "moe_max_share": "MoE/max_route_share",
    "moe_entropy": "MoE/router_entropy",
    "moe_top1": "MoE/router_top1_confidence",
    "moe_balance": "MoE/balance_loss",
    "moe_z": "MoE/router_z_loss",
}

_SKIP_SCALAR_KEYS = {"step", "train_steps"}


def default_tensorboard_log_dir(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "tensorboard"


def _as_finite_scalar(value: object) -> float | int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def _global_step(metrics: dict[str, object]) -> int | None:
    for key in ("step", "train_steps"):
        value = _as_finite_scalar(metrics.get(key))
        if value is not None:
            return int(value)
    return None


def tensorboard_scalar_items(metrics: dict[str, object]) -> list[tuple[str, float | int]]:
    items: list[tuple[str, float | int]] = []
    for key, value in metrics.items():
        if key in _SKIP_SCALAR_KEYS:
            continue
        scalar = _as_finite_scalar(value)
        if scalar is None:
            continue
        tag = TENSORBOARD_SCALAR_TAGS.get(key, f"Metrics/{key}")
        items.append((tag, scalar))
    return items


def write_tensorboard_scalars(writer: Any, metrics: dict[str, object]) -> None:
    step = _global_step(metrics)
    for tag, scalar in tensorboard_scalar_items(metrics):
        writer.add_scalar(tag, scalar, step)


def _summary_writer_class() -> type[Any]:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        raise RuntimeError(
            "TensorBoard Logging wurde angefordert, aber TensorBoard ist in dieser "
            "Runtime nicht verfuegbar. Installiere es mit: "
            ".\\python.bat -m pip install -e .[tensorboard]"
        ) from exc
    return SummaryWriter


@dataclass(slots=True)
class TensorBoardLogger:
    writer: Any | None = None
    log_dir: Path | None = None

    @property
    def enabled(self) -> bool:
        return self.writer is not None

    def add_metrics(self, metrics: dict[str, object]) -> None:
        if self.writer is None:
            return
        write_tensorboard_scalars(self.writer, metrics)

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


def create_tensorboard_logger(
    *,
    enabled: bool,
    log_dir: Path | None,
    checkpoint_dir: Path,
) -> TensorBoardLogger:
    if not enabled:
        return TensorBoardLogger()
    resolved_log_dir = log_dir or default_tensorboard_log_dir(checkpoint_dir)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    summary_writer = _summary_writer_class()
    return TensorBoardLogger(
        writer=summary_writer(log_dir=str(resolved_log_dir)),
        log_dir=resolved_log_dir,
    )
