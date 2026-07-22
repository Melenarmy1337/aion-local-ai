from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from aion.evaluation import TRAINING_HISTORY_FILE, load_metric_history

DEFAULT_TRAINING_PLOT_METRICS = (
    "loss",
    "eval_loss",
    "tok_s",
    "ram_gb",
    "moe_util",
)

TRAINING_PLOT_LABELS = {
    "loss": "Train Loss",
    "eval_loss": "Eval Loss",
    "tok_s": "Tokens/s",
    "ram_gb": "RAM GB",
    "moe_util": "MoE Util",
}


@dataclass(frozen=True, slots=True)
class TrainingPlotSeries:
    metric: str
    label: str
    steps: tuple[float, ...]
    values: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "label": self.label,
            "steps": list(self.steps),
            "values": list(self.values),
        }


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def build_training_plot_series(
    checkpoint_dir: Path,
    *,
    metrics: Sequence[str] = DEFAULT_TRAINING_PLOT_METRICS,
) -> list[TrainingPlotSeries]:
    history = load_metric_history(checkpoint_dir / TRAINING_HISTORY_FILE)
    series: list[TrainingPlotSeries] = []
    for metric in metrics:
        steps: list[float] = []
        values: list[float] = []
        for event in history:
            step = _finite_number(event.get("step"))
            value = _finite_number(event.get(metric))
            if step is None or value is None:
                continue
            steps.append(step)
            values.append(value)
        if values:
            series.append(
                TrainingPlotSeries(
                    metric=metric,
                    label=TRAINING_PLOT_LABELS.get(metric, metric),
                    steps=tuple(steps),
                    values=tuple(values),
                )
            )
    return series


def normalize_plot_values(values: Sequence[float]) -> tuple[float, ...]:
    if not values:
        return ()
    minimum = min(values)
    maximum = max(values)
    if maximum == minimum:
        return tuple(0.5 for _ in values)
    scale = maximum - minimum
    return tuple((value - minimum) / scale for value in values)


def _trend(first: float, last: float) -> str:
    if last < first:
        return "fallend"
    if last > first:
        return "steigend"
    return "gleich"


def format_training_plot_summary(series: Sequence[TrainingPlotSeries]) -> str:
    if not series:
        return "Trainingsmetriken: keine plotbaren Werte in trainer_metrics.jsonl."

    lines = ["Plot-Daten fuer Trainingsmetriken:"]
    for item in series:
        first = item.values[0]
        last = item.values[-1]
        lines.append(
            f"- {item.label}: punkte={len(item.values)} "
            f"step={item.steps[0]:.0f}->{item.steps[-1]:.0f} "
            f"start={first:.4g} aktuell={last:.4g} trend={_trend(first, last)}"
        )
    return "\n".join(lines)
