from __future__ import annotations

from pathlib import Path

from aion.training_plots import (
    build_training_plot_series,
    format_training_plot_summary,
    normalize_plot_values,
)


def test_build_training_plot_series_reads_finite_metric_lines(tmp_path: Path) -> None:
    history = tmp_path / "trainer_metrics.jsonl"
    history.write_text(
        '{"step": 1, "loss": 2.0, "tok_s": 10.0, "ram_gb": 0.5}\n'
        '{"step": 2, "loss": 1.5, "eval_loss": 1.4, "tok_s": 12.0, "moe_util": 0.75}\n'
        '{"step": 3, "loss": "inf", "tok_s": false}\n',
        encoding="utf-8",
    )

    series = {item.metric: item for item in build_training_plot_series(tmp_path)}

    assert series["loss"].steps == (1.0, 2.0)
    assert series["loss"].values == (2.0, 1.5)
    assert series["eval_loss"].values == (1.4,)
    assert series["tok_s"].values == (10.0, 12.0)
    assert series["ram_gb"].values == (0.5,)
    assert series["moe_util"].values == (0.75,)


def test_format_training_plot_summary_reports_plot_ready_series(tmp_path: Path) -> None:
    (tmp_path / "trainer_metrics.jsonl").write_text(
        '{"step": 10, "loss": 3.0}\n{"step": 20, "loss": 2.0}\n',
        encoding="utf-8",
    )

    summary = format_training_plot_summary(build_training_plot_series(tmp_path))

    assert "Plot-Daten fuer Trainingsmetriken:" in summary
    assert "Train Loss: punkte=2 step=10->20" in summary
    assert "trend=fallend" in summary


def test_format_training_plot_summary_handles_missing_history() -> None:
    assert (
        format_training_plot_summary([])
        == "Trainingsmetriken: keine plotbaren Werte in trainer_metrics.jsonl."
    )


def test_normalize_plot_values_scales_curves_without_losing_flat_series() -> None:
    assert normalize_plot_values((2.0, 1.5, 1.0)) == (1.0, 0.5, 0.0)
    assert normalize_plot_values((4.0, 4.0)) == (0.5, 0.5)
    assert normalize_plot_values(()) == ()
