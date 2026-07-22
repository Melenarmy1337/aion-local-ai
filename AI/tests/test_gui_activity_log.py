from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QProcess, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import aion.gui as gui
from aion.activity_log import ActivityLogger
from aion.model_registry import ModelRecord


def test_gui_logs_checkbox_field_and_tab_interactions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loggers: list[ActivityLogger] = []

    def create_logger(component: str) -> ActivityLogger:
        logger = ActivityLogger(component, log_dir=tmp_path)
        loggers.append(logger)
        return logger

    monkeypatch.setattr(gui, "ActivityLogger", create_logger)
    monkeypatch.setattr(gui.AionMainWindow, "refresh_hardware", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = gui.AionMainWindow()
    window.show()
    app.processEvents()

    QTest.mouseClick(window.reasoning_mode, Qt.MouseButton.LeftButton)
    window.learning_rate.setFocus()
    window.learning_rate.clearFocus()
    window.tabs.setCurrentIndex(1)
    app.processEvents()

    window.close()
    events = [json.loads(line) for line in loggers[0].path.read_text(encoding="utf-8").splitlines()]

    assert any(event["event"] == "gui_checkbox_clicked" for event in events)
    assert any(
        event["event"] == "gui_field_committed" and event["widget_type"] == "QDoubleSpinBox"
        for event in events
    )
    assert any(event["event"] == "gui_tab_selected" for event in events)


def test_gui_batches_console_output_without_losing_activity_log(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loggers: list[ActivityLogger] = []

    def create_logger(component: str) -> ActivityLogger:
        logger = ActivityLogger(component, log_dir=tmp_path)
        loggers.append(logger)
        return logger

    monkeypatch.setattr(gui, "ActivityLogger", create_logger)
    monkeypatch.setattr(gui.AionMainWindow, "refresh_hardware", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = gui.AionMainWindow()
    window.show()
    app.processEvents()

    window.append_log("erste Zeile")
    window.append_log("zweite Zeile")

    assert window.log_output.toPlainText() == ""

    window._flush_pending_logs()
    app.processEvents()

    assert "erste Zeile" in window.log_output.toPlainText()
    assert "zweite Zeile" in window.log_output.toPlainText()

    window.close()
    events = [json.loads(line) for line in loggers[0].path.read_text(encoding="utf-8").splitlines()]
    console_events = [event for event in events if event["event"] == "gui_console"]

    assert any(event["text"] == "erste Zeile" for event in console_events)
    assert any(event["text"] == "zweite Zeile" for event in console_events)


def test_gui_process_status_label_tracks_running_process_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loggers: list[ActivityLogger] = []

    def create_logger(component: str) -> ActivityLogger:
        logger = ActivityLogger(component, log_dir=tmp_path)
        loggers.append(logger)
        return logger

    monkeypatch.setattr(gui, "ActivityLogger", create_logger)
    monkeypatch.setattr(gui.AionMainWindow, "refresh_hardware", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = gui.AionMainWindow()
    window.show()
    app.processEvents()

    training = QProcess(window)
    prompting = QProcess(window)
    training.setProperty("aion_label", "Training")
    prompting.setProperty("aion_label", "Prompting")
    monkeypatch.setattr(
        window,
        "_running_processes",
        lambda label=None: [training, prompting] if label is None else [],
    )

    window._update_process_status()

    assert window.process_status_label.text() == ("Laufende Aufgaben (2): Training, Prompting")

    monkeypatch.setattr(window, "_running_processes", lambda label=None: [])
    window.close()
    events = [json.loads(line) for line in loggers[0].path.read_text(encoding="utf-8").splitlines()]

    assert any(
        event["event"] == "gui_process_status"
        and event["running_count"] == 2
        and event["running_labels"] == ["Training", "Prompting"]
        for event in events
    )


def test_gui_metric_preview_summarizes_selected_model_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loggers: list[ActivityLogger] = []

    def create_logger(component: str) -> ActivityLogger:
        logger = ActivityLogger(component, log_dir=tmp_path)
        loggers.append(logger)
        return logger

    checkpoint_dir = tmp_path / "model" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "trainer_metrics.jsonl").write_text(
        '{"step": 1, "loss": 2.0}\n{"step": 2, "loss": 1.5, "tok_s": 42.0}\n',
        encoding="utf-8",
    )
    record = ModelRecord(
        id="test",
        name="Test",
        model_dir=str(tmp_path / "model"),
        checkpoint_dir=str(checkpoint_dir),
        control_dir=str(tmp_path / "model" / "control"),
        created_at="2026-07-02T00:00:00+00:00",
        updated_at="2026-07-02T00:00:00+00:00",
    )

    monkeypatch.setattr(gui, "ActivityLogger", create_logger)
    monkeypatch.setattr(gui.AionMainWindow, "refresh_hardware", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = gui.AionMainWindow()
    window.show()
    app.processEvents()

    window.refresh_metric_plot_preview(record)

    assert "Train Loss: punkte=2 step=1->2" in window.metric_plot_preview.toPlainText()
    assert "Tokens/s: punkte=1 step=2->2" in window.metric_plot_preview.toPlainText()
    assert len(window.metric_plot_curves) == 2
    assert window.metric_plot_curves[0].opts["name"] == "Train Loss"
    _, loss_values = window.metric_plot_curves[0].getData()
    assert [float(value) for value in loss_values] == [1.0, 0.0]
    assert window.metric_plot_curves[1].opts["name"] == "Tokens/s"

    window.close()
