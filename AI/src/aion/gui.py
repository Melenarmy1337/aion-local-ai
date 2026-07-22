from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter, SVGExporter
from PySide6.QtCore import QEvent, QObject, QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from aion.accelerate_support import accelerate_runtime_summary
from aion.activity_log import (
    ActivityLogger,
    configure_activity_logging,
    is_sensitive_name,
    redact_command_arguments,
)
from aion.ai_principles_support import format_ai_principles_summary
from aion.config import (
    AMP_DTYPE_CHOICES,
    DEFAULT_LORA_TARGET_MODULES,
    FEED_FORWARD_VARIANT_CHOICES,
    LEARNING_RATE_SCHEDULE_CHOICES,
    OPTIMIZER_CHOICES,
    POSITION_ENCODING_CHOICES,
    format_model_config_schema_summary,
)
from aion.control import get_control_paths, set_control
from aion.dataset_presets import DATASET_PRESETS, DatasetPreset
from aion.deepspeed_support import format_deepspeed_runtime_summary
from aion.docker_support import format_docker_runtime_summary
from aion.dvc_support import format_dvc_runtime_summary
from aion.flax_support import format_flax_runtime_summary
from aion.generate import DECODING_STRATEGIES
from aion.git_support import format_git_repository_summary
from aion.hardware import (
    ResolvedHardwareSelection,
    RuntimeDeviceOption,
    get_hardware_info,
    nvidia_smi_summary,
    pytorch_runtime_summary,
    resolve_hardware_selection,
    runtime_device_options,
    system_hardware_summary,
)
from aion.hydra_support import format_hydra_config_summary
from aion.jax_support import format_jax_runtime_summary
from aion.maxtext_support import format_maxtext_runtime_summary
from aion.meta_llama_support import format_meta_llama_summary
from aion.microsoft_responsible_ai_support import format_microsoft_responsible_ai_summary
from aion.mkdocs_support import format_mkdocs_site_summary
from aion.mlflow_support import format_mlflow_runtime_summary
from aion.model_registry import (
    ModelRecord,
    archive_model_record,
    create_model_record,
    find_model_record,
    load_model_registry,
    mark_training_finished,
    mark_training_started,
    model_summary,
    refresh_record_from_checkpoint,
    rename_model_record,
    save_model_registry,
)
from aion.omegaconf_support import format_omegaconf_config_summary
from aion.onnxruntime_support import format_onnxruntime_summary
from aion.openvino_backend import openvino_available_devices, openvino_runtime_summary
from aion.optimizers import bitsandbytes_runtime_summary
from aion.package_info import format_pip_install_summary
from aion.path_utils import is_relative_to_path, relative_to_or_self, safe_resolve_path, to_path
from aion.pip_audit_support import format_pip_audit_summary
from aion.python_devguide_support import format_python_devguide_summary
from aion.rich_support import format_rich_runtime_summary
from aion.runtime import project_root
from aion.semantic_kernel_support import format_semantic_kernel_summary
from aion.sphinx_support import format_sphinx_docs_summary
from aion.t5x_support import format_t5x_runtime_summary
from aion.tokenizer import (
    DEFAULT_RARE_SEGMENT_LIMIT,
    DEFAULT_RARE_SEGMENT_MAX_CHARS,
    DEFAULT_TOKENIZER_INSPECTION_CHARS,
)
from aion.training_plots import (
    TrainingPlotSeries,
    build_training_plot_series,
    format_training_plot_summary,
    normalize_plot_values,
)
from aion.typer_support import format_typer_runtime_summary
from aion.uv_support import format_uv_runtime_summary

TRAINING_FILE_EXTENSIONS = {".txt"}
LOG_MAX_CHARS = 250_000
LOG_FLUSH_INTERVAL_MS = 50
METRIC_PLOT_REFRESH_INTERVAL_MS = 2_000
METRIC_PLOT_COLORS = {
    "loss": "#ff6b6b",
    "eval_loss": "#ffd166",
    "tok_s": "#4dabf7",
    "ram_gb": "#8ce99a",
    "moe_util": "#c77dff",
}
LOGGER = logging.getLogger(__name__)


def apply_tooltip(target: QWidget | QLayout, tooltip: str) -> None:
    """Apply one tooltip to a widget or every widget inside a layout row."""

    if isinstance(target, QWidget):
        target.setToolTip(tooltip)
        target.setWhatsThis(tooltip)
        return

    for index in range(target.count()):
        item = target.itemAt(index)
        if item is None:
            continue
        widget = item.widget()
        if widget is not None:
            apply_tooltip(widget, tooltip)
            continue
        child_layout = item.layout()
        if child_layout is not None:
            apply_tooltip(child_layout, tooltip)


def add_explained_row(
    form: QFormLayout,
    label_text: str,
    field: QWidget | QLayout,
    tooltip: str,
) -> None:
    """Add a form row whose label and control both explain their purpose."""

    label = QLabel(label_text)
    apply_tooltip(label, tooltip)
    apply_tooltip(field, tooltip)
    _apply_audit_label(field, label_text)
    form.addRow(label, field)


def _apply_audit_label(target: QWidget | QLayout, label_text: str) -> None:
    """Attach a human-readable field label for the generic GUI activity logger."""

    if isinstance(target, QWidget):
        target.setProperty("aion_audit_label", label_text)
        for child in target.findChildren(QWidget):
            child.setProperty("aion_audit_label", label_text)
        return
    for index in range(target.count()):
        item = target.itemAt(index)
        if item is None:
            continue
        widget = item.widget()
        if widget is not None:
            _apply_audit_label(widget, label_text)
            continue
        child_layout = item.layout()
        if child_layout is not None:
            _apply_audit_label(child_layout, label_text)


def make_scroll_tab(content: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(content)
    return scroll


class HardwareSelectionWidget(QWidget):
    """Checkbox-based hardware selector for one CLI device argument."""

    def __init__(self, purpose: str, *, openvino_npu_prompting: bool = False) -> None:
        super().__init__()
        self.purpose = purpose
        self.openvino_npu_prompting = openvino_npu_prompting
        self.checkboxes: dict[str, QCheckBox] = {}
        self.option_details: dict[str, str] = {}
        self.options_layout = QVBoxLayout()
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self.options_layout)
        layout.addWidget(self.summary)
        self.refresh()

    def refresh(self, selected: str | None = None) -> None:
        if selected is None and self.checkboxes:
            selected_choices = set(self.checked_choices())
        else:
            selected_choices = self._choices_from_device_choice(selected)

        self._clear_options()
        self.checkboxes.clear()
        self.option_details.clear()

        options = [
            option
            for option in runtime_device_options(include_hybrid=False)
            if option.choice != "auto"
        ]
        if not selected_choices:
            selected_choices = self._default_choices(options)

        for option in options:
            checkbox = QCheckBox(option.label)
            checkbox.setChecked(option.choice in selected_choices)
            checkbox.toggled.connect(lambda _checked: self._update_summary())
            apply_tooltip(checkbox, option.detail)
            self.options_layout.addWidget(checkbox)
            self.checkboxes[option.choice] = checkbox
            self.option_details[option.choice] = option.detail

        npu_available = self._openvino_npu_available()
        npu_checkbox = QCheckBox("NPU / Intel AI Boost (OpenVINO)")
        npu_checkbox.setEnabled(self.openvino_npu_prompting and npu_available)
        npu_checkbox.setChecked("npu:0" in selected_choices and npu_checkbox.isEnabled())
        if npu_checkbox.isEnabled():
            npu_checkbox.toggled.connect(lambda _checked: self._update_summary())
            self.checkboxes["npu:0"] = npu_checkbox
            tooltip = (
                "Nutzt OpenVINO NPU fuer Prompting/Inference. Das ist kein "
                "PyTorch-Trainingsdevice; fuer Sparse-MoE-Checkpoints kann die NPU "
                "weiterhin am statischen Export scheitern."
            )
        elif npu_available:
            tooltip = (
                "NPU erkannt, aber normales PyTorch-Training auf NPU ist in Aion "
                "noch nicht implementiert. Nutze die NPU im Benutzung-Tab mit "
                "OpenVINO-Inference."
            )
        else:
            tooltip = (
                "Keine OpenVINO-NPU in dieser Runtime erkannt. Pruefe Treiber, "
                "OpenVINO und den Hardwarestatus."
            )
        apply_tooltip(npu_checkbox, tooltip)
        self.options_layout.addWidget(npu_checkbox)
        self._update_summary()

    def resolved_selection(self) -> ResolvedHardwareSelection:
        return resolve_hardware_selection(self.checked_choices())

    def device_choice(self) -> str:
        return self.resolved_selection().device_choice

    def warning_note(self) -> str | None:
        return self.resolved_selection().note

    def checked_choices(self) -> list[str]:
        return [choice for choice, checkbox in self.checkboxes.items() if checkbox.isChecked()]

    def npu_selected(self) -> bool:
        checkbox = self.checkboxes.get("npu:0")
        return bool(checkbox and checkbox.isChecked())

    def _clear_options(self) -> None:
        while self.options_layout.count():
            item = self.options_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _update_summary(self) -> None:
        if self.npu_selected() and self.openvino_npu_prompting:
            self.summary.setText(
                "Aktiv: NPU / Intel AI Boost (OpenVINO)\n"
                "Startargument: --backend openvino --openvino-device NPU"
            )
            return
        resolved = self.resolved_selection()
        labels = [checkbox.text() for checkbox in self.checkboxes.values() if checkbox.isChecked()]
        active = ", ".join(labels) if labels else "keine Auswahl"
        text = f"Aktiv: {active}\nStartargument: --device {resolved.device_choice}"
        if resolved.note:
            text += f"\nHinweis: {resolved.note}"
        self.summary.setText(text)

    @staticmethod
    def _openvino_npu_available() -> bool:
        try:
            return any(
                device.upper().split(".", maxsplit=1)[0] == "NPU"
                for device in openvino_available_devices()
            )
        except Exception:
            return False

    @staticmethod
    def _choices_from_device_choice(choice: str | None) -> set[str]:
        if not choice or choice == "auto":
            return set()
        if choice in {"cuda", "xpu"}:
            return {f"{choice}:0"}
        if choice in {"auto+cpu", "cpu"}:
            return {"cpu"}
        if choice.endswith("+cpu"):
            accelerator = choice[:-4]
            if accelerator in {"cuda", "xpu"}:
                accelerator = f"{accelerator}:0"
            return {accelerator, "cpu"}
        return {choice}

    @staticmethod
    def _default_choices(options: list[RuntimeDeviceOption]) -> set[str]:
        for option in options:
            if option.choice != "cpu":
                return {option.choice}
        return {"cpu"}


class AionMainWindow(QMainWindow):
    """Qt desktop control center for preparing data, training and prompting."""

    def __init__(self) -> None:
        super().__init__()
        self.project_root = project_root()
        self.activity_log = ActivityLogger("gui")
        configure_activity_logging(self.activity_log)
        LOGGER.info("GUI activity logging configured")
        self.models_root = self.project_root / "models"
        self.training_files_root = self.project_root / "data"
        self.processes: list[QProcess] = []
        self.source_paths: list[Path] = []
        self.model_records: list[ModelRecord] = []
        self.selected_model_id: str | None = None
        self.status_tab: QWidget | None = None
        self._syncing_model_controls = False
        self._closing = False
        self._activity_audit_ready = False
        self._pending_log_lines: list[str] = []

        self.setWindowTitle("Aion Local AI")
        self.resize(1180, 820)
        self.tabs = QTabWidget()
        self.log_output = QTextEdit(readOnly=True)
        self.metric_plot_preview = QTextEdit(readOnly=True)
        self.metric_plot_widget = pg.PlotWidget()
        self.metric_plot_curves: list[pg.PlotDataItem] = []
        self.metric_plot_legend: pg.LegendItem | None = None
        self.process_status_label = QLabel()
        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.setInterval(LOG_FLUSH_INTERVAL_MS)
        self._log_flush_timer.timeout.connect(self._flush_pending_logs)
        self._metric_plot_timer = QTimer(self)
        self._metric_plot_timer.setInterval(METRIC_PLOT_REFRESH_INTERVAL_MS)
        self._metric_plot_timer.timeout.connect(self.refresh_metric_plot_preview)
        self.apply_black_theme()
        self._configure_metric_plot_widget()

        self._build_sources_tab()
        self._build_models_tab()
        self._build_training_tab()
        self._build_prompt_tab()
        self._build_status_tab()
        self.setCentralWidget(self.tabs)
        self.refresh_model_list()
        self.refresh_training_files()

        self.hardware_timer = QTimer(self)
        self.hardware_timer.setInterval(30000)
        self.hardware_timer.timeout.connect(self.refresh_hardware)
        self.hardware_timer.start()
        self.refresh_hardware()
        self._install_activity_audit()
        self.activity_log.record("gui_ready", project_root=self.project_root)

    def apply_black_theme(self) -> None:
        """Keep all tabs and controls on one quiet black desktop theme."""

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #080808;
                color: #f2f2f2;
            }
            QTabWidget::pane {
                border: 1px solid #262626;
                background: #080808;
                top: -1px;
            }
            QTabBar::tab {
                background: #050505;
                color: #f2f2f2;
                border: 1px solid #262626;
                padding: 7px 14px;
                margin-right: 1px;
            }
            QTabBar::tab:selected {
                background: #121212;
                border-bottom-color: #121212;
            }
            QTabBar::tab:hover {
                background: #1b1b1b;
            }
            QLineEdit, QTextEdit, QListWidget, QComboBox,
            QSpinBox, QDoubleSpinBox {
                background: #151515;
                color: #f5f5f5;
                border: 1px solid #333333;
                border-radius: 4px;
                padding: 3px;
                selection-background-color: #404040;
            }
            QComboBox::drop-down {
                border-left: 1px solid #333333;
            }
            QPushButton {
                background: #181818;
                color: #f2f2f2;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background: #242424;
            }
            QPushButton:pressed {
                background: #101010;
            }
            QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled {
                color: #7a7a7a;
                background: #111111;
                border-color: #242424;
            }
            QGroupBox {
                border: 1px solid #2d2d2d;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 12px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
                color: #f2f2f2;
                background: #080808;
            }
            QScrollArea {
                background: #080808;
                border: none;
            }
            QLabel {
                color: #f2f2f2;
            }
            QCheckBox {
                color: #f2f2f2;
                spacing: 8px;
            }
            QToolTip {
                background: #101010;
                color: #f7f7f7;
                border: 1px solid #4a4a4a;
                padding: 6px;
            }
            QScrollBar:vertical, QScrollBar:horizontal {
                background: #0d0d0d;
                border: none;
                margin: 0;
            }
            QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
                background: #353535;
                border-radius: 4px;
                min-height: 24px;
                min-width: 24px;
            }
            QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {
                background: #474747;
            }
            QScrollBar::add-line, QScrollBar::sub-line {
                height: 0;
                width: 0;
            }
            """)

    def _configure_metric_plot_widget(self) -> None:
        pg.setConfigOptions(antialias=True)
        self.metric_plot_widget.setBackground("#080808")
        self.metric_plot_widget.setMinimumHeight(260)
        plot_item = self.metric_plot_widget.getPlotItem()
        plot_item.setTitle("Trainingsmetriken", color="#f2f2f2", size="11pt")
        plot_item.setLabel("bottom", "Step")
        plot_item.setLabel("left", "normalisiert 0..1")
        plot_item.showGrid(x=True, y=True, alpha=0.25)
        plot_item.setYRange(-0.05, 1.05, padding=0)
        self.metric_plot_legend = plot_item.addLegend(offset=(12, 12))

    def _clear_metric_plot(self) -> None:
        self.metric_plot_widget.clear()
        self.metric_plot_curves.clear()
        if self.metric_plot_legend is not None:
            self.metric_plot_legend.clear()
        plot_item = self.metric_plot_widget.getPlotItem()
        plot_item.setTitle("Trainingsmetriken", color="#f2f2f2", size="11pt")
        plot_item.setYRange(-0.05, 1.05, padding=0)
        plot_item.setXRange(0, 1, padding=0)

    def _render_metric_plot(self, series: list[TrainingPlotSeries]) -> None:
        self._clear_metric_plot()
        plot_item = self.metric_plot_widget.getPlotItem()
        if not series:
            plot_item.setTitle("Trainingsmetriken: keine Daten", color="#bdbdbd", size="11pt")
            return

        plot_item.setTitle(
            "Trainingsmetriken (normalisierte Kurven, echte Werte unten)",
            color="#f2f2f2",
            size="11pt",
        )
        for item in series:
            color = METRIC_PLOT_COLORS.get(item.metric, "#f2f2f2")
            curve = self.metric_plot_widget.plot(
                list(item.steps),
                list(normalize_plot_values(item.values)),
                name=item.label,
                pen=pg.mkPen(color=color, width=2),
                symbol="o",
                symbolBrush=color,
                symbolPen=pg.mkPen(color=color, width=1),
                symbolSize=5,
            )
            curve.setClipToView(True)
            curve.setDownsampling(auto=True, method="peak")
            self.metric_plot_curves.append(curve)

        first_step = min(item.steps[0] for item in series)
        last_step = max(item.steps[-1] for item in series)
        if first_step == last_step:
            plot_item.setXRange(first_step - 1, last_step + 1, padding=0)
        else:
            plot_item.setXRange(first_step, last_step, padding=0.03)

    def export_metric_plot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Trainingsplot exportieren",
            str(self.project_root / "training_metrics.png"),
            "PNG (*.png);;SVG (*.svg)",
        )
        if not path:
            return
        output = Path(path)
        if output.suffix.lower() == ".svg":
            exporter = SVGExporter(self.metric_plot_widget.getPlotItem())
        else:
            if output.suffix.lower() != ".png":
                output = output.with_suffix(".png")
            exporter = ImageExporter(self.metric_plot_widget.getPlotItem())
        output.parent.mkdir(parents=True, exist_ok=True)
        exporter.export(str(output))
        self.activity_log.record("gui_metric_plot_exported", path=output)
        self.append_log(f"Trainingsplot exportiert: {output}")

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("font-weight: 600; margin-top: 10px;")
        apply_tooltip(
            label,
            "Abschnittsueberschrift im Training-Tab. Sie trennt zusammengehoerende "
            "Einstellungen, damit klarer ist, welche Werte zusammen gehoeren.",
        )
        return label

    def _build_models_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        intro = QLabel("Modelle verwalten, umbenennen und archivieren.")
        apply_tooltip(
            intro,
            "Jedes Modell hat einen eigenen Ordner mit Checkpoints, Control-Dateien "
            "und Metadaten. Trainieren und Benutzen waehlst du direkt in den "
            "Tabs Training und Benutzung.",
        )
        layout.addWidget(intro)

        self.model_list = QListWidget()
        apply_tooltip(
            self.model_list,
            "Liste deiner aktiven Modelle. Die Auswahl hier ist fuer Umbenennen, "
            "Details und Archivieren; Training und Benutzung haben eigene Dropdowns.",
        )
        self.model_list.itemSelectionChanged.connect(self.on_model_selection_changed)
        layout.addWidget(self.model_list)

        button_row = QHBoxLayout()
        create = QPushButton("Neues Modell")
        apply_tooltip(
            create,
            "Erstellt einen neuen Modellordner mit eigenem Checkpoint- und Control-Ordner.",
        )
        create.clicked.connect(self.create_model_dialog)
        rename = QPushButton("Umbenennen")
        apply_tooltip(rename, "Aendert den Anzeigenamen des ausgewaehlten Modells.")
        rename.clicked.connect(self.rename_selected_model_dialog)
        archive = QPushButton("Archivieren")
        apply_tooltip(
            archive,
            "Nimmt das Modell aus der aktiven Liste und verschiebt seinen Ordner nach "
            "models/_archiviert. Checkpoints bleiben erhalten.",
        )
        archive.clicked.connect(self.archive_selected_model_dialog)
        refresh = QPushButton("Aktualisieren")
        apply_tooltip(
            refresh,
            "Liest Metadaten und den neuesten Checkpoint-Status erneut von der Festplatte.",
        )
        refresh.clicked.connect(lambda: self.refresh_model_list())
        for button in (create, rename, archive, refresh):
            button_row.addWidget(button)
        layout.addLayout(button_row)

        self.model_details = QTextEdit(readOnly=True)
        apply_tooltip(
            self.model_details,
            "Details zum ausgewaehlten Modell: erstellt, gestartet, zuletzt trainiert, "
            "Step, Loss, Runs und Checkpoint-Pfad.",
        )
        layout.addWidget(self.model_details)
        index = self.tabs.addTab(tab, "Modelle")
        self.tabs.setTabToolTip(
            index,
            "Modellverwaltung fuer mehrere getrennte Trainingsstaende.",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closing = True
        self.activity_log.record(
            "gui_closing",
            running_processes=[
                self._process_label(process) for process in self._running_processes()
            ],
        )
        self.hardware_timer.stop()
        self._metric_plot_timer.stop()
        if self._running_processes():
            self.append_log("GUI wird geschlossen. Laufende Aufgaben werden kontrolliert beendet.")
            self._shutdown_running_processes()
        self._flush_pending_logs()
        event.accept()

    def _install_activity_audit(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.tabs.currentChanged.connect(self._audit_tab_changed)
        self._activity_audit_ready = True

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            self._activity_audit_ready
            and isinstance(watched, QWidget)
            and (watched is self or self.isAncestorOf(watched))
        ):
            if event.type() == QEvent.Type.MouseButtonRelease:
                QTimer.singleShot(0, lambda widget=watched: self._audit_mouse_release(widget))
            elif event.type() == QEvent.Type.FocusOut:
                self._audit_field_commit(watched)
        return super().eventFilter(watched, event)

    def _audit_tab_changed(self, index: int) -> None:
        self.activity_log.record(
            "gui_tab_selected",
            index=index,
            tab=self.tabs.tabText(index),
        )

    def _audit_mouse_release(self, widget: QWidget) -> None:
        control = self._audit_control(widget)
        if isinstance(control, QPushButton):
            self.activity_log.record("gui_button_pressed", button=control.text())
            return
        if isinstance(control, QCheckBox):
            self.activity_log.record(
                "gui_checkbox_clicked",
                field=self._audit_label(control),
                checked=control.isChecked(),
            )
            return
        if isinstance(control, (QComboBox, QSpinBox, QDoubleSpinBox, QListWidget)):
            self._audit_field_commit(control, event="gui_control_clicked")

    def _audit_field_commit(self, widget: QWidget, *, event: str = "gui_field_committed") -> None:
        control = self._audit_control(widget)
        value = self._audit_value(control)
        if value is None:
            return
        label = self._audit_label(control)
        sensitive = is_sensitive_name(label)
        self.activity_log.record(
            event,
            field=label,
            widget_type=type(control).__name__,
            value="[redacted]" if sensitive else value,
            value_redacted=sensitive,
        )

    @staticmethod
    def _audit_control(widget: QWidget) -> QWidget:
        parent = widget.parentWidget()
        if isinstance(widget, QLineEdit) and isinstance(parent, (QSpinBox, QDoubleSpinBox)):
            return parent
        return widget

    @staticmethod
    def _audit_value(widget: QWidget) -> object | None:
        if isinstance(widget, QLineEdit):
            return widget.text()
        if isinstance(widget, QTextEdit):
            return widget.toPlainText()
        if isinstance(widget, QComboBox):
            return {"text": widget.currentText(), "data": widget.currentData()}
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            return widget.value()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        if isinstance(widget, QListWidget):
            item = widget.currentItem()
            if item is None:
                return None
            return {"text": item.text(), "data": item.data(Qt.ItemDataRole.UserRole)}
        return None

    @staticmethod
    def _audit_label(widget: QWidget) -> str:
        label = widget.property("aion_audit_label")
        if isinstance(label, str) and label:
            return label
        if widget.objectName():
            return widget.objectName()
        if isinstance(widget, (QPushButton, QCheckBox)) and widget.text():
            return widget.text()
        return type(widget).__name__

    def _build_sources_tab(self) -> None:
        content = QWidget()
        layout = QVBoxLayout(content)

        intro = QLabel("Quellen fuer Training auswaehlen, bereinigen und als Korpus vorbereiten.")
        apply_tooltip(
            intro,
            "Der Quellen-Tab sammelt Rohdaten, laedt externe Daten und baut daraus "
            "einen bereinigten UTF-8-Trainingskorpus.",
        )
        layout.addWidget(intro)

        training_files_label = QLabel("Verfuegbare Trainingsdateien")
        apply_tooltip(
            training_files_label,
            "Hier siehst du fertige Trainingsdateien, die Aion im Datenordner "
            "gefunden hat. Diese Dateien kannst du im Training-Tab direkt aus "
            "dem Dropdown waehlen; hier wird nur vorbereitet und verwaltet.",
        )
        layout.addWidget(training_files_label)
        self.training_files_overview = QListWidget()
        self.training_files_overview.setMinimumHeight(130)
        apply_tooltip(
            self.training_files_overview,
            "Uebersicht fertiger UTF-8-Trainingsdateien. Aion findet Dateien unter "
            "AI/data und bekannte alte Wikipedia-Dateien aus _legacy_current. "
            "Doppelklick setzt die Datei im Training-Tab als Auswahl.",
        )
        self.training_files_overview.itemDoubleClicked.connect(
            self.select_training_file_from_overview
        )
        layout.addWidget(self.training_files_overview)
        training_files_buttons = QHBoxLayout()
        refresh_training_files = QPushButton("Trainingsdateien aktualisieren")
        apply_tooltip(
            refresh_training_files,
            "Liest den Trainingsdateien-Ordner neu ein und aktualisiert auch das "
            "Dropdown im Training-Tab.",
        )
        refresh_training_files.clicked.connect(self.refresh_training_files)
        use_training_file = QPushButton("Im Training-Tab verwenden")
        apply_tooltip(
            use_training_file,
            "Setzt die markierte Trainingsdatei als aktive Trainingsdatei im "
            "Training-Tab. Es startet kein Training.",
        )
        use_training_file.clicked.connect(self.select_training_file_from_overview)
        training_files_buttons.addWidget(refresh_training_files)
        training_files_buttons.addWidget(use_training_file)
        layout.addLayout(training_files_buttons)

        button_row = QHBoxLayout()
        add_files = QPushButton("Dateien hinzufuegen")
        apply_tooltip(
            add_files,
            "Einzelne lokale Quellen auswaehlen, zum Beispiel TXT, Markdown, HTML, PDF "
            "oder Code-Dateien.",
        )
        add_files.clicked.connect(self.add_source_files)
        add_folder = QPushButton("Ordner hinzufuegen")
        apply_tooltip(
            add_folder,
            "Einen ganzen Quellenordner hinzufuegen. Aion durchsucht ihn rekursiv nach "
            "unterstuetzten Dateitypen.",
        )
        add_folder.clicked.connect(self.add_source_folder)
        clear_sources = QPushButton("Liste leeren")
        apply_tooltip(
            clear_sources,
            "Entfernt nur die aktuelle Auswahl in der GUI. Dateien auf der Festplatte "
            "werden nicht geloescht.",
        )
        clear_sources.clicked.connect(self.clear_sources)
        button_row.addWidget(add_files)
        button_row.addWidget(add_folder)
        button_row.addWidget(clear_sources)
        layout.addLayout(button_row)

        self.source_list = QListWidget()
        apply_tooltip(
            self.source_list,
            "Hier stehen alle ausgewaehlten Dateien und Ordner, die beim "
            "Quellenaufbereiten verarbeitet werden.",
        )
        layout.addWidget(self.source_list)

        form = QFormLayout()
        self.prepared_output = QLineEdit("data/prepared_corpus.txt")
        output_row = QHBoxLayout()
        output_row.addWidget(self.prepared_output)
        choose_output = QPushButton("Auswaehlen")
        apply_tooltip(
            choose_output,
            "Waehlt den Speicherort fuer den bereinigten Trainingskorpus.",
        )
        choose_output.clicked.connect(self.choose_prepared_output)
        output_row.addWidget(choose_output)
        self.min_clean_chars = QSpinBox()
        self.min_clean_chars.setRange(0, 1_000_000)
        self.min_clean_chars.setValue(500)
        self.min_quality_score = QDoubleSpinBox()
        self.min_quality_score.setRange(0.0, 1.0)
        self.min_quality_score.setSingleStep(0.05)
        self.min_quality_score.setDecimals(2)
        self.min_quality_score.setValue(0.25)
        self.fim_rate = QDoubleSpinBox()
        self.fim_rate.setRange(0.0, 1.0)
        self.fim_rate.setSingleStep(0.05)
        self.fim_rate.setDecimals(2)
        self.fim_rate.setValue(0.0)
        self.max_source_files = QSpinBox()
        self.max_source_files.setRange(0, 1_000_000)
        self.max_source_files.setValue(0)
        self.tokenizer_output = QLineEdit("tokenizers/aion_bpe.json")
        self.tokenizer_vocab_size = QSpinBox()
        self.tokenizer_vocab_size.setRange(16, 1_000_000)
        self.tokenizer_vocab_size.setValue(32_000)
        self.tokenizer_min_frequency = QSpinBox()
        self.tokenizer_min_frequency.setRange(1, 1_000_000)
        self.tokenizer_min_frequency.setValue(2)
        self.tokenizer_max_token_length = QSpinBox()
        self.tokenizer_max_token_length.setRange(1, 512)
        self.tokenizer_max_token_length.setValue(64)
        self.tokenizer_limit_alphabet = QSpinBox()
        self.tokenizer_limit_alphabet.setRange(0, 1_000_000)
        self.tokenizer_limit_alphabet.setValue(0)
        self.tokenizer_show_progress = QCheckBox()
        self.tokenizer_show_progress.setChecked(True)
        self.tokenizer_inspection_chars = QSpinBox()
        self.tokenizer_inspection_chars.setRange(1, 10_000_000)
        self.tokenizer_inspection_chars.setValue(DEFAULT_TOKENIZER_INSPECTION_CHARS)
        self.tokenizer_rare_segment_limit = QSpinBox()
        self.tokenizer_rare_segment_limit.setRange(0, 1_000)
        self.tokenizer_rare_segment_limit.setValue(DEFAULT_RARE_SEGMENT_LIMIT)
        self.tokenizer_rare_segment_max_chars = QSpinBox()
        self.tokenizer_rare_segment_max_chars.setRange(1, 512)
        self.tokenizer_rare_segment_max_chars.setValue(DEFAULT_RARE_SEGMENT_MAX_CHARS)
        add_explained_row(
            form,
            "Ausgabedatei",
            output_row,
            "Datei, in die der bereinigte Trainingskorpus geschrieben wird. "
            "Diese Datei kann danach im Training-Tab als Trainingsdatei genutzt werden.",
        )
        add_explained_row(
            form,
            "Min. bereinigte Zeichen",
            self.min_clean_chars,
            "Mindestlaenge nach Bereinigung. Kleinere Quellen werden verworfen, "
            "damit keine leeren oder nutzlosen Schnipsel trainiert werden.",
        )
        add_explained_row(
            form,
            "Min. Qualitaetsscore",
            self.min_quality_score,
            "Qualitaetsfilter zwischen 0 und 1. Hoeher bedeutet strenger: weniger "
            "Boilerplate, mehr lesbarer Inhalt.",
        )
        add_explained_row(
            form,
            "FIM Anteil fuer Code",
            self.fim_rate,
            "Anteil akzeptierter Codequellen, die zusaetzlich als Fill-in-the-Middle "
            "Beispiel geschrieben werden. 0 ist aus, 1 nutzt jede geeignete Codequelle.",
        )
        add_explained_row(
            form,
            "Max. Dateien (0 = alle)",
            self.max_source_files,
            "Begrenzt die Anzahl verarbeiteter Dateien fuer schnelle Tests. 0 bedeutet: "
            "alle gefundenen Quellen nutzen.",
        )
        layout.addLayout(form)

        tokenizer_box = QGroupBox("Tokenizer")
        apply_tooltip(
            tokenizer_box,
            "Trainiert den Aion-Standard-Tokenizer als Hugging-Face-ByteLevel-BPE. "
            "Neues Training nutzt standardmaessig tokenizers/aion_bpe.json; einen "
            "alten Tokenizer-Fallback gibt es nicht mehr.",
        )
        tokenizer_form = QFormLayout(tokenizer_box)
        add_explained_row(
            tokenizer_form,
            "Tokenizer Output",
            self.tokenizer_output,
            "Ziel fuer die gespeicherte tokenizer.json. Diese Datei kannst du im "
            "Training-Tab explizit auswaehlen; ohne Auswahl nutzt neues Training "
            "tokenizers/aion_bpe.json.",
        )
        add_explained_row(
            tokenizer_form,
            "Vokabular-Groesse",
            self.tokenizer_vocab_size,
            "Maximale BPE-Vokabulargroesse inklusive Spezialtokens. Groesser kann "
            "Text kuerzer tokenisieren, macht aber Embedding und LM-Head groesser.",
        )
        add_explained_row(
            tokenizer_form,
            "Min. Frequenz",
            self.tokenizer_min_frequency,
            "Nur Symbolpaare, die mindestens so oft vorkommen, werden zu BPE-Merges. "
            "2 ist ein guter Startwert gegen seltene Zufallsmuster.",
        )
        add_explained_row(
            tokenizer_form,
            "Max. Tokenlaenge",
            self.tokenizer_max_token_length,
            "Verhindert extrem lange BPE-Tokens aus Wiederholungsmustern wie "
            "Trennlinien oder kaputtem Webtext. 64 ist ein konservativer Standard.",
        )
        add_explained_row(
            tokenizer_form,
            "Alphabet Limit (0 = voll)",
            self.tokenizer_limit_alphabet,
            "BpeTrainer kann die Alphabetgroesse begrenzen. Fuer Aions ByteLevel-BPE "
            "sollte 0 stehen bleiben; ein gesetzter Wert muss mindestens 256 sein, "
            "sonst wuerde beliebiger UTF-8-Text nicht mehr sauber abgedeckt.",
        )
        add_explained_row(
            tokenizer_form,
            "Fortschritt anzeigen",
            self.tokenizer_show_progress,
            "Zeigt die HF-Tokenizer-Fortschrittsanzeige im Log. Ausschalten ist "
            "nuetzlich, wenn die Konsole sehr ruhig bleiben soll.",
        )
        add_explained_row(
            tokenizer_form,
            "Pruefzeichen je Datei",
            self.tokenizer_inspection_chars,
            "Hoechstens so viele rohe UTF-8-Zeichen der markierten Trainingsdatei "
            "nach dem Tokenizer-Training pruefen. Die Analyse misst Tokenrate, "
            "UNK-Anteil und exakten Decode-Roundtrip, ohne Modell oder Tokenizer zu "
            "veraendern. Der Standard begrenzt den RAM-Bedarf.",
        )
        add_explained_row(
            tokenizer_form,
            "Fragmentierte Segmente",
            self.tokenizer_rare_segment_limit,
            "Zeigt die am staerksten in Subword-Tokens zerfallenden Wort- oder "
            "Textsegmente. Das hilft nach ai40 bei seltenen Woertern, Namen, "
            "Komposita, Lehnwoertern und Unicode-Faellen. 0 schaltet die Liste aus.",
        )
        add_explained_row(
            tokenizer_form,
            "Segment-Vorschau Zeichen",
            self.tokenizer_rare_segment_max_chars,
            "Begrenzt, wie viele Zeichen eines auffaelligen Segments im Log oder "
            "JSON-Report erscheinen. Die komplette Datei wird dadurch nicht veraendert.",
        )
        train_tokenizer = QPushButton("Tokenizer aus markierter Trainingsdatei trainieren")
        apply_tooltip(
            train_tokenizer,
            "Nimmt die in 'Verfuegbare Trainingsdateien' markierte Datei, trainiert "
            "den Standard-ByteLevel-BPE-Tokenizer und speichert ihn als tokenizer.json.",
        )
        train_tokenizer.clicked.connect(self.train_tokenizer_from_selected_file)
        tokenizer_form.addRow(train_tokenizer)
        inspect_tokenizer = QPushButton("Tokenizer auf Rohtext pruefen")
        apply_tooltip(
            inspect_tokenizer,
            "Prueft den gespeicherten Tokenizer auf der markierten Trainingsdatei. "
            "Der Log zeigt Zeichen, Tokens, Tokens pro Zeichen, UNK-Tokens und "
            "ob die rohe Textprobe exakt dekodiert werden kann. Es wird nichts "
            "trainiert und keine Gewichte werden veraendert.",
        )
        inspect_tokenizer.clicked.connect(self.inspect_tokenizer_from_selected_file)
        tokenizer_form.addRow(inspect_tokenizer)
        layout.addWidget(tokenizer_box)

        hf_box = QGroupBox("Hugging Face")
        apply_tooltip(
            hf_box,
            "Laedt ein Hugging-Face-Dataset als lokale Textdatei. Danach sollte die "
            "Datei mit 'Quellen aufraeumen und vorbereiten' bereinigt werden.",
        )
        hf_form = QFormLayout(hf_box)
        self.hf_preset = QComboBox()
        for preset in DATASET_PRESETS:
            self.hf_preset.addItem(preset.label, preset)
        hf_preset_row = QHBoxLayout()
        hf_preset_row.addWidget(self.hf_preset)
        apply_preset = QPushButton("Beispiel uebernehmen")
        apply_tooltip(
            apply_preset,
            "Uebernimmt ein gutes oeffentliches Beispiel-Dataset in die Felder unten. "
            "Danach kannst du Zeilenanzahl, Streaming und Output noch anpassen.",
        )
        apply_preset.clicked.connect(self.apply_hf_preset)
        hf_preset_row.addWidget(apply_preset)
        self.hf_dataset = QLineEdit()
        self.hf_config = QLineEdit()
        self.hf_data_files = QLineEdit()
        self.hf_data_dir = QLineEdit()
        self.hf_revision = QLineEdit()
        self.hf_json_field = QLineEdit()
        self.hf_split = QLineEdit("train")
        self.hf_text_columns = QLineEdit()
        self.hf_max_rows = QSpinBox()
        self.hf_max_rows.setRange(0, 10_000_000)
        self.hf_skip_rows = QSpinBox()
        self.hf_skip_rows.setRange(0, 2_000_000_000)
        self.hf_shuffle_buffer = QSpinBox()
        self.hf_shuffle_buffer.setRange(0, 10_000_000)
        self.hf_shuffle_seed = QSpinBox()
        self.hf_shuffle_seed.setRange(0, 2_000_000_000)
        self.hf_token_env = QLineEdit("HF_TOKEN")
        self.hf_streaming = QCheckBox()
        self.hf_output = QLineEdit("data/huggingface_dataset.txt")
        self.hf_preset_description = QTextEdit(readOnly=True)
        self.hf_preset_description.setMinimumHeight(82)
        self.hf_preset.currentIndexChanged.connect(lambda _index: self.apply_hf_preset())
        add_explained_row(
            hf_form,
            "Beispieldaten",
            hf_preset_row,
            "Vorauswahl guter oeffentlicher Beispiel-Datasets. Aion schreibt daraus "
            "eine lokale Textdatei in data/, die danach bereinigt und trainiert "
            "werden kann.",
        )
        add_explained_row(
            hf_form,
            "Dataset",
            self.hf_dataset,
            "Name des Hugging-Face-Datasets, zum Beispiel 'wikitext' oder "
            "'HuggingFaceFW/fineweb-edu'.",
        )
        add_explained_row(
            hf_form,
            "Beschreibung",
            self.hf_preset_description,
            "Kurzbeschreibung des ausgewaehlten Beispiel-Datasets, damit du vor "
            "dem Download weisst, wofuer es gedacht ist.",
        )
        add_explained_row(
            hf_form,
            "Config",
            self.hf_config,
            "Optionale Dataset-Konfiguration, zum Beispiel 'wikitext-2-raw-v1', "
            "'sample-10BT' oder '20231101.de'. Leer lassen, wenn das Dataset keine "
            "Config braucht.",
        )
        add_explained_row(
            hf_form,
            "Data Files",
            self.hf_data_files,
            "Optionale lokale oder entfernte Datei-/Glob-Angabe fuer Loader wie "
            "'json', zum Beispiel '../_research/raw/*.jsonl.gz'. Split-Mappings "
            "gehen als 'train=train.jsonl;validation=valid.jsonl' oder als JSON. "
            "Das passt zum HF-Loading-Pfad fuer lokale und remote Dateisammlungen.",
        )
        add_explained_row(
            hf_form,
            "Data Dir",
            self.hf_data_dir,
            "Optionaler Unterordner innerhalb eines Hub-Datasets oder lokalen "
            "Dataset-Roots, zum Beispiel 'en'. Laut HF ist das der Weg, nur einen "
            "Teil grosser Dataset-Repositories zu laden.",
        )
        add_explained_row(
            hf_form,
            "Revision",
            self.hf_revision,
            "Optionale Hub-Version als Branch, Tag oder Commit. Leer lassen fuer "
            "den Standard. Fuer reproduzierbare Downloads kann eine feste Revision "
            "spaeter wichtig sein.",
        )
        add_explained_row(
            hf_form,
            "JSON Field",
            self.hf_json_field,
            "Optionales Feld fuer JSON-Dateien, deren eigentliche Beispiele in "
            "einem Top-Level-Feld liegen, zum Beispiel 'data' bei SQuAD-artigen "
            "Dateien.",
        )
        add_explained_row(
            hf_form,
            "Split",
            self.hf_split,
            "Dataset-Teil, meistens 'train'. Je nach Dataset gibt es auch "
            "'validation' oder 'test'.",
        )
        add_explained_row(
            hf_form,
            "Textspalten",
            self.hf_text_columns,
            "Kommagetrennte Spalten, aus denen Text gebaut wird, zum Beispiel "
            "'text' oder 'instruction,output'. Leer lassen fuer automatische Erkennung.",
        )
        add_explained_row(
            hf_form,
            "Max. Zeilen (0 = alle)",
            self.hf_max_rows,
            "Begrenzt die Anzahl geladener Dataset-Zeilen. Fuer Tests klein halten; "
            "0 bedeutet alle verfuegbaren Zeilen.",
        )
        add_explained_row(
            hf_form,
            "Start-Zeilen ueberspringen",
            self.hf_skip_rows,
            "Ueberspringt die ersten n Dataset-Beispiele vor dem Export. Bei "
            "Streaming nutzt Aion nach Moeglichkeit die IterableDataset-skip-Funktion, "
            "damit nicht erst alles lokal materialisiert wird.",
        )
        add_explained_row(
            hf_form,
            "Shuffle Buffer (0 = aus)",
            self.hf_shuffle_buffer,
            "Optionaler Streaming-Shuffle-Puffer. Hugging Face mischt dabei nicht "
            "das komplette riesige Dataset im RAM, sondern waehlt zufaellig aus "
            "einem Puffer dieser Groesse. Erst shufflen, dann skip/take.",
        )
        add_explained_row(
            hf_form,
            "Shuffle Seed (0 = auto)",
            self.hf_shuffle_seed,
            "Optionaler Seed fuer den Streaming-Shuffle-Puffer. 0 laesst Hugging "
            "Face seinen Standard verwenden; ein fester Wert macht Samples besser "
            "reproduzierbar.",
        )
        add_explained_row(
            hf_form,
            "Token Env",
            self.hf_token_env,
            "Name der Umgebungsvariable fuer private Hugging-Face-Datasets. Standard "
            "ist HF_TOKEN. Fuer oeffentliche Datasets kann das Feld bleiben.",
        )
        add_explained_row(
            hf_form,
            "Streaming",
            self.hf_streaming,
            "Laedt grosse Datasets zeilenweise statt komplett lokal zu materialisieren. "
            "Besonders nuetzlich bei sehr grossen Quellen.",
        )
        add_explained_row(
            hf_form,
            "Output",
            self.hf_output,
            "Lokale Textdatei, in die die Dataset-Beispiele exportiert werden.",
        )
        download_hf = QPushButton("HF Dataset herunterladen")
        apply_tooltip(
            download_hf,
            "Startet den Hugging-Face-Download und setzt die Output-Datei danach als "
            "moegliche Trainingsdatei.",
        )
        download_hf.clicked.connect(self.download_hf_dataset)
        hf_form.addRow(download_hf)
        layout.addWidget(hf_box)
        self.apply_hf_preset()

        web_box = QGroupBox("Webquelle")
        apply_tooltip(
            web_box,
            "Laedt eine einzelne URL lokal herunter. Danach kann sie wie jede andere "
            "Quelle bereinigt und trainiert werden.",
        )
        web_form = QFormLayout(web_box)
        self.web_url = QLineEdit()
        self.web_output = QLineEdit("../_research/downloaded_sources/manual/source.html")
        self.web_token_env = QLineEdit()
        add_explained_row(
            web_form,
            "URL",
            self.web_url,
            "Webadresse der Quelle, zum Beispiel eine HTML-, TXT- oder PDF-Datei.",
        )
        add_explained_row(
            web_form,
            "Output",
            self.web_output,
            "Lokaler Speicherpfad fuer den Download. Am besten unter _research ablegen.",
        )
        add_explained_row(
            web_form,
            "Bearer Token Env",
            self.web_token_env,
            "Optionaler Name einer Umgebungsvariable fuer geschuetzte Webquellen. "
            "Leer lassen fuer normale oeffentliche Webseiten.",
        )
        download_web = QPushButton("URL herunterladen")
        apply_tooltip(
            download_web,
            "Laedt die angegebene URL in die Output-Datei und fuegt sie der Quellenliste hinzu.",
        )
        download_web.clicked.connect(self.download_web_source)
        web_form.addRow(download_web)
        layout.addWidget(web_box)

        prepare = QPushButton("Quellen aufraeumen und vorbereiten")
        apply_tooltip(
            prepare,
            "Bereinigt alle ausgewaehlten Quellen, filtert schlechte Dateien, schreibt "
            "den Trainingskorpus und zeigt den Report im Log.",
        )
        prepare.clicked.connect(self.prepare_sources)
        layout.addWidget(prepare)
        layout.addStretch(1)
        scroll = make_scroll_tab(content)
        index = self.tabs.addTab(scroll, "Quellen")
        self.tabs.setTabToolTip(
            index,
            "Daten sammeln, herunterladen, bereinigen und als Trainingskorpus vorbereiten.",
        )

    def _build_training_tab(self) -> None:
        content = QWidget()
        layout = QVBoxLayout(content)

        intro = QLabel(
            "Training: zuerst Modell und Trainingsdatei waehlen, dann Hardware und "
            "Ressourcen setzen. Beim Fortsetzen bleiben Architekturwerte aus dem "
            "Checkpoint massgeblich."
        )
        intro.setWordWrap(True)
        apply_tooltip(
            intro,
            "Dieser Tab startet nur Trainingslaeufe. Fertige Trainingsdateien werden "
            "im Quellen-Tab vorbereitet und erscheinen hier im Dropdown. Wenn du ein "
            "bestehendes Modell fortsetzt, nutzt Aion die Architektur aus dessen "
            "Checkpoint, damit Kontextlaenge und MoE-Form nicht versehentlich "
            "gewechselt werden.",
        )
        layout.addWidget(intro)

        form_widget = QWidget()
        form = QFormLayout(form_widget)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.training_model_choice = QComboBox()
        self.training_model_choice.currentIndexChanged.connect(
            self.on_training_model_choice_changed
        )
        self.train_data = QComboBox()
        self.train_data.setMinimumContentsLength(40)
        apply_tooltip(
            self.train_data,
            "Dropdown aller gefundenen Trainingsdateien. Die Anzeige bleibt kurz; "
            "der vollstaendige Pfad steht im Tooltip. Neue Korpora erzeugst du im "
            "Quellen-Tab.",
        )
        train_data_row = QHBoxLayout()
        train_data_row.addWidget(self.train_data)
        choose_train_data = QPushButton("Auswaehlen")
        apply_tooltip(
            choose_train_data,
            "Fuegt eine vorhandene UTF-8-Textdatei als Trainingsdatei hinzu und "
            "waehlt sie im Dropdown aus. Normalerweise kommen Trainingsdateien aus "
            "dem Quellen-Tab.",
        )
        choose_train_data.clicked.connect(self.choose_training_file)
        train_data_row.addWidget(choose_train_data)
        self.train_tokenizer_path = QLineEdit()
        train_tokenizer_row = QHBoxLayout()
        train_tokenizer_row.addWidget(self.train_tokenizer_path)
        choose_train_tokenizer = QPushButton("Auswaehlen")
        apply_tooltip(
            choose_train_tokenizer,
            "Waehlt eine Hugging-Face-tokenizers JSON-Datei. Leer bedeutet beim "
            "neuen Training tokenizers/aion_bpe.json; beim Fortsetzen nimmt Aion "
            "den tokenizer.json-Sidecar des Checkpoints.",
        )
        choose_train_tokenizer.clicked.connect(self.choose_training_tokenizer)
        train_tokenizer_row.addWidget(choose_train_tokenizer)
        self.eval_data = QComboBox()
        self.eval_data.setMinimumContentsLength(40)
        apply_tooltip(
            self.eval_data,
            "Optionale Validierungsdatei aus derselben Trainingsdateien-Liste. "
            "Wenn hier eine Datei gewaehlt ist, berechnet Aion zwischendurch "
            "Eval-Loss und Perplexity ohne Gradienten, damit du Ueberanpassung "
            "frueher siehst.",
        )
        self.device_choice = HardwareSelectionWidget("Training")
        self.resume_training = QCheckBox()
        self.resume_checkpoint = QLineEdit("checkpoints/latest.pt")
        self.resume_checkpoint.setReadOnly(True)
        resume_checkpoint_row = QHBoxLayout()
        resume_checkpoint_row.addWidget(self.resume_checkpoint)
        self.steps = QSpinBox()
        self.steps.setRange(1, 10_000_000)
        self.steps.setValue(500)
        self.data_start_char = QSpinBox()
        self.data_start_char.setRange(0, 2_000_000_000)
        self.data_max_chars = QSpinBox()
        self.data_max_chars.setRange(0, 2_000_000_000)
        self.data_stride = QSpinBox()
        self.data_stride.setRange(0, 2_000_000_000)
        self.data_stride.setValue(1)
        self.eval_every = QSpinBox()
        self.eval_every.setRange(1, 10_000_000)
        self.eval_every.setValue(100)
        self.eval_batches = QSpinBox()
        self.eval_batches.setRange(1, 10_000)
        self.eval_batches.setValue(4)
        self.profile_steps = QSpinBox()
        self.profile_steps.setRange(0, 100_000)
        self.profile_steps.setValue(0)
        self.profile_warmup_steps = QSpinBox()
        self.profile_warmup_steps.setRange(0, 100_000)
        self.profile_warmup_steps.setValue(1)
        self.profile_memory = QCheckBox()
        self.profile_memory.setChecked(True)
        self.profile_with_stack = QCheckBox()
        self.profile_row_limit = QSpinBox()
        self.profile_row_limit.setRange(1, 1000)
        self.profile_row_limit.setValue(10)
        self.tensorboard_enabled = QCheckBox()
        self.tensorboard_log_dir = QLineEdit()
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 4096)
        self.batch_size.setValue(16)
        self.context_length = QSpinBox()
        self.context_length.setRange(8, 8192)
        self.context_length.setValue(128)
        self.position_encoding = QComboBox()
        self.position_encoding.addItems(list(POSITION_ENCODING_CHOICES))
        self.rope_theta = QDoubleSpinBox()
        self.rope_theta.setRange(1.0, 1_000_000_000.0)
        self.rope_theta.setDecimals(1)
        self.rope_theta.setSingleStep(1000.0)
        self.rope_theta.setValue(10_000.0)
        self.feed_forward_variant = QComboBox()
        self.feed_forward_variant.addItems(list(FEED_FORWARD_VARIANT_CHOICES))
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setRange(0.00000001, 10.0)
        self.learning_rate.setDecimals(8)
        self.learning_rate.setSingleStep(0.0001)
        self.learning_rate.setValue(0.0003)
        self.min_learning_rate = QDoubleSpinBox()
        self.min_learning_rate.setRange(0.0, 10.0)
        self.min_learning_rate.setDecimals(8)
        self.min_learning_rate.setSingleStep(0.00001)
        self.lr_schedule = QComboBox()
        self.lr_schedule.addItems(list(LEARNING_RATE_SCHEDULE_CHOICES))
        self.lr_warmup_steps = QSpinBox()
        self.lr_warmup_steps.setRange(0, 10_000_000)
        self.weight_decay = QDoubleSpinBox()
        self.weight_decay.setRange(0.0, 10.0)
        self.weight_decay.setDecimals(5)
        self.weight_decay.setSingleStep(0.01)
        self.weight_decay.setValue(0.1)
        self.optimizer_choice = QComboBox()
        self.optimizer_choice.addItems(list(OPTIMIZER_CHOICES))
        self.grad_clip = QDoubleSpinBox()
        self.grad_clip.setRange(0.0, 10_000.0)
        self.grad_clip.setDecimals(3)
        self.grad_clip.setSingleStep(0.1)
        self.grad_clip.setValue(1.0)
        self.cpu_threads = QSpinBox()
        self.cpu_threads.setRange(0, 256)
        self.num_workers = QSpinBox()
        self.num_workers.setRange(0, 128)
        self.data_seed = QSpinBox()
        self.data_seed.setRange(0, 2_000_000_000)
        self.pin_memory = QCheckBox()
        self.ram_limit = QDoubleSpinBox()
        self.ram_limit.setRange(0.0, 4096.0)
        self.ram_limit.setDecimals(2)
        self.vram_fraction = QDoubleSpinBox()
        self.vram_fraction.setRange(0.0, 1.0)
        self.vram_fraction.setSingleStep(0.05)
        self.vram_fraction.setDecimals(2)
        self.amp_enabled = QCheckBox()
        self.amp_enabled.setChecked(True)
        self.amp_dtype = QComboBox()
        self.amp_dtype.addItems(list(AMP_DTYPE_CHOICES))
        self.cpu_offload_layers = QSpinBox()
        self.cpu_offload_layers.setRange(0, 4096)
        self.cpu_offload_layers.setValue(1)
        self.max_steps_per_minute = QDoubleSpinBox()
        self.max_steps_per_minute.setRange(0.0, 1_000_000.0)
        self.step_sleep = QDoubleSpinBox()
        self.step_sleep.setRange(0.0, 60.0)
        self.step_sleep.setDecimals(3)
        self.gradient_checkpointing = QCheckBox()
        self.gradient_checkpointing.setChecked(True)
        self.compile_model = QCheckBox()
        self.gradient_accumulation_steps = QSpinBox()
        self.gradient_accumulation_steps.setRange(1, 1024)
        self.gradient_accumulation_steps.setValue(1)
        self.gradient_accumulation_warmup_steps = QSpinBox()
        self.gradient_accumulation_warmup_steps.setRange(0, 10_000_000)
        self.lora_rank = QSpinBox()
        self.lora_rank.setRange(0, 4096)
        self.lora_rank.setValue(0)
        self.lora_alpha = QDoubleSpinBox()
        self.lora_alpha.setRange(0.01, 4096.0)
        self.lora_alpha.setSingleStep(1.0)
        self.lora_alpha.setDecimals(2)
        self.lora_alpha.setValue(16.0)
        self.lora_dropout = QDoubleSpinBox()
        self.lora_dropout.setRange(0.0, 0.95)
        self.lora_dropout.setSingleStep(0.01)
        self.lora_dropout.setDecimals(3)
        self.lora_dropout.setValue(0.0)
        self.lora_target_modules = QLineEdit(",".join(DEFAULT_LORA_TARGET_MODULES))
        self.lora_use_rslora = QCheckBox()
        self.lora_use_rslora.setChecked(True)
        self.lora_train_bias = QCheckBox()
        self.use_moe = QCheckBox()
        self.use_moe.setChecked(True)
        self.num_experts = QSpinBox()
        self.num_experts.setRange(1, 1024)
        self.num_experts.setValue(4)
        self.experts_per_token = QSpinBox()
        self.experts_per_token.setRange(1, 1024)
        self.experts_per_token.setValue(2)
        self.num_shared_experts = QSpinBox()
        self.num_shared_experts.setRange(0, 1024)
        self.num_shared_experts.setValue(1)
        self.moe_layer_frequency = QSpinBox()
        self.moe_layer_frequency.setRange(1, 1024)
        self.moe_layer_frequency.setValue(1)
        self.moe_aux_loss_weight = QDoubleSpinBox()
        self.moe_aux_loss_weight.setRange(0.0, 10.0)
        self.moe_aux_loss_weight.setSingleStep(0.005)
        self.moe_aux_loss_weight.setDecimals(4)
        self.moe_aux_loss_weight.setValue(0.01)
        self.moe_router_z_loss_weight = QDoubleSpinBox()
        self.moe_router_z_loss_weight.setRange(0.0, 10.0)
        self.moe_router_z_loss_weight.setSingleStep(0.0005)
        self.moe_router_z_loss_weight.setDecimals(5)
        self.moe_router_z_loss_weight.setValue(0.001)
        self.expert_hidden_multiplier = QDoubleSpinBox()
        self.expert_hidden_multiplier.setRange(0.25, 64.0)
        self.expert_hidden_multiplier.setSingleStep(0.25)
        self.expert_hidden_multiplier.setDecimals(2)
        self.expert_hidden_multiplier.setValue(4.0)
        self.routed_expert_hidden_multiplier = QDoubleSpinBox()
        self.routed_expert_hidden_multiplier.setRange(0.25, 64.0)
        self.routed_expert_hidden_multiplier.setSingleStep(0.25)
        self.routed_expert_hidden_multiplier.setDecimals(2)
        self.routed_expert_hidden_multiplier.setValue(1.0)
        self.shared_expert_hidden_multiplier = QDoubleSpinBox()
        self.shared_expert_hidden_multiplier.setRange(0.25, 64.0)
        self.shared_expert_hidden_multiplier.setSingleStep(0.25)
        self.shared_expert_hidden_multiplier.setDecimals(2)
        self.shared_expert_hidden_multiplier.setValue(4.0)
        self.mtp_depth = QSpinBox()
        self.mtp_depth.setRange(1, 128)
        self.mtp_depth.setValue(1)
        self.mtp_loss_weight = QDoubleSpinBox()
        self.mtp_loss_weight.setRange(0.0, 10.0)
        self.mtp_loss_weight.setSingleStep(0.05)
        self.mtp_loss_weight.setDecimals(3)
        self.mtp_loss_weight.setValue(0.0)
        self.resume_training.toggled.connect(self.update_resume_architecture_controls)

        form.addRow(self._section_label("1. Modell und Daten"))
        add_explained_row(
            form,
            "Modell",
            self.training_model_choice,
            "Aktives Modell fuer diesen Trainingslauf. Die GUI nutzt automatisch "
            "models/<modell>/checkpoints/latest.pt und den passenden Control-Ordner.",
        )
        add_explained_row(
            form,
            "Trainingsdatei",
            train_data_row,
            "Bereinigte UTF-8-Datei, aus der das Modell Token-Bloecke lernt. "
            "Vorher Quellen im Quellen-Tab vorbereiten; danach hier ohne Pfad aus "
            "dem Dropdown waehlen.",
        )
        add_explained_row(
            form,
            "Tokenizer JSON (leer = Standard)",
            train_tokenizer_row,
            "Trainierter HF-ByteLevel-BPE-Tokenizer aus dem Quellen-Tab. Leer nutzt "
            "bei neuem Training tokenizers/aion_bpe.json; beim Fortsetzen muss der "
            "Checkpoint seinen tokenizer.json-Sidecar besitzen.",
        )
        add_explained_row(
            form,
            "Validierungsdatei",
            self.eval_data,
            "Optionaler Korpus fuer Eval-Loss. Aion nutzt model.eval() und "
            "torch.no_grad(), damit keine Gradienten oder Optimizer-Updates auf "
            "dieser Datei entstehen. Im Log erscheinen eval_loss und eval_ppl; "
            "bei besserem Eval-Loss speichert Aion zusaetzlich best.pt neben "
            "latest.pt. "
            "'Keine Validierung' laesst den bisherigen Trainingsablauf unveraendert.",
        )
        form.addRow(self._section_label("2. Hardware und Fortsetzen"))
        add_explained_row(
            form,
            "Hardware ankreuzen",
            self.device_choice,
            "Kreuze CPU, Intel-XPU oder CUDA/ROCm-Devices fuer Training an. "
            "Ein Accelerator allein nutzt nur dieses Device; Accelerator plus CPU "
            "aktiviert CPU/RAM-Offload und kann spaeter aus demselben Checkpoint "
            "auf anderer Hardware fortgesetzt werden.",
        )
        add_explained_row(
            form,
            "Von Checkpoint fortsetzen",
            self.resume_training,
            "Aktivieren, wenn ein unterbrochenes Training aus einem vorhandenen "
            "Checkpoint weiterlaufen soll.",
        )
        add_explained_row(
            form,
            "Automatischer Resume-Checkpoint",
            resume_checkpoint_row,
            "Wird aus der Modellauswahl gesetzt. Normalerweise nicht manuell aendern; "
            "fortsetzen heisst: dieses Modell nimmt seinen eigenen latest.pt.",
        )
        form.addRow(self._section_label("3. Trainingsdauer und Datenausschnitt"))
        add_explained_row(
            form,
            "Steps",
            self.steps,
            "Anzahl Schritte fuer diesen Start. Beim Fortsetzen eines Modell-Checkpoints "
            "addiert die GUI diese Schritte auf den letzten gespeicherten Step. Ein "
            "Schritt verarbeitet Batch Size mal Kontextlaenge Tokens; der Start-Log "
            "zeigt daraus den Tokenplan, Dataset-Paesse und Token/Parameter-Verhaeltnisse.",
        )
        add_explained_row(
            form,
            "Daten Start-Zeichen",
            self.data_start_char,
            "Startposition in der Trainingsdatei. Damit kann ein spaeterer Abschnitt "
            "einer grossen Korpusdatei trainiert werden.",
        )
        add_explained_row(
            form,
            "Daten Max-Zeichen (0 = alle)",
            self.data_max_chars,
            "Maximale Anzahl Zeichen ab Startposition. 0 bedeutet: bis zum Ende der Datei lesen.",
        )
        add_explained_row(
            form,
            "Daten Stride (0 = Kontext)",
            self.data_stride,
            "Token-Abstand zwischen Trainingsfenstern. 1 nutzt jedes moegliche "
            "Sliding-Window und liefert die meisten Trainingsbloecke. 0 nutzt die "
            "aktuelle Kontextlaenge als Schrittweite, also HF-artige volle Chunks "
            "mit viel weniger Ueberlappung und weniger Duplikation. Zu kurze "
            "Rest-Chunks am Dateiende werden verworfen.",
        )
        form.addRow(self._section_label("4. Validierung"))
        add_explained_row(
            form,
            "Eval alle n Steps",
            self.eval_every,
            "Intervall fuer Validierungs-Loss, wenn eine Validierungsdatei gewaehlt "
            "ist. Hoehere Werte stoeren das Training weniger; niedrigere Werte zeigen "
            "schneller, ob Loss und Perplexity ausserhalb der Trainingsdaten steigen. "
            "Der Metrikverlauf schreibt bei jeder Validierung auch die Differenz aus "
            "Eval-Loss und dem aktuellen Trainings-Loss; sie ist ein Warnsignal, aber "
            "kein alleiniger Beweis fuer Generalisierung oder Overfitting. Ein neuer "
            "bester Eval-Loss schreibt best.pt/best.safetensors.",
        )
        add_explained_row(
            form,
            "Eval Batches",
            self.eval_batches,
            "Maximale Anzahl Validierungsbatches pro Eval-Lauf. Wenige Batches sind "
            "schnell und speichersparend; mehr Batches liefern einen stabileren "
            "Schaetzwert.",
        )
        form.addRow(self._section_label("5. Profiler"))
        add_explained_row(
            form,
            "Profiler Steps (0 = aus)",
            self.profile_steps,
            "Optionales PyTorch-Profiling fuer genau diese Anzahl Trainingssteps. "
            "0 laesst den Profiler komplett aus. Profiling erzeugt deutlichen "
            "Overhead und ist nur fuer kurze Diagnosefenster gedacht.",
        )
        add_explained_row(
            form,
            "Profiler Warmup Steps",
            self.profile_warmup_steps,
            "Anzahl normaler Trainingssteps vor dem Profiling-Fenster. Das vermeidet, "
            "dass Start-, Cache- oder Compile-Overhead die Messung dominiert.",
        )
        add_explained_row(
            form,
            "Profiler Speicher erfassen",
            self.profile_memory,
            "Erfasst zusaetzlich Speicherwerte pro Operation. Hilft beim Finden von "
            "RAM/VRAM-Kostentreibern, macht Profiling aber etwas teurer.",
        )
        add_explained_row(
            form,
            "Profiler Python-Stack",
            self.profile_with_stack,
            "Erfasst Datei- und Zeileninformationen fuer Operationen. Nur aktivieren, "
            "wenn du tiefer debuggen willst, weil Stack-Erfassung viel Overhead erzeugt.",
        )
        add_explained_row(
            form,
            "Profiler Tabellenzeilen",
            self.profile_row_limit,
            "Maximale Anzahl Zeilen in der Profiler-Zusammenfassung. Die GUI schreibt "
            "Texttabelle und Chrome-Trace nach models/<modell>/profiles.",
        )
        add_explained_row(
            form,
            "TensorBoard Logging",
            self.tensorboard_enabled,
            "Schreibt zusaetzlich zu trainer_metrics.jsonl TensorBoard-Eventdateien "
            "fuer Loss, Learning Rate, RAM, Eval-Perplexity und MoE-Routing. Nutze "
            "das, wenn du Kurven mehrerer Trainingslaeufe vergleichen willst. "
            "Dafuer muss das optionale tensorboard-Extra installiert sein.",
        )
        add_explained_row(
            form,
            "TensorBoard Logdir",
            self.tensorboard_log_dir,
            "Optionaler Zielordner fuer TensorBoard-Events. Leer bedeutet: "
            "models/<modell>/tensorboard. Danach kannst du TensorBoard mit "
            "`tensorboard --logdir models` oder gezielt mit diesem Ordner starten.",
        )
        form.addRow(self._section_label("6. Batch, Kontext und Optimizer"))
        add_explained_row(
            form,
            "Batch Size",
            self.batch_size,
            "Anzahl Sequenzen pro Micro-Step. Groesser ist schneller, braucht aber mehr RAM/VRAM.",
        )
        add_explained_row(
            form,
            "Kontextlaenge",
            self.context_length,
            "Tokenlaenge pro Trainingsblock. Groessere Werte lernen laengere Abhaengigkeiten, "
            "kosten aber deutlich mehr Speicher. Beim Fortsetzen eines Checkpoints wird "
            "die Kontextlaenge aus dem Checkpoint genutzt.",
        )
        add_explained_row(
            form,
            "Positionskodierung",
            self.position_encoding,
            "rope nutzt Rotary Position Embedding: Positionen werden in Query/Key rotiert "
            "und liefern relative Positionsinformation direkt in der Attention. Das ist "
            "fuer neue Modelle der bevorzugte Pfad. learned nutzt die alte gelernte "
            "Positions-Tabelle und bleibt fuer vorhandene Checkpoints ladbar.",
        )
        add_explained_row(
            form,
            "RoPE theta",
            self.rope_theta,
            "Frequenzbasis fuer Rotary Position Embedding. 10000 ist der etablierte "
            "Standardwert. Wirkt nur, wenn Positionskodierung auf rope steht; beim "
            "Fortsetzen eines Checkpoints kommt der Wert aus dem Checkpoint.",
        )
        add_explained_row(
            form,
            "Feed-Forward Variante",
            self.feed_forward_variant,
            "Architektur der Transformer-Feed-Forward-Schichten und MoE-Experten. "
            "swiglu/geglu/glu/bilinear nutzen einen GLU-artigen Gate-Pfad aus zwei "
            "linearen Projektionen; dabei wird die Hidden-Groesse auf 2/3 skaliert, "
            "damit das Parameterbudget nahe am klassischen GELU-FFN bleibt. gelu "
            "ist der alte Pfad und bleibt fuer Legacy-Checkpoints verfuegbar.",
        )
        add_explained_row(
            form,
            "Learning Rate",
            self.learning_rate,
            "Grund-Lernrate des AdamW-Optimizers. Zu hoch wird instabil, zu niedrig lernt langsam.",
        )
        add_explained_row(
            form,
            "Min Learning Rate (0 = konstant)",
            self.min_learning_rate,
            "Endwert fuer Cosine Decay. 0 laesst die Lernrate nach Warmup konstant. "
            "Beim Transformer-Lernratenplan wird dieses Feld nicht benutzt.",
        )
        add_explained_row(
            form,
            "LR Schedule",
            self.lr_schedule,
            "cosine ist Aions bisheriger Plan: optionaler Warmup, dann Cosine Decay "
            "bis zur Min Learning Rate oder konstant. transformer folgt dem Annotated "
            "Transformer/Noam-Plan: linearer Warmup, danach Abfall proportional zur "
            "inversen Quadratwurzel der Schrittzahl und skaliert mit d_model^-0.5.",
        )
        add_explained_row(
            form,
            "LR Warmup Steps",
            self.lr_warmup_steps,
            "Anzahl Schritte, in denen die Lernrate langsam ansteigt. Fuer "
            "LR Schedule=transformer muss dieser Wert groesser als 0 sein.",
        )
        add_explained_row(
            form,
            "Weight Decay",
            self.weight_decay,
            "Decoupled Weight Decay im AdamW/AdamW8bit-Optimizer. Das ist keine "
            "zusaetzliche L2-Strafe im Loss, sondern wird getrennt vom "
            "Gradienten-Update angewendet. Hilft gegen Ueberanpassung, kann bei "
            "sehr kleinen Tests aber reduziert werden.",
        )
        add_explained_row(
            form,
            "Optimizer",
            self.optimizer_choice,
            "adamw ist der stabile PyTorch-Standard. adamw8bit nutzt bitsandbytes "
            "AdamW8bit, um Optimizer-State-Speicher zu sparen. Wenn bitsandbytes "
            "in dieser Runtime oder auf deinem Backend nicht nutzbar ist, bricht "
            "Aion klar ab statt still auf AdamW zurueckzufallen.",
        )
        add_explained_row(
            form,
            "Gradient Clip (0 = aus)",
            self.grad_clip,
            "Begrenzt Gradienten, damit einzelne Ausreisser das Training nicht sprengen. "
            "0 deaktiviert Clipping.",
        )
        form.addRow(self._section_label("7. Ressourcen und Speicher"))
        add_explained_row(
            form,
            "CPU Threads (0 = auto)",
            self.cpu_threads,
            "Maximale PyTorch-CPU-Threads. Niedriger setzen, wenn der PC bedienbar bleiben soll.",
        )
        add_explained_row(
            form,
            "DataLoader Workers",
            self.num_workers,
            "Zahl zusaetzlicher Ladeprozesse fuer Trainingsbatches. 0 ist unter "
            "Windows und bei kleinen Textdateien am robustesten. Hoehere Werte "
            "koennen grosse Korpora schneller liefern, brauchen aber mehr RAM und "
            "koennen auf OneDrive-Dateien mehr I/O-Druck erzeugen.",
        )
        add_explained_row(
            form,
            "Daten Seed (0 = Trainings Seed)",
            self.data_seed,
            "Optionaler Seed nur fuer die Batch-Reihenfolge des DataLoaders. "
            "Damit kannst du die Datenreihenfolge reproduzierbar halten, ohne "
            "den normalen Modell-/Dropout-Seed umzudeuten. 0 nutzt Aions "
            "Standardverhalten.",
        )
        add_explained_row(
            form,
            "CUDA Pinned Memory",
            self.pin_memory,
            "Aktiviert PyTorch-Pinned-Memory fuer schnellere CPU-zu-NVIDIA-GPU-Transfers. "
            "Aion setzt es nur bei CUDA wirklich aktiv; auf CPU und Intel XPU "
            "bleibt es aus und wird im Log transparent gemeldet.",
        )
        add_explained_row(
            form,
            "RAM Limit GB (0 = aus)",
            self.ram_limit,
            "Weiches RAM-Limit. Wenn Aion mehr Prozess-RAM nutzt, beendet es den Lauf "
            "kontrolliert mit Checkpoint.",
        )
        add_explained_row(
            form,
            "CUDA VRAM Anteil (0 = aus)",
            self.vram_fraction,
            "Hartes PyTorch-CUDA-Speicherlimit als Anteil des sichtbaren NVIDIA-GPU-Speichers. "
            "Wirkt nur bei CUDA.",
        )
        add_explained_row(
            form,
            "AMP Mixed Precision",
            self.amp_enabled,
            "Aktiviert PyTorch Automatic Mixed Precision auf CUDA/XPU. Das spart oft "
            "VRAM und kann schneller sein; bei Instabilitaet ausschalten.",
        )
        add_explained_row(
            form,
            "AMP dtype",
            self.amp_dtype,
            "Autocast-Datentyp fuer AMP. 'auto' nutzt PyTorchs Backend-Standard. "
            "float16 nutzt GradScaler; bfloat16 ist oft stabiler, falls vom Backend "
            "gut unterstuetzt.",
        )
        add_explained_row(
            form,
            "CPU Offload Layer (+cpu)",
            self.cpu_offload_layers,
            "Anzahl letzter Transformer-Layer, die in '+cpu'-Modi auf CPU liegen. Spart "
            "GPU-Speicher, ist aber langsamer.",
        )
        add_explained_row(
            form,
            "Max Steps/Minute (0 = aus)",
            self.max_steps_per_minute,
            "Bremst das Training fuer geringere Auslastung oder leiseren Betrieb. 0 ist aus.",
        )
        add_explained_row(
            form,
            "Pause pro Step Sekunden",
            self.step_sleep,
            "Fuegt nach jedem Step eine feste Wartezeit ein. Praktisch, wenn CPU/GPU "
            "nicht dauerhaft voll laufen sollen.",
        )
        add_explained_row(
            form,
            "Activation Checkpointing",
            self.gradient_checkpointing,
            "Spart Speicher, indem Aktivierungen beim Rueckwaertslauf neu berechnet werden. "
            "Langsamer, aber oft noetig bei knappen Ressourcen. Bei Sparse MoE "
            "deaktiviert Aion diese Option automatisch, weil dynamisches "
            "Expert-Routing beim Recompute andere Tensorformen erzeugen kann.",
        )
        add_explained_row(
            form,
            "torch.compile",
            self.compile_model,
            "Experimentelle PyTorch-Kompilierung fuer stabile dense CPU/CUDA-Laeufe. "
            "Der erste Step kann laenger dauern. Aion deaktiviert diese Option "
            "automatisch fuer Sparse MoE, Intel XPU und +cpu-Offload, weil dort "
            "dynamisches Routing oder mehrere Devices Graph-Breaks und Recompiles "
            "erzeugen koennen.",
        )
        add_explained_row(
            form,
            "Gradient Accumulation Steps",
            self.gradient_accumulation_steps,
            "Sammelt mehrere kleine Micro-Batches vor einem Optimizer-Schritt. Spart "
            "Speicher und simuliert groessere Batches. Es aendert nicht die Zahl der "
            "gesehenen Tokens, sondern nur die Zahl der Optimizer-Updates.",
        )
        add_explained_row(
            form,
            "Gradient Accumulation Warmup",
            self.gradient_accumulation_warmup_steps,
            "Laesst die effektive Accumulation ueber diese Anzahl Optimizer-Updates "
            "von 1 bis zum eingestellten Zielwert ansteigen. Das folgt der Idee "
            "grosser GPT-Laeufe, den Batch anfangs kleiner zu halten, bleibt aber "
            "VRAM-freundlich, weil die echte Batch Size nicht sprunghaft waechst. "
            "0 deaktiviert die Rampe.",
        )
        form.addRow(self._section_label("8. LoRA Adapter-Finetuning"))
        add_explained_row(
            form,
            "LoRA Rank (0 = aus)",
            self.lora_rank,
            "Aktiviert Low-Rank-Adapter nach HF PEFT LoRA. 0 trainiert das ganze Modell "
            "wie bisher; groessere Werte frieren die Basisgewichte ein und trainieren "
            "nur kleine Adapter. Gute Startwerte fuer kleine Modelle sind 4 bis 16.",
        )
        add_explained_row(
            form,
            "LoRA Alpha",
            self.lora_alpha,
            "Skalierungsfaktor der Adapter. Zusammen mit dem Rank steuert er, wie stark "
            "die LoRA-Aenderung in den gefrorenen Linear-Layer einfliesst.",
        )
        add_explained_row(
            form,
            "LoRA Dropout",
            self.lora_dropout,
            "Dropout im Adapterpfad. 0 ist stabil fuer kleine Daten; leichte Werte wie "
            "0.05 koennen bei groesseren oder rauschigen Fine-Tuning-Daten helfen.",
        )
        add_explained_row(
            form,
            "LoRA Zielmodule",
            self.lora_target_modules,
            "Kommagetrennte Modulnamen. Standard ist Attention qkv und proj, weil dort "
            "Adapter-Finetuning sehr speichersparend wirkt. 'all-linear' waehlt alle "
            "Linear-Layer.",
        )
        add_explained_row(
            form,
            "rsLoRA Skalierung",
            self.lora_use_rslora,
            "Nutzt alpha/sqrt(rank) statt alpha/r. Die HF-Quelle beschreibt diese "
            "rank-stabilisierte Variante als robuster bei groesseren Ranks.",
        )
        add_explained_row(
            form,
            "Bias mittrainieren",
            self.lora_train_bias,
            "Laesst Bias-Parameter zusaetzlich zu LoRA trainierbar. Meist aus lassen; "
            "einschalten, wenn bewusst etwas mehr Anpassung gewuenscht ist.",
        )
        form.addRow(self._section_label("9. Sparse MoE und Zusatzverluste"))
        add_explained_row(
            form,
            "Sparse MoE aktiv",
            self.use_moe,
            "Aktiviert Mixture-of-Experts. Pro Token werden nur wenige Experten genutzt, "
            "wodurch mehr Kapazitaet bei weniger aktiver Rechenlast moeglich ist.",
        )
        add_explained_row(
            form,
            "Experten gesamt",
            self.num_experts,
            "Anzahl routed Experts im MoE-Layer. Mehr Experten erhoehen Gesamtparameter "
            "und Spezialisierungspotenzial.",
        )
        add_explained_row(
            form,
            "Aktive Experten pro Token",
            self.experts_per_token,
            "Wie viele routed Experts je Token wirklich berechnet werden. Muss kleiner "
            "oder gleich Experten gesamt sein.",
        )
        add_explained_row(
            form,
            "Gemeinsame Experten",
            self.num_shared_experts,
            "Shared Experts sehen jedes Token und tragen allgemeines Wissen, waehrend "
            "routed Experts spezialisieren.",
        )
        add_explained_row(
            form,
            "MoE alle n Layer",
            self.moe_layer_frequency,
            "Bestimmt, wie oft Feed-Forward-Layer als MoE statt dense gebaut werden. "
            "1 bedeutet jeder Layer.",
        )
        add_explained_row(
            form,
            "MoE Aux Loss Gewicht",
            self.moe_aux_loss_weight,
            "Gewicht fuer Load-Balancing, damit der Router Experten gleichmaessiger nutzt.",
        )
        add_explained_row(
            form,
            "Router Z-Loss Gewicht",
            self.moe_router_z_loss_weight,
            "Stabilisiert Router-Logits und kann Routing-Kollaps reduzieren.",
        )
        add_explained_row(
            form,
            "Dense Hidden Multiplikator",
            self.expert_hidden_multiplier,
            "Hidden-Groesse normaler dense Feed-Forward-Layer relativ zur Embedding-Dimension.",
        )
        add_explained_row(
            form,
            "Routed Expert Hidden Multiplikator",
            self.routed_expert_hidden_multiplier,
            "Hidden-Groesse der routed Experts. Kleinere routed Experts passen zu "
            "fine-grained MoE.",
        )
        add_explained_row(
            form,
            "Shared Expert Hidden Multiplikator",
            self.shared_expert_hidden_multiplier,
            "Hidden-Groesse der Shared Experts, die jedes Token sehen.",
        )
        add_explained_row(
            form,
            "MTP Horizont (1 = aus)",
            self.mtp_depth,
            "Multi-Token-Prediction-Horizont. 1 deaktiviert MTP, groessere Werte trainieren "
            "zusaetzliche Zukunftstoken.",
        )
        add_explained_row(
            form,
            "MTP Loss Gewicht",
            self.mtp_loss_weight,
            "Gewicht des Multi-Token-Prediction-Zusatzverlusts. 0 deaktiviert den Zusatzloss.",
        )
        layout.addWidget(form_widget)

        train_buttons = QHBoxLayout()
        start = QPushButton("Training starten")
        apply_tooltip(
            start,
            "Startet einen neuen Trainingsprozess mit den aktuellen Einstellungen.",
        )
        start.clicked.connect(self.start_training)
        pause = QPushButton("Pause speichern")
        apply_tooltip(
            pause,
            "Speichert den aktuellen Modell-Checkpoint und beendet den Trainingsprozess. "
            "Danach kannst du ein anderes Modell starten oder morgen hier fortsetzen.",
        )
        pause.clicked.connect(self.pause_training_for_switch)
        resume = QPushButton("Fortsetzen")
        apply_tooltip(
            resume,
            "Entfernt das Pause-Flag, damit ein pausiertes Training weiterlaeuft.",
        )
        resume.clicked.connect(lambda: self.control_training("resume"))
        stop = QPushButton("Stop/Abbrechen")
        apply_tooltip(
            stop,
            "Setzt das Stop-Flag. Das Training beendet sich kontrolliert und schreibt latest.pt.",
        )
        stop.clicked.connect(lambda: self.control_training("stop"))
        status = QPushButton("Status")
        apply_tooltip(status, "Zeigt den aktuellen Pause-/Stop-Status im Logfenster.")
        status.clicked.connect(lambda: self.control_training("status"))
        clear_stop = QPushButton("Stop-Flag loeschen")
        apply_tooltip(
            clear_stop,
            "Entfernt ein altes Stop-Flag vor einem neuen Trainingslauf.",
        )
        clear_stop.clicked.connect(lambda: self.control_training("clear-stop"))
        for button in (start, pause, resume, stop, status, clear_stop):
            train_buttons.addWidget(button)
        layout.addLayout(train_buttons)
        layout.addStretch(1)
        scroll = make_scroll_tab(content)
        index = self.tabs.addTab(scroll, "Training")
        self.tabs.setTabToolTip(
            index,
            "Training starten, pausieren, fortsetzen und Ressourcen/MoE-Parameter setzen.",
        )

    def _build_prompt_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()
        self.prompt_model_choice = QComboBox()
        self.prompt_model_choice.currentIndexChanged.connect(self.on_prompt_model_choice_changed)
        self.checkpoint_path = QLineEdit("checkpoints/latest.pt")
        self.checkpoint_path.setReadOnly(True)
        checkpoint_row = QHBoxLayout()
        checkpoint_row.addWidget(self.checkpoint_path)
        self.prompt_context_files = QLineEdit()
        context_row = QHBoxLayout()
        context_row.addWidget(self.prompt_context_files)
        choose_context = QPushButton("Auswaehlen")
        apply_tooltip(
            choose_context,
            "Waehlt eine oder mehrere Kontextdateien fuer Grounding. Mehrere Dateien "
            "werden intern mit Semikolon getrennt.",
        )
        choose_context.clicked.connect(self.choose_prompt_context_files)
        context_row.addWidget(choose_context)
        self.few_shot_file = QLineEdit()
        few_shot_row = QHBoxLayout()
        few_shot_row.addWidget(self.few_shot_file)
        choose_few_shot = QPushButton("Auswaehlen")
        apply_tooltip(
            choose_few_shot,
            "Waehlt eine JSONL-Datei mit Few-Shot-Demonstrationen. Jede nicht leere "
            "Zeile braucht die Felder prompt und completion; prompt endet genau dort, "
            "wo completion im Beispiel beginnen soll.",
        )
        choose_few_shot.clicked.connect(self.choose_few_shot_file)
        few_shot_row.addWidget(choose_few_shot)
        self.few_shot_max_examples = QSpinBox()
        self.few_shot_max_examples.setRange(0, 100_000)
        self.few_shot_max_examples.setValue(0)
        self.grounding_max_chars = QSpinBox()
        self.grounding_max_chars.setRange(1, 10_000_000)
        self.grounding_max_chars.setValue(16_000)
        self.prompt_device_choice = HardwareSelectionWidget(
            "Prompting",
            openvino_npu_prompting=True,
        )
        self.inference_backend = QComboBox()
        self.inference_backend.addItem("PyTorch", "torch")
        self.inference_backend.addItem("OpenVINO", "openvino")
        self.openvino_device = QComboBox()
        self.openvino_device.addItems(["AUTO", "CPU", "GPU", "NPU"])
        self.prompt_cpu_offload_layers = QSpinBox()
        self.prompt_cpu_offload_layers.setRange(0, 4096)
        self.prompt_cpu_offload_layers.setValue(1)
        self.strict_grounding = QCheckBox()
        self.strict_grounding.setChecked(False)
        self.json_output = QCheckBox()
        self.prompt = QTextEdit()
        self.prompt.setPlainText("Kuenstliche Intelligenz ist")
        self.max_new_tokens = QSpinBox()
        self.max_new_tokens.setRange(1, 4096)
        self.max_new_tokens.setValue(80)
        self.decoding_strategy = QComboBox()
        self.decoding_strategy.addItems(list(DECODING_STRATEGIES))
        self.decoding_strategy.setCurrentText("auto")
        self.num_beams = QSpinBox()
        self.num_beams.setRange(1, 64)
        self.num_beams.setValue(1)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 5.0)
        self.temperature.setDecimals(2)
        self.temperature.setValue(0.8)
        self.top_p = QDoubleSpinBox()
        self.top_p.setRange(0.0, 1.0)
        self.top_p.setSingleStep(0.05)
        self.top_p.setDecimals(2)
        self.top_p.setValue(0.0)
        self.reasoning_mode = QCheckBox("DeepSeek-R1-naher Reasoning-Modus")
        self.reasoning_mode.toggled.connect(self.apply_reasoning_prompt_defaults)
        add_explained_row(
            form,
            "Modell",
            self.prompt_model_choice,
            "Modell fuer Prompting/Benutzung. Die GUI nimmt automatisch den neuesten "
            "Checkpoint dieses Modells.",
        )
        add_explained_row(
            form,
            "Automatischer Checkpoint",
            checkpoint_row,
            "Wird aus der Modellauswahl gesetzt. Vor dem ersten Prompting muss fuer "
            "dieses Modell ein Training einen latest.pt erzeugt haben.",
        )
        add_explained_row(
            form,
            "Kontextdateien",
            context_row,
            "Optionale Dateien, aus denen die Antwort belegt werden soll. Mit "
            "striktem Grounding sagt Aion 'Ich weiss es nicht', wenn die Antwort "
            "nicht im Kontext steht.",
        )
        add_explained_row(
            form,
            "Few-Shot Beispiele JSONL",
            few_shot_row,
            "Optionale Demonstrationen nur fuer diesen Prompt. Jede JSONL-Zeile hat "
            "prompt und completion; Aion setzt die Beispiele in dieser Reihenfolge vor "
            "deine Aufgabe. Das trainiert nichts und aendert keine Modellgewichte.",
        )
        add_explained_row(
            form,
            "Few-Shot Max Beispiele (0 = alle)",
            self.few_shot_max_examples,
            "Begrenzt die Zahl der verwendeten JSONL-Zeilen. Weniger, passende Beispiele "
            "lassen mehr Platz im Kontextfenster; 0 nutzt alle validen Beispiele.",
        )
        add_explained_row(
            form,
            "Hardware ankreuzen",
            self.prompt_device_choice,
            "Kreuze die Hardware fuer Prompting an. Ein einzelnes Device laedt "
            "den Checkpoint dort; Accelerator plus CPU nutzt CPU/RAM-Offload.",
        )
        add_explained_row(
            form,
            "Inference Backend",
            self.inference_backend,
            "PyTorch nutzt den normalen Checkpoint direkt. OpenVINO exportiert "
            "den Checkpoint bei Bedarf als OpenVINO IR und fuehrt Inference ueber "
            "OpenVINO Runtime aus.",
        )
        add_explained_row(
            form,
            "OpenVINO Device",
            self.openvino_device,
            "Zielgeraet fuer OpenVINO-Inference: AUTO, CPU, GPU oder NPU. Wird nur "
            "verwendet, wenn Inference Backend = OpenVINO ist. NPU wird geprueft; "
            "dynamische Sparse-MoE-Modelle koennen dort noch am Compiler scheitern.",
        )
        add_explained_row(
            form,
            "CPU Offload Layer (+cpu)",
            self.prompt_cpu_offload_layers,
            "Anzahl letzter Transformer-Layer, die bei '+cpu'-Prompting auf CPU liegen.",
        )
        add_explained_row(
            form,
            "Grounding Zeichenlimit",
            self.grounding_max_chars,
            "Maximale Zeichenmenge aus Kontextdateien. Hoeher gibt mehr Quelleninhalt, "
            "kann aber das Kontextfenster fuellen.",
        )
        add_explained_row(
            form,
            "Striktes Grounding",
            self.strict_grounding,
            "Verlangt Antworten nur aus ausgewaehlten Kontextdateien. Ohne Kontext "
            "antwortet Aion absichtlich mit 'Ich weiss es nicht.'. Fuer freies "
            "Prompting ausgeschaltet lassen.",
        )
        add_explained_row(
            form,
            "JSON Ausgabe",
            self.json_output,
            "Gibt ein maschinenlesbares Objekt mit answer, confidence und unknown aus.",
        )
        add_explained_row(
            form,
            "Prompt",
            self.prompt,
            "Deine Eingabe an das Modell. Fuer Faktenfragen am besten Kontextdateien "
            "und striktes Grounding nutzen.",
        )
        add_explained_row(
            form,
            "Neue Tokens",
            self.max_new_tokens,
            "Maximale Anzahl neu generierter Tokens. Mehr Tokens geben laengere Antworten, "
            "brauchen aber mehr Zeit.",
        )
        add_explained_row(
            form,
            "Decoding Strategie",
            self.decoding_strategy,
            "Legt fest, wie das naechste Token gewaehlt wird. Auto nutzt Beam Search, "
            "wenn Num Beams groesser 1 ist, sonst Sampling bei Temperatur groesser 0 "
            "oder Greedy bei Temperatur 0. Greedy ist stabil fuer kurze sachliche "
            "Antworten, Sampling ist kreativer, Beam Search verfolgt mehrere "
            "Kandidatensequenzen und passt eher zu quellengebundenen Aufgaben.",
        )
        add_explained_row(
            form,
            "Num Beams",
            self.num_beams,
            "Anzahl paralleler Kandidatensequenzen fuer Beam Search. 1 bedeutet "
            "kein Beam Search. Fuer Decoding Strategie 'beam' mindestens 2 setzen.",
        )
        add_explained_row(
            form,
            "Temperatur",
            self.temperature,
            "Sampling-Zufall. Niedriger ist sachlicher, hoeher kreativer und riskanter.",
        )
        add_explained_row(
            form,
            "Top-p (0 = aus)",
            self.top_p,
            "Nucleus Sampling. Werte wie 0.9 bis 0.95 begrenzen die Auswahl auf "
            "wahrscheinliche Tokens. 0 deaktiviert Top-p.",
        )
        add_explained_row(
            form,
            "Reasoning",
            self.reasoning_mode,
            "Setzt Reasoning-nahe Prompting-Defaults. Nuetzlich fuer Aufgaben, bei denen "
            "das Modell erst strukturieren soll.",
        )
        layout.addLayout(form)
        generate = QPushButton("Text generieren")
        apply_tooltip(
            generate,
            "Startet Prompting mit dem gewaehlten Checkpoint und schreibt die Antwort ins Log.",
        )
        generate.clicked.connect(self.generate_text)
        layout.addWidget(generate)
        index = self.tabs.addTab(tab, "Benutzung")
        self.tabs.setTabToolTip(
            index,
            "Checkpoint laden, Prompt eingeben, Grounding steuern und Text generieren.",
        )

    def _build_status_tab(self) -> None:
        tab = QWidget()
        self.status_tab = tab
        layout = QVBoxLayout(tab)
        self.hardware_status = QTextEdit(readOnly=True)
        hardware_label = QLabel("Hardware")
        apply_tooltip(
            hardware_label,
            "Zeigt Torch, CUDA/XPU, CPU/GPU und echte PyTorch-Tensorproben.",
        )
        layout.addWidget(hardware_label)
        apply_tooltip(
            self.hardware_status,
            "Automatisch aktualisierte Hardware- und Runtime-Diagnose. Entspricht "
            "weitgehend 'aion doctor'.",
        )
        layout.addWidget(self.hardware_status)
        refresh = QPushButton("Hardware aktualisieren")
        apply_tooltip(refresh, "Liest Hardwarestatus und PyTorch-Runtime sofort neu ein.")
        refresh.clicked.connect(self.refresh_hardware)
        layout.addWidget(refresh)
        process_label = QLabel("Laufende Aufgaben")
        apply_tooltip(
            process_label,
            "Zeigt dynamisch, welche GUI-Aufgaben gerade als separater Prozess laufen.",
        )
        layout.addWidget(process_label)
        self.process_status_label.setWordWrap(True)
        self.process_status_label.setText(self._format_process_status([]))
        apply_tooltip(
            self.process_status_label,
            "Aktueller Prozessstatus fuer Training, Prompting, Quellenimport und "
            "Downloads. Die Langlaeufer laufen ueber Qt-Prozesse, damit die GUI "
            "bedienbar bleibt.",
        )
        layout.addWidget(self.process_status_label)
        metric_label = QLabel("Trainingsmetriken")
        apply_tooltip(
            metric_label,
            "Zeigt PyQtGraph-Kurven aus trainer_metrics.jsonl fuer das ausgewaehlte "
            "Modell. Die Kurven sind normalisiert, damit Loss, Tokens/s, RAM und "
            "MoE-Auslastung gemeinsam lesbar bleiben.",
        )
        layout.addWidget(metric_label)
        apply_tooltip(
            self.metric_plot_widget,
            "Interaktiver PyQtGraph-Plot: Mausrad zoomt, Ziehen verschiebt, die "
            "Legende zeigt die vorhandenen Trainingsmetriken. Die Y-Achse ist "
            "normalisiert; echte Werte stehen in der Zusammenfassung darunter.",
        )
        layout.addWidget(self.metric_plot_widget)
        plot_buttons = QHBoxLayout()
        refresh_metrics = QPushButton("Metriken aktualisieren")
        apply_tooltip(
            refresh_metrics,
            "Liest trainer_metrics.jsonl fuer das ausgewaehlte Modell neu und "
            "zeichnet den PyQtGraph-Plot sofort neu.",
        )
        refresh_metrics.clicked.connect(lambda: self.refresh_metric_plot_preview())
        export_metrics = QPushButton("Plot exportieren")
        apply_tooltip(
            export_metrics,
            "Exportiert den aktuellen PyQtGraph-Plot als PNG oder SVG.",
        )
        export_metrics.clicked.connect(lambda: self.export_metric_plot())
        plot_buttons.addWidget(refresh_metrics)
        plot_buttons.addWidget(export_metrics)
        layout.addLayout(plot_buttons)
        apply_tooltip(
            self.metric_plot_preview,
            "Zahlenzusammenfassung zu den gezeichneten PyQtGraph-Kurven. Sie zeigt "
            "echte Start-/Aktuellwerte, weil der Plot selbst normalisiert ist.",
        )
        self.metric_plot_preview.setMaximumHeight(115)
        self.metric_plot_preview.setPlainText(
            "Trainingsmetriken: waehle ein Modell oder starte ein Training."
        )
        layout.addWidget(self.metric_plot_preview)
        logs_label = QLabel("Logs")
        apply_tooltip(
            logs_label,
            "Live-Ausgaben von Downloads, Quellenaufbereitung, Training und Prompting.",
        )
        layout.addWidget(logs_label)
        apply_tooltip(
            self.log_output,
            "Hier erscheinen Befehle, Fortschritt, Fehler, Checkpoint-Pfade und "
            "Prompting-Ausgaben.",
        )
        layout.addWidget(self.log_output)
        index = self.tabs.addTab(tab, "Status & Logs")
        self.tabs.setTabToolTip(
            index,
            "Hardwarediagnose und Live-Logs laufender Prozesse anzeigen.",
        )

    def add_source_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Quellen auswaehlen",
            str(self.project_root),
            "Quellen (*.txt *.md *.html *.htm *.py *.js *.ts *.json *.toml *.yaml *.yml "
            "*.rs *.go *.java *.cpp *.c *.h *.sh *.sql *.rst *.pdf);;Alle Dateien (*.*)",
        )
        self._add_sources([Path(file) for file in files])

    def add_source_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Quellenordner auswaehlen",
            str(self.project_root),
        )
        if folder:
            self._add_sources([Path(folder)])

    def choose_prepared_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Bereinigten Korpus speichern",
            str(self.project_root / self.prepared_output.text()),
            "Textdateien (*.txt);;Alle Dateien (*.*)",
        )
        if path:
            self.prepared_output.setText(str(Path(path)))

    def apply_hf_preset(self) -> None:
        preset = self.hf_preset.currentData()
        if not isinstance(preset, DatasetPreset):
            return
        self.hf_dataset.setText(preset.dataset)
        self.hf_config.setText(preset.config)
        self.hf_data_files.clear()
        self.hf_data_dir.clear()
        self.hf_revision.clear()
        self.hf_json_field.clear()
        self.hf_split.setText(preset.split)
        self.hf_text_columns.setText(preset.text_columns)
        self.hf_max_rows.setValue(preset.max_rows)
        self.hf_skip_rows.setValue(0)
        self.hf_shuffle_buffer.setValue(0)
        self.hf_shuffle_seed.setValue(0)
        self.hf_output.setText(preset.output)
        self.hf_streaming.setChecked(preset.streaming)
        self.hf_preset_description.setPlainText(
            f"{preset.description}\n\n"
            f"Dataset: {preset.dataset}\n"
            f"Config: {preset.config or '-'}\n"
            f"Split: {preset.split}\n"
            f"Textspalten: {preset.text_columns or 'auto'}\n"
            f"Startlimit: {preset.max_rows:,} Zeilen"
        )
        apply_tooltip(self.hf_preset, preset.description)

    def choose_training_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Trainingsdatei auswaehlen",
            str(self.project_root),
            "Textdateien (*.txt);;Alle Dateien (*.*)",
        )
        if path:
            self.refresh_training_files(Path(path))

    def choose_training_tokenizer(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Tokenizer JSON auswaehlen",
            str(self.project_root / "tokenizers"),
            "Tokenizer JSON (*.json);;Alle Dateien (*.*)",
        )
        if path:
            self.train_tokenizer_path.setText(str(Path(path)))

    def refresh_training_files(self, select_path: Path | None = None) -> None:
        current_train_path = select_path
        train_combo = getattr(self, "train_data", None)
        eval_combo = getattr(self, "eval_data", None)
        if current_train_path is None and isinstance(train_combo, QComboBox):
            data = train_combo.currentData()
            if data:
                current_train_path = Path(str(data))
        current_eval_path: Path | None = None
        if isinstance(eval_combo, QComboBox):
            data = eval_combo.currentData()
            if data:
                current_eval_path = Path(str(data))

        files = self.discover_training_files()
        for current_path in (current_train_path, current_eval_path):
            if current_path is not None and current_path not in files:
                files.append(current_path)
        files = sorted(files, key=lambda path: (self._training_file_rank(path), path.name.lower()))

        combos: list[tuple[object, Path | None, bool]] = [
            (train_combo, current_train_path, False),
            (eval_combo, current_eval_path, True),
        ]
        for combo, current_path, allow_empty in combos:
            if not isinstance(combo, QComboBox):
                continue
            combo.blockSignals(True)
            combo.clear()
            if allow_empty:
                combo.addItem("Keine Validierung", "")
                combo.setItemData(
                    0,
                    "Kein separater Eval-Loss. Das Training laeuft wie bisher nur "
                    "auf der Trainingsdatei.",
                    Qt.ItemDataRole.ToolTipRole,
                )
            for path in files:
                combo.addItem(self._training_file_label(path), str(path))
                index = combo.count() - 1
                combo.setItemData(
                    index,
                    self._training_file_tooltip(path),
                    Qt.ItemDataRole.ToolTipRole,
                )
            if current_path is not None:
                index = combo.findData(str(current_path))
                if index >= 0:
                    combo.setCurrentIndex(index)
            elif not allow_empty and combo.count():
                sample = str(self.project_root / "data" / "sample.txt")
                sample_index = combo.findData(sample)
                if sample_index >= 0:
                    combo.setCurrentIndex(sample_index)
            combo.blockSignals(False)

        overview = getattr(self, "training_files_overview", None)
        if isinstance(overview, QListWidget):
            overview.clear()
            for path in files:
                item = QListWidgetItem(self._training_file_label(path))
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                item.setToolTip(self._training_file_tooltip(path))
                overview.addItem(item)

    def discover_training_files(self) -> list[Path]:
        roots = [
            self.training_files_root,
            self.project_root.parent / "_legacy_current",
        ]
        discovered: list[Path] = []
        seen: set[Path] = set()
        for root in roots:
            if not root.exists():
                continue
            try:
                candidates = root.rglob("*.txt")
                for path in candidates:
                    resolved = safe_resolve_path(path)
                    if resolved in seen or not resolved.is_file():
                        continue
                    if resolved.suffix.lower() not in TRAINING_FILE_EXTENSIONS:
                        continue
                    seen.add(resolved)
                    discovered.append(resolved)
            except OSError:
                continue
        return discovered

    def select_training_file_from_overview(
        self,
        item: QListWidgetItem | None = None,
    ) -> None:
        selected = item or self.training_files_overview.currentItem()
        if selected is None:
            self.append_log("Keine Trainingsdatei in der Uebersicht markiert.")
            return
        path = Path(str(selected.data(Qt.ItemDataRole.UserRole)))
        self.refresh_training_files(path)
        self.append_log(f"Trainingsdatei gewaehlt: {self._project_relative_text(path)}")

    def current_training_file_path(self) -> Path:
        data = self.train_data.currentData()
        if not data:
            return self.project_root / "data" / "sample.txt"
        return self._resolve_project_path(str(data))

    def current_eval_file_path(self) -> Path | None:
        data = self.eval_data.currentData()
        if not data:
            return None
        return self._resolve_project_path(str(data))

    def _training_file_rank(self, path: Path) -> int:
        return 0 if is_relative_to_path(path, self.training_files_root) else 1

    def _training_file_label(self, path: Path) -> str:
        size = self._file_size_label(path)
        location = "data" if self._training_file_rank(path) == 0 else "legacy"
        return f"{path.name} ({size}, {location})"

    def _training_file_tooltip(self, path: Path) -> str:
        return (
            f"Trainingsdatei: {path}\n"
            f"Groesse: {self._file_size_label(path)}\n"
            "Diese Datei wird nur gelesen. Sie kann im Training-Tab gewaehlt werden; "
            "Quellenimport und Bereinigung passieren im Quellen-Tab."
        )

    @staticmethod
    def _file_size_label(path: Path) -> str:
        try:
            size = path.stat().st_size
        except OSError:
            return "unbekannt"
        units = ["B", "KiB", "MiB", "GiB"]
        value = float(size)
        unit = units[0]
        for unit in units:
            if value < 1024 or unit == units[-1]:
                break
            value /= 1024
        return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"

    def choose_checkpoint_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Checkpoint auswaehlen",
            str(self.project_root),
            "PyTorch Checkpoints (*.pt *.pth);;Alle Dateien (*.*)",
        )
        if path:
            self.checkpoint_path.setText(str(Path(path)))

    def choose_resume_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Resume-Checkpoint auswaehlen",
            str(self.project_root / self.resume_checkpoint.text()),
            "PyTorch Checkpoints (*.pt *.pth);;Alle Dateien (*.*)",
        )
        if path:
            self.resume_checkpoint.setText(str(Path(path)))

    def choose_prompt_context_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Kontextquellen auswaehlen",
            str(self.project_root),
            "Kontext (*.txt *.md *.html *.htm *.py *.rst *.pdf);;Alle Dateien (*.*)",
        )
        if files:
            self.prompt_context_files.setText(";".join(str(Path(file)) for file in files))

    def choose_few_shot_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Few-Shot-Beispiele auswaehlen",
            str(self.project_root),
            "JSONL (*.jsonl);;Alle Dateien (*.*)",
        )
        if path:
            self.few_shot_file.setText(str(Path(path)))

    def refresh_device_choices(self) -> None:
        if hasattr(self, "device_choice"):
            self.device_choice.refresh()
        if hasattr(self, "prompt_device_choice"):
            self.prompt_device_choice.refresh()

    def ensure_default_model(self) -> ModelRecord:
        records = load_model_registry(self.models_root)
        if records:
            return records[0]
        return create_model_record(self.models_root, "Aion 1")

    def refresh_model_list(self, select_model_id: str | None = None) -> None:
        selected_id = select_model_id or self.selected_model_id
        if not load_model_registry(self.models_root):
            default = self.ensure_default_model()
            selected_id = selected_id or default.id

        records = [
            refresh_record_from_checkpoint(record)
            for record in load_model_registry(self.models_root)
        ]
        save_model_registry(self.models_root, records)
        self.model_records = records
        if records and selected_id not in {record.id for record in records}:
            selected_id = records[0].id
        self._syncing_model_controls = True
        self.model_list.clear()
        for record in records:
            checkpoint = "ckpt" if record.latest_checkpoint.exists() else "neu"
            item = QListWidgetItem(
                f"{record.name} | {record.status} | step {record.last_step} | {checkpoint}"
            )
            item.setData(Qt.ItemDataRole.UserRole, record.id)
            self.model_list.addItem(item)
        self._populate_model_combo_if_ready("training_model_choice", records, selected_id)
        self._populate_model_combo_if_ready("prompt_model_choice", records, selected_id)
        self._syncing_model_controls = False

        if selected_id:
            self.select_model_by_id(selected_id)
        else:
            self.model_details.clear()
            self.metric_plot_preview.setPlainText(
                "Trainingsmetriken: waehle ein Modell oder starte ein Training."
            )
            self._clear_metric_plot()

    def _model_combo_label(self, record: ModelRecord) -> str:
        checkpoint = "ckpt" if record.latest_checkpoint.exists() else "neu"
        return f"{record.name} [{record.status}] step {record.last_step} | {checkpoint}"

    def _populate_model_combo_if_ready(
        self,
        attribute: str,
        records: list[ModelRecord],
        selected_id: str | None,
    ) -> None:
        combo = getattr(self, attribute, None)
        if not isinstance(combo, QComboBox):
            return
        combo.blockSignals(True)
        combo.clear()
        for record in records:
            combo.addItem(self._model_combo_label(record), record.id)
            index = combo.count() - 1
            combo.setItemData(index, model_summary(record), Qt.ItemDataRole.ToolTipRole)
        if selected_id:
            index = combo.findData(selected_id)
            if index >= 0:
                combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _current_model_id_from_combo(self, combo: QComboBox) -> str | None:
        data = combo.currentData()
        return str(data) if data else None

    def _record_by_id(self, model_id: str | None) -> ModelRecord | None:
        if model_id is None:
            return None
        for record in self.model_records:
            if record.id == model_id:
                return record
        return find_model_record(self.models_root, model_id)

    def _select_model_in_controls(self, model_id: str) -> None:
        self._syncing_model_controls = True
        for row in range(self.model_list.count()):
            item = self.model_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == model_id:
                self.model_list.setCurrentRow(row)
                break
        for attribute in ("training_model_choice", "prompt_model_choice"):
            combo = getattr(self, attribute, None)
            if isinstance(combo, QComboBox):
                index = combo.findData(model_id)
                if index >= 0:
                    combo.setCurrentIndex(index)
        self._syncing_model_controls = False

    def select_model_by_id(self, model_id: str) -> None:
        record = self._record_by_id(model_id)
        if record is None:
            return
        record = refresh_record_from_checkpoint(record)
        self.selected_model_id = record.id
        self._select_model_in_controls(record.id)
        self.model_details.setPlainText(model_summary(record))
        self.apply_selected_model_to_forms()
        self.refresh_metric_plot_preview(record)

    def selected_model_record(self) -> ModelRecord | None:
        if self.selected_model_id is None:
            return None
        return self._record_by_id(self.selected_model_id)

    def on_model_selection_changed(self) -> None:
        if self._syncing_model_controls:
            return
        item = self.model_list.currentItem()
        if item is None:
            self.selected_model_id = None
            self.model_details.clear()
            self.metric_plot_preview.setPlainText(
                "Trainingsmetriken: waehle ein Modell oder starte ein Training."
            )
            self._clear_metric_plot()
            return
        self.select_model_by_id(str(item.data(Qt.ItemDataRole.UserRole)))

    def on_training_model_choice_changed(self) -> None:
        if self._syncing_model_controls:
            return
        model_id = self._current_model_id_from_combo(self.training_model_choice)
        if model_id:
            self.select_model_by_id(model_id)

    def on_prompt_model_choice_changed(self) -> None:
        if self._syncing_model_controls:
            return
        model_id = self._current_model_id_from_combo(self.prompt_model_choice)
        if model_id:
            self.select_model_by_id(model_id)

    def selected_training_model_record(self) -> ModelRecord:
        model_id = self._current_model_id_from_combo(self.training_model_choice)
        record = self._record_by_id(model_id) if model_id else None
        return record or self.selected_model_record() or self.ensure_default_model()

    def selected_prompt_model_record(self) -> ModelRecord:
        model_id = self._current_model_id_from_combo(self.prompt_model_choice)
        record = self._record_by_id(model_id) if model_id else None
        return record or self.selected_model_record() or self.ensure_default_model()

    def refresh_metric_plot_preview(self, record: ModelRecord | None = None) -> None:
        selected = record or self.selected_model_record()
        if selected is None:
            self.metric_plot_preview.setPlainText(
                "Trainingsmetriken: waehle ein Modell oder starte ein Training."
            )
            self._clear_metric_plot()
            return
        series = build_training_plot_series(Path(selected.checkpoint_dir))
        self._render_metric_plot(series)
        self.metric_plot_preview.setPlainText(format_training_plot_summary(series))

    def create_model_dialog(self) -> None:
        name, ok = QInputDialog.getText(self, "Neues Modell", "Modellname:")
        if not ok:
            return
        record = create_model_record(self.models_root, name.strip() or "Aion")
        self.append_log(f"Modell erstellt: {record.name} ({record.id})")
        self.refresh_model_list(record.id)

    def rename_selected_model_dialog(self) -> None:
        record = self.selected_model_record()
        if record is None:
            self.append_log("Kein Modell ausgewaehlt.")
            return
        name, ok = QInputDialog.getText(
            self,
            "Modell umbenennen",
            "Neuer Modellname:",
            text=record.name,
        )
        if not ok:
            return
        updated = rename_model_record(self.models_root, record.id, name)
        self.append_log(f"Modell umbenannt: {updated.name}")
        self.refresh_model_list(updated.id)

    def archive_selected_model_dialog(self) -> None:
        record = self.selected_model_record()
        if record is None:
            self.append_log("Kein Modell ausgewaehlt.")
            return
        answer = QMessageBox.question(
            self,
            "Modell archivieren",
            (
                f"'{record.name}' aus der aktiven Modellliste entfernen und nach "
                "models/_archiviert verschieben?"
            ),
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        archived = archive_model_record(self.models_root, record.id)
        self.append_log(f"Modell archiviert: {archived.name} -> {archived.model_dir}")
        self.selected_model_id = None
        self.refresh_model_list()

    def apply_selected_model_to_forms(self) -> None:
        record = self.selected_model_record()
        if record is None:
            return
        latest = record.latest_checkpoint
        latest_text = self._project_relative_text(latest)
        if hasattr(self, "resume_checkpoint"):
            self.resume_checkpoint.setText(latest_text)
            self.resume_training.setChecked(latest.exists())
            self.update_resume_architecture_controls(self.resume_training.isChecked())
        if hasattr(self, "checkpoint_path"):
            self.checkpoint_path.setText(latest_text)

    def update_resume_architecture_controls(self, checked: bool) -> None:
        widgets = [
            getattr(self, "context_length", None),
            getattr(self, "position_encoding", None),
            getattr(self, "rope_theta", None),
            getattr(self, "feed_forward_variant", None),
            getattr(self, "use_moe", None),
            getattr(self, "num_experts", None),
            getattr(self, "experts_per_token", None),
            getattr(self, "num_shared_experts", None),
            getattr(self, "moe_layer_frequency", None),
            getattr(self, "expert_hidden_multiplier", None),
            getattr(self, "routed_expert_hidden_multiplier", None),
            getattr(self, "shared_expert_hidden_multiplier", None),
            getattr(self, "mtp_depth", None),
        ]
        for widget in widgets:
            if isinstance(widget, QWidget):
                widget.setEnabled(not checked)

    def selected_control_dir(self) -> Path:
        record = self.selected_model_record()
        if record is None:
            return self.project_root / "control"
        return Path(record.control_dir)

    def _project_relative_text(self, path: Path) -> str:
        return str(relative_to_or_self(path, self.project_root))

    def apply_reasoning_prompt_defaults(self, checked: bool) -> None:
        if checked:
            if abs(self.temperature.value() - 0.8) < 0.001:
                self.temperature.setValue(0.6)
            if self.top_p.value() == 0.0:
                self.top_p.setValue(0.95)

    def clear_sources(self) -> None:
        self.source_paths.clear()
        self.source_list.clear()

    def prepare_sources(self) -> None:
        if not self.source_paths:
            self.append_log("Keine Quellen ausgewaehlt.")
            return
        args = ["-m", "aion.cli", "prepare-sources"]
        for path in self.source_paths:
            args.extend(["--input", str(path)])
        args.extend(["--output", self.prepared_output.text()])
        args.extend(["--min-clean-chars", str(self.min_clean_chars.value())])
        args.extend(["--min-quality-score", str(self.min_quality_score.value())])
        args.extend(["--fim-rate", str(self.fim_rate.value())])
        if self.max_source_files.value() > 0:
            args.extend(["--max-files", str(self.max_source_files.value())])
        self.start_process("Quellen vorbereiten", args)

    def train_tokenizer_from_selected_file(self) -> None:
        selected = self.training_files_overview.currentItem()
        if selected is None:
            self.append_log("Keine Trainingsdatei fuer Tokenizer-Training markiert.")
            return
        input_path = Path(str(selected.data(Qt.ItemDataRole.UserRole)))
        if not input_path.exists():
            self.append_log(f"Tokenizer-Trainingsdatei fehlt: {input_path}")
            return
        output = self._resolve_project_path(self.tokenizer_output.text())
        args = [
            "-m",
            "aion.cli",
            "train-tokenizer",
            "--input",
            str(input_path),
            "--output",
            str(output),
            "--vocab-size",
            str(self.tokenizer_vocab_size.value()),
            "--min-frequency",
            str(self.tokenizer_min_frequency.value()),
            "--max-token-length",
            str(self.tokenizer_max_token_length.value()),
        ]
        if self.tokenizer_limit_alphabet.value() > 0:
            args.extend(["--limit-alphabet", str(self.tokenizer_limit_alphabet.value())])
        if not self.tokenizer_show_progress.isChecked():
            args.append("--no-tokenizer-progress")
        if hasattr(self, "train_tokenizer_path"):
            self.train_tokenizer_path.setText(str(output))
        self.start_process("Tokenizer Training", args)

    def inspect_tokenizer_from_selected_file(self) -> None:
        selected = self.training_files_overview.currentItem()
        if selected is None:
            self.append_log("Keine Trainingsdatei fuer die Tokenizer-Pruefung markiert.")
            return
        input_path = Path(str(selected.data(Qt.ItemDataRole.UserRole)))
        if not input_path.exists():
            self.append_log(f"Tokenizer-Pruefdatei fehlt: {input_path}")
            return
        tokenizer_path = self._resolve_project_path(self.tokenizer_output.text())
        if not tokenizer_path.exists():
            self.append_log(
                f"Tokenizer fehlt: {tokenizer_path}. Trainiere ihn zuerst mit dem Button darueber."
            )
            return
        args = [
            "-m",
            "aion.cli",
            "inspect-tokenizer",
            "--tokenizer",
            str(tokenizer_path),
            "--input",
            str(input_path),
            "--max-chars-per-file",
            str(self.tokenizer_inspection_chars.value()),
            "--rare-segment-limit",
            str(self.tokenizer_rare_segment_limit.value()),
            "--rare-segment-max-chars",
            str(self.tokenizer_rare_segment_max_chars.value()),
        ]
        self.start_process("Tokenizer Pruefung", args)

    def download_hf_dataset(self) -> None:
        dataset = self.hf_dataset.text().strip()
        if not dataset:
            self.append_log("HF Dataset fehlt.")
            return
        output = self._resolve_project_path(self.hf_output.text())
        args = [
            "-m",
            "aion.cli",
            "download-hf-dataset",
            dataset,
            "--output",
            str(output),
            "--split",
            self.hf_split.text().strip() or "train",
        ]
        if self.hf_config.text().strip():
            args.extend(["--config", self.hf_config.text().strip()])
        if self.hf_data_files.text().strip():
            args.extend(["--data-files", self.hf_data_files.text().strip()])
        if self.hf_data_dir.text().strip():
            args.extend(["--data-dir", self.hf_data_dir.text().strip()])
        if self.hf_revision.text().strip():
            args.extend(["--revision", self.hf_revision.text().strip()])
        if self.hf_json_field.text().strip():
            args.extend(["--field", self.hf_json_field.text().strip()])
        if self.hf_text_columns.text().strip():
            args.extend(["--text-columns", self.hf_text_columns.text().strip()])
        if self.hf_max_rows.value() > 0:
            args.extend(["--max-rows", str(self.hf_max_rows.value())])
        if self.hf_skip_rows.value() > 0:
            args.extend(["--skip-rows", str(self.hf_skip_rows.value())])
        if self.hf_shuffle_buffer.value() > 0:
            args.extend(["--shuffle-buffer", str(self.hf_shuffle_buffer.value())])
        if self.hf_shuffle_seed.value() > 0:
            args.extend(["--shuffle-seed", str(self.hf_shuffle_seed.value())])
        if self.hf_token_env.text().strip():
            args.extend(["--token-env", self.hf_token_env.text().strip()])
        if self.hf_streaming.isChecked():
            args.append("--streaming")
        self._add_sources([output])
        self.refresh_training_files(output)
        self.start_process("HF Dataset", args)

    def download_web_source(self) -> None:
        url = self.web_url.text().strip()
        if not url:
            self.append_log("URL fehlt.")
            return
        output = self._resolve_project_path(self.web_output.text())
        args = [
            "-m",
            "aion.cli",
            "download-url",
            url,
            "--output",
            str(output),
        ]
        if self.web_token_env.text().strip():
            args.extend(["--bearer-token-env", self.web_token_env.text().strip()])
        self._add_sources([output])
        self.start_process("Web Download", args)

    def start_training(self) -> None:
        if self._running_processes("Training"):
            self.append_log(
                "Training laeuft bereits. Bitte zuerst 'Pause speichern' oder Stop nutzen."
            )
            return
        record = refresh_record_from_checkpoint(self.selected_training_model_record())
        self.select_model_by_id(record.id)
        checkpoint_dir = Path(record.checkpoint_dir)
        control_dir = Path(record.control_dir)
        train_data = self.current_training_file_path()
        if not train_data.exists():
            self.append_log(
                f"Trainingsdatei fehlt: {train_data}. "
                "Bitte im Quellen-Tab vorbereiten oder data/sample.txt waehlen."
            )
            return
        eval_data = self.current_eval_file_path()
        if eval_data is not None and not eval_data.exists():
            self.append_log(f"Validierungsdatei fehlt: {eval_data}.")
            return
        if eval_data is not None and eval_data == train_data:
            self.append_log(
                "Hinweis: Validierungsdatei entspricht der Trainingsdatei. "
                "Der Eval-Loss ist dann nur ein Sanity-Check, keine echte "
                "Generalisierungspruefung."
            )
        tokenizer_path: Path | None = None
        if self.train_tokenizer_path.text().strip():
            tokenizer_path = self._resolve_project_path(self.train_tokenizer_path.text().strip())
            if not tokenizer_path.exists():
                self.append_log(f"Tokenizer JSON fehlt: {tokenizer_path}")
                return
        if self.experts_per_token.value() > self.num_experts.value():
            self.append_log(
                "MoE-Fehler: Aktive Experten pro Token darf Experten gesamt nicht uebersteigen."
            )
            return
        resume_checkpoint = self._resolve_project_path(self.resume_checkpoint.text())
        if self.resume_training.isChecked() and not resume_checkpoint.exists():
            self.append_log(f"Resume-Checkpoint fehlt: {resume_checkpoint}.")
            return
        effective_steps = self.steps.value()
        if self.resume_training.isChecked() and record.last_step > 0:
            effective_steps = record.last_step + self.steps.value()
            self.append_log(
                f"Modell {record.name} wird fortgesetzt: "
                f"Step {record.last_step} -> Ziel-Step {effective_steps}."
            )
        hardware_selection = self.device_choice.resolved_selection()
        if hardware_selection.note:
            self.append_log(f"Hardware-Auswahl: {hardware_selection.note}")
        args = [
            "-m",
            "aion.cli",
            "train",
            "--data",
            str(train_data),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--control-dir",
            str(control_dir),
            "--device",
            hardware_selection.device_choice,
            "--steps",
            str(effective_steps),
            "--data-start-char",
            str(self.data_start_char.value()),
            "--data-stride",
            str(self.data_stride.value()),
            "--batch-size",
            str(self.batch_size.value()),
            "--context-length",
            str(self.context_length.value()),
            "--position-encoding",
            self.position_encoding.currentText(),
            "--rope-theta",
            str(self.rope_theta.value()),
            "--feed-forward-variant",
            self.feed_forward_variant.currentText(),
            "--learning-rate",
            str(self.learning_rate.value()),
            "--lr-schedule",
            self.lr_schedule.currentText(),
            "--lr-warmup-steps",
            str(self.lr_warmup_steps.value()),
            "--weight-decay",
            str(self.weight_decay.value()),
            "--optimizer",
            self.optimizer_choice.currentText(),
            "--grad-clip",
            str(self.grad_clip.value()),
            "--cpu-offload-layers",
            str(self.cpu_offload_layers.value()),
            "--num-experts",
            str(self.num_experts.value()),
            "--experts-per-token",
            str(self.experts_per_token.value()),
            "--num-shared-experts",
            str(self.num_shared_experts.value()),
            "--moe-layer-frequency",
            str(self.moe_layer_frequency.value()),
            "--moe-aux-loss-weight",
            str(self.moe_aux_loss_weight.value()),
            "--moe-router-z-loss-weight",
            str(self.moe_router_z_loss_weight.value()),
            "--expert-hidden-multiplier",
            str(self.expert_hidden_multiplier.value()),
            "--routed-expert-hidden-multiplier",
            str(self.routed_expert_hidden_multiplier.value()),
            "--shared-expert-hidden-multiplier",
            str(self.shared_expert_hidden_multiplier.value()),
            "--lora-rank",
            str(self.lora_rank.value()),
            "--lora-alpha",
            str(self.lora_alpha.value()),
            "--lora-dropout",
            str(self.lora_dropout.value()),
            "--lora-target-modules",
            self.lora_target_modules.text(),
            "--mtp-depth",
            str(self.mtp_depth.value()),
            "--mtp-loss-weight",
            str(self.mtp_loss_weight.value()),
        ]
        if tokenizer_path is not None:
            args.extend(["--tokenizer", str(tokenizer_path)])
        if self.resume_training.isChecked():
            args.extend(["--resume", str(resume_checkpoint)])
        if self.min_learning_rate.value() > 0:
            args.extend(["--min-learning-rate", str(self.min_learning_rate.value())])
        if self.data_max_chars.value() > 0:
            args.extend(["--data-max-chars", str(self.data_max_chars.value())])
        if eval_data is not None:
            args.extend(
                [
                    "--eval-data",
                    str(eval_data),
                    "--eval-every",
                    str(self.eval_every.value()),
                    "--eval-batches",
                    str(self.eval_batches.value()),
                ]
            )
        if self.profile_steps.value() > 0:
            args.extend(
                [
                    "--profile-steps",
                    str(self.profile_steps.value()),
                    "--profile-warmup-steps",
                    str(self.profile_warmup_steps.value()),
                    "--profile-output-dir",
                    str(Path(record.model_dir) / "profiles"),
                    "--profile-row-limit",
                    str(self.profile_row_limit.value()),
                ]
            )
            if not self.profile_memory.isChecked():
                args.append("--no-profile-memory")
            if self.profile_with_stack.isChecked():
                args.append("--profile-with-stack")
        if self.tensorboard_enabled.isChecked():
            args.append("--tensorboard")
            tensorboard_log_dir = self.tensorboard_log_dir.text().strip()
            resolved_tensorboard_log_dir = (
                self._resolve_project_path(tensorboard_log_dir)
                if tensorboard_log_dir
                else Path(record.model_dir) / "tensorboard"
            )
            args.extend(["--tensorboard-log-dir", str(resolved_tensorboard_log_dir)])
        if not self.use_moe.isChecked():
            args.append("--dense")
        if not self.lora_use_rslora.isChecked():
            args.append("--lora-no-rslora")
        if self.lora_train_bias.isChecked():
            args.append("--lora-train-bias")
        if self.cpu_threads.value() > 0:
            args.extend(["--cpu-threads", str(self.cpu_threads.value())])
        args.extend(["--num-workers", str(self.num_workers.value())])
        if self.data_seed.value() > 0:
            args.extend(["--data-seed", str(self.data_seed.value())])
        if self.pin_memory.isChecked():
            args.append("--pin-memory")
        if self.ram_limit.value() > 0:
            args.extend(["--ram-limit-gb", str(self.ram_limit.value())])
        if self.vram_fraction.value() > 0:
            args.extend(["--vram-fraction", str(self.vram_fraction.value())])
        if not self.amp_enabled.isChecked():
            args.append("--no-amp")
        args.extend(["--amp-dtype", self.amp_dtype.currentText()])
        if self.max_steps_per_minute.value() > 0:
            args.extend(["--max-steps-per-minute", str(self.max_steps_per_minute.value())])
        if self.step_sleep.value() > 0:
            args.extend(["--step-sleep-seconds", str(self.step_sleep.value())])
        if self.gradient_checkpointing.isChecked() and self.use_moe.isChecked():
            self.append_log(
                "Activation Checkpointing wurde fuer Sparse MoE deaktiviert. "
                "Dynamisches Expert-Routing kann beim Recompute andere Tensorformen "
                "erzeugen; nutze kleinere Batch-/Kontextwerte oder Gradient Accumulation."
            )
        elif self.gradient_checkpointing.isChecked():
            args.append("--gradient-checkpointing")
        if self.compile_model.isChecked():
            args.append("--compile-model")
        if self.gradient_accumulation_steps.value() > 1:
            args.extend(
                ["--gradient-accumulation-steps", str(self.gradient_accumulation_steps.value())]
            )
        if self.gradient_accumulation_warmup_steps.value() > 0:
            args.extend(
                [
                    "--gradient-accumulation-warmup-steps",
                    str(self.gradient_accumulation_warmup_steps.value()),
                ]
            )
        self._reset_training_control_for_new_run(control_dir)
        mark_training_started(self.models_root, record.id)
        self.refresh_model_list(record.id)
        self.start_process(
            "Training",
            args,
            model_id=record.id,
            target_steps=effective_steps,
        )

    def control_training(self, action: str) -> None:
        try:
            self.append_log(set_control(action, self.selected_control_dir()))
        except Exception as exc:
            self.append_log(f"Control-Fehler: {exc}")

    def pause_training_for_switch(self) -> None:
        running = self._running_processes("Training")
        if not running:
            self.control_training("stop")
            return
        for process in running:
            record = self._process_model_record(process)
            control_dir = Path(record.control_dir) if record else self.selected_control_dir()
            try:
                self.append_log(
                    "Pause speichern: "
                    + set_control("stop", control_dir)
                    + " (Checkpoint wird geschrieben, Prozess beendet sich.)"
                )
            except Exception as exc:
                self.append_log(f"Control-Fehler beim Pause-Speichern: {exc}")

    def generate_text(self) -> None:
        record = refresh_record_from_checkpoint(self.selected_prompt_model_record())
        self.select_model_by_id(record.id)
        checkpoint = record.latest_checkpoint
        self.checkpoint_path.setText(self._project_relative_text(checkpoint))
        if not checkpoint.exists():
            self.append_log(
                f"Checkpoint fehlt fuer Modell {record.name}: {checkpoint}. "
                "Starte zuerst ein Training fuer dieses Modell."
            )
            return
        if not self.prompt.toPlainText().strip():
            self.append_log("Prompt fehlt: Bitte Text eingeben.")
            return
        context_files = self._parse_prompt_context_files()
        missing_contexts = [path for path in context_files if not path.exists()]
        if missing_contexts:
            self.append_log(
                "Kontextdatei fehlt: " + "; ".join(str(path) for path in missing_contexts)
            )
            return
        if self.strict_grounding.isChecked() and not context_files:
            self.append_log(
                "Striktes Grounding ist aktiv, aber keine Kontextdatei gewaehlt. "
                "Aion wird deshalb absichtlich 'Ich weiss es nicht.' antworten."
            )
        few_shot_file: Path | None = None
        few_shot_text = self.few_shot_file.text().strip()
        if few_shot_text:
            candidate = Path(few_shot_text).expanduser()
            few_shot_file = candidate if candidate.is_absolute() else self.project_root / candidate
            if not few_shot_file.is_file():
                self.append_log(f"Few-Shot-Datei fehlt: {few_shot_file}")
                return
        prompt_uses_npu = self.prompt_device_choice.npu_selected()
        hardware_selection = self.prompt_device_choice.resolved_selection()
        backend = str(self.inference_backend.currentData() or "torch")
        openvino_device = self.openvino_device.currentText()
        if prompt_uses_npu:
            backend = "openvino"
            openvino_device = "NPU"
            openvino_index = self.inference_backend.findData("openvino")
            if openvino_index >= 0:
                self.inference_backend.setCurrentIndex(openvino_index)
            self.openvino_device.setCurrentText("NPU")
            self.append_log(
                "NPU ausgewaehlt: Prompting nutzt OpenVINO NPU. "
                "PyTorch laedt/exportiert den Checkpoint auf CPU; normales "
                "Training auf NPU ist damit nicht gemeint."
            )
        elif hardware_selection.note:
            self.append_log(f"Hardware-Auswahl: {hardware_selection.note}")
        args = [
            "-m",
            "aion.cli",
            "generate",
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            self.prompt.toPlainText(),
            "--device",
            hardware_selection.device_choice,
            "--cpu-offload-layers",
            str(self.prompt_cpu_offload_layers.value()),
            "--max-new-tokens",
            str(self.max_new_tokens.value()),
            "--decoding-strategy",
            self.decoding_strategy.currentText(),
            "--num-beams",
            str(self.num_beams.value()),
            "--temperature",
            str(self.temperature.value()),
            "--backend",
            backend,
            "--openvino-device",
            openvino_device,
        ]
        if self.top_p.value() > 0:
            args.extend(["--top-p", str(self.top_p.value())])
        if self.reasoning_mode.isChecked():
            args.append("--reasoning-mode")
        args.extend(["--grounding-max-chars", str(self.grounding_max_chars.value())])
        if few_shot_file is not None:
            args.extend(
                [
                    "--few-shot-file",
                    str(few_shot_file),
                    "--few-shot-max-examples",
                    str(self.few_shot_max_examples.value()),
                ]
            )
        for path in context_files:
            args.extend(["--context-file", str(path)])
        if self.strict_grounding.isChecked():
            args.append("--strict-grounding")
        if self.json_output.isChecked():
            args.append("--json-output")
        self.start_process("Prompting", args)

    def refresh_hardware(self) -> None:
        try:
            if self._running_processes():
                self.hardware_status.setPlainText(
                    "Hardwarediagnose pausiert, waehrend eine Aufgabe laeuft. "
                    "Das haelt die GUI fluessiger. Nutze 'Hardware aktualisieren', "
                    "wenn gerade kein Training/Download laeuft."
                )
                return
            self.refresh_device_choices()
            info = get_hardware_info("auto")
            text = (
                f"Torch: {info.torch_version}\n"
                f"CUDA: {info.cuda_available} ({info.cuda_version})\n"
                f"XPU: {info.xpu_available}\n"
                f"Geraet: {info.device_name}\n"
                f"Auswahl: {info.selected_device}\n\n"
                f"{pytorch_runtime_summary('auto')}\n\n"
                f"{openvino_runtime_summary()}\n\n"
                f"{accelerate_runtime_summary()}\n\n"
                f"{bitsandbytes_runtime_summary()}\n\n"
                f"{format_model_config_schema_summary()}\n\n"
                f"{format_hydra_config_summary()}\n\n"
                f"{format_omegaconf_config_summary()}\n\n"
                f"{format_typer_runtime_summary()}\n\n"
                f"{format_rich_runtime_summary()}\n\n"
                f"{format_pip_install_summary()}\n\n"
                f"{format_pip_audit_summary()}\n\n"
                f"{format_sphinx_docs_summary()}\n\n"
                f"{format_mkdocs_site_summary()}\n\n"
                f"{format_mlflow_runtime_summary()}\n\n"
                f"{format_dvc_runtime_summary()}\n\n"
                f"{format_docker_runtime_summary()}\n\n"
                f"{format_python_devguide_summary()}\n\n"
                f"{format_ai_principles_summary()}\n\n"
                f"{format_microsoft_responsible_ai_summary()}\n\n"
                f"{format_meta_llama_summary()}\n\n"
                f"{format_deepspeed_runtime_summary()}\n\n"
                f"{format_onnxruntime_summary()}\n\n"
                f"{format_semantic_kernel_summary()}\n\n"
                f"{format_jax_runtime_summary()}\n\n"
                f"{format_flax_runtime_summary()}\n\n"
                f"{format_maxtext_runtime_summary()}\n\n"
                f"{format_t5x_runtime_summary()}\n\n"
                f"{format_uv_runtime_summary()}\n\n"
                f"{format_git_repository_summary()}\n\n"
                f"{system_hardware_summary()}\n\n"
                f"{nvidia_smi_summary()}"
            )
        except Exception as exc:
            text = f"Hardware-Status konnte nicht gelesen werden: {exc}"
        self.hardware_status.setPlainText(text)

    def start_process(
        self,
        label: str,
        args: list[str],
        *,
        model_id: str | None = None,
        target_steps: int | None = None,
    ) -> None:
        program = str(Path(sys.executable))
        process = QProcess(self)
        process.setProperty("aion_label", label)
        if model_id is not None:
            process.setProperty("aion_model_id", model_id)
        if target_steps is not None:
            process.setProperty("aion_target_steps", target_steps)
        process.setProgram(program)
        process.setArguments(args)
        process.setWorkingDirectory(str(self.project_root))
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUTF8", "1")
        environment.insert("PYTHONIOENCODING", "utf-8")
        environment.insert("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        environment.insert("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        environment.insert("HF_HUB_VERBOSITY", "error")
        environment.insert("TOKENIZERS_PARALLELISM", "false")
        src_path = str(self.project_root / "src")
        existing_pythonpath = environment.value("PYTHONPATH")
        environment.insert(
            "PYTHONPATH",
            os.pathsep.join([path for path in (src_path, existing_pythonpath) if path]),
        )
        process.setProcessEnvironment(environment)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(
            lambda process=process: self.read_process_output(process)
        )
        process.errorOccurred.connect(
            lambda error, process=process: self.process_error(label, error, process)
        )
        process.finished.connect(
            lambda code, _status, process=process: self.process_finished(label, code, process)
        )
        self.processes.append(process)
        self.activity_log.record(
            "gui_process_started",
            label=label,
            program=program,
            arguments=redact_command_arguments(args),
            working_directory=self.project_root,
            model_id=model_id,
            target_steps=target_steps,
        )
        self.append_log(f"[{label}] Start: {program} {' '.join(args)}")
        process.start()
        self._update_process_status()

    def read_process_output(self, process: QProcess) -> None:
        raw = process.readAllStandardOutput().data()
        data = bytes(raw).decode("utf-8", errors="replace").replace("\r", "\n")
        if data.strip():
            self.append_log(data.rstrip())

    def process_finished(self, label: str, code: int, process: QProcess) -> None:
        self.read_process_output(process)
        self.activity_log.record("gui_process_finished", label=label, exit_code=code)
        self.append_log(f"[{label}] beendet mit Code {code}")
        if label == "Quellen vorbereiten" and code == 0:
            self.refresh_training_files(self._resolve_project_path(self.prepared_output.text()))
        if label == "Training":
            self._finish_process_model_record(process, code)
        if process in self.processes:
            self.processes.remove(process)
        self._update_process_status()
        if not self._closing:
            process.deleteLater()

    def process_error(
        self,
        label: str,
        error: QProcess.ProcessError,
        process: QProcess,
    ) -> None:
        self.activity_log.record(
            "gui_process_error",
            label=label,
            error=error.name,
        )
        self.append_log(f"[{label}] Prozessfehler: {error.name}")
        if label == "Training":
            self._finish_process_model_record(process, 1)
        if process in self.processes:
            self.processes.remove(process)
        self._update_process_status()
        if not self._closing:
            process.deleteLater()

    def append_log(self, text: str) -> None:
        self.activity_log.record("gui_console", text=text)
        self._pending_log_lines.append(text)
        if not self._log_flush_timer.isActive():
            self._log_flush_timer.start()

    def _flush_pending_logs(self) -> None:
        if not self._pending_log_lines:
            return
        text = "\n".join(self._pending_log_lines)
        self._pending_log_lines.clear()
        self.log_output.append(text)
        if self.log_output.document().characterCount() > LOG_MAX_CHARS:
            plain = self.log_output.toPlainText()[-LOG_MAX_CHARS:]
            self.log_output.setPlainText(plain)
        cursor = self.log_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_output.setTextCursor(cursor)

    def _add_sources(self, paths: list[Path]) -> None:
        existing = set(self.source_paths)
        for path in paths:
            if path not in existing:
                self.source_paths.append(path)
                self.source_list.addItem(str(path))

    def _parse_prompt_context_files(self) -> list[Path]:
        text = self.prompt_context_files.text().strip()
        if not text:
            return []
        return [
            self._resolve_project_path(item.strip()) for item in text.split(";") if item.strip()
        ]

    def _resolve_project_path(self, raw_path: str) -> Path:
        return to_path(raw_path, base=self.project_root)

    def _running_processes(self, label: str | None = None) -> list[QProcess]:
        running = [
            process
            for process in self.processes
            if process.state() != QProcess.ProcessState.NotRunning
        ]
        if label is None:
            return running
        return [process for process in running if self._process_label(process) == label]

    def _process_label(self, process: QProcess) -> str:
        label = process.property("aion_label")
        return str(label) if label else "Prozess"

    @staticmethod
    def _format_process_status(labels: list[str]) -> str:
        if not labels:
            return "Laufende Aufgaben: keine"
        return f"Laufende Aufgaben ({len(labels)}): {', '.join(labels)}"

    def _update_process_status(self) -> None:
        labels = [self._process_label(process) for process in self._running_processes()]
        self.process_status_label.setText(self._format_process_status(labels))
        if "Training" in labels:
            if not self._metric_plot_timer.isActive():
                self._metric_plot_timer.start()
        elif self._metric_plot_timer.isActive():
            self._metric_plot_timer.stop()
            self.refresh_metric_plot_preview()
        self.activity_log.record(
            "gui_process_status",
            running_count=len(labels),
            running_labels=labels,
        )

    def _process_model_record(self, process: QProcess) -> ModelRecord | None:
        model_id = process.property("aion_model_id")
        if not model_id:
            return None
        return find_model_record(self.models_root, str(model_id))

    def _finish_process_model_record(self, process: QProcess, code: int) -> None:
        model_id = process.property("aion_model_id")
        if not model_id:
            return
        target_steps_value = process.property("aion_target_steps")
        try:
            target_steps = int(target_steps_value) if target_steps_value is not None else None
        except TypeError, ValueError:
            target_steps = None
        try:
            updated = mark_training_finished(
                self.models_root,
                str(model_id),
                target_steps=target_steps,
                exit_code=code,
            )
            self.append_log(f"Modellstatus aktualisiert: {updated.name} -> {updated.status}")
            self.refresh_model_list(updated.id)
        except Exception as exc:
            self.append_log(f"Modellstatus konnte nicht aktualisiert werden: {exc}")

    def _reset_training_control_for_new_run(self, control_dir: Path) -> None:
        try:
            paths = get_control_paths(control_dir)
            if paths.pause_file.exists():
                self.append_log(set_control("resume", paths.control_dir))
            if paths.stop_file.exists():
                self.append_log(set_control("clear-stop", paths.control_dir))
        except Exception as exc:
            self.append_log(f"Control-Fehler beim Trainingsstart: {exc}")

    def _request_training_stop_for_close(self, process: QProcess) -> None:
        record = self._process_model_record(process)
        control_dir = Path(record.control_dir) if record else self.selected_control_dir()
        try:
            self.append_log(
                "GUI-Schliessen: "
                + set_control("stop", control_dir)
                + " (Checkpoint wird geschrieben.)"
            )
        except Exception as exc:
            self.append_log(f"Control-Fehler beim Schliessen: {exc}")

    def _shutdown_running_processes(self) -> None:
        running = self._running_processes()
        if not running:
            return

        for process in running:
            if self._process_label(process) == "Training":
                self._request_training_stop_for_close(process)

        for process in running:
            label = self._process_label(process)
            if process.state() == QProcess.ProcessState.NotRunning:
                self.read_process_output(process)
                continue
            wait_ms = 15_000 if label == "Training" else 3_000
            if process.waitForFinished(wait_ms):
                self.read_process_output(process)
                if label == "Training":
                    self._finish_process_model_record(process, process.exitCode())
                continue
            if process.state() == QProcess.ProcessState.NotRunning:
                self.read_process_output(process)
                if label == "Training":
                    self._finish_process_model_record(process, process.exitCode())
                continue

            self.append_log(f"[{label}] reagiert nicht rechtzeitig. Beende Prozess.")
            process.terminate()
            if not process.waitForFinished(5_000):
                self.append_log(f"[{label}] musste hart beendet werden.")
                process.kill()
                process.waitForFinished(2_000)
            self.read_process_output(process)
            if label == "Training":
                self._finish_process_model_record(process, 1)


def run_gui() -> None:
    app = QApplication(sys.argv)
    window = AionMainWindow()
    window.show()
    app.exec()
