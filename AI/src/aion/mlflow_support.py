"""Build MLflow-style experiment tracking exports from Aion runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from aion.evaluation import (
    ALL_RESULTS_FILE,
    EVALUATION_MARKDOWN_FILE,
    EVALUATION_REPORT_FILE,
    TRAIN_RESULTS_FILE,
    TRAINING_HISTORY_FILE,
)

__all__ = [
    "MLFLOW_DISTRIBUTION_NAME",
    "MLFLOW_FEATURES",
    "MLFLOW_MARKDOWN_FILE",
    "MLFLOW_RUN_EXPORT_FILE",
    "MLflowMetricPoint",
    "MLflowRunExport",
    "MLflowRuntimeInfo",
    "build_mlflow_run_export",
    "format_mlflow_runtime_summary",
    "mlflow_markdown_path",
    "mlflow_run_export_path",
    "mlflow_runtime_info",
    "render_mlflow_run_markdown",
    "write_mlflow_run_export",
]

MLFLOW_DISTRIBUTION_NAME = "mlflow"
MLFLOW_RUN_EXPORT_FILE = "mlflow_run.json"
MLFLOW_MARKDOWN_FILE = "mlflow_run.md"
MLFLOW_FEATURES = (
    "experiment tracking",
    "parameters",
    "metrics",
    "artifacts",
    "model packaging",
    "model registry",
    "LLM tracing",
    "agent evaluation",
    "prompt management",
    "AI governance",
)


@dataclass(frozen=True, slots=True)
class MLflowRuntimeInfo:
    """Describe MLflow availability and Aion's tracking export surface."""

    version: str | None
    features: tuple[str, ...]
    export_command: str


@dataclass(frozen=True, slots=True)
class MLflowMetricPoint:
    """Represent one finite metric value ready for MLflow tracking."""

    key: str
    value: float
    step: int | None
    source: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible metric point."""

        return {
            "key": self.key,
            "value": self.value,
            "step": self.step,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class MLflowRunExport:
    """Represent an MLflow-style run export for one Aion checkpoint directory."""

    experiment_name: str
    run_name: str
    params: dict[str, str]
    metrics: dict[str, float]
    metric_history: tuple[MLflowMetricPoint, ...]
    artifacts: tuple[str, ...]
    source_files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible MLflow-style run export."""

        return {
            "format": "aion-mlflow-run-export",
            "schema_version": 1,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "params": self.params,
            "metrics": self.metrics,
            "metric_history": [point.to_dict() for point in self.metric_history],
            "artifacts": list(self.artifacts),
            "source_files": list(self.source_files),
            "mlflow_mapping": {
                "params": "mlflow.log_params",
                "metrics": "mlflow.log_metrics",
                "metric_history": "mlflow.log_metric(key, value, step=step)",
                "artifacts": "mlflow.log_artifacts",
            },
        }


def mlflow_runtime_info() -> MLflowRuntimeInfo:
    """Return MLflow package status and Aion's export command."""

    return MLflowRuntimeInfo(
        version=_installed_distribution_version(MLFLOW_DISTRIBUTION_NAME),
        features=MLFLOW_FEATURES,
        export_command=(
            "aion mlflow-export --checkpoint-dir models/<modell>/checkpoints "
            "--experiment-name aion-local-ai"
        ),
    )


def format_mlflow_runtime_summary(info: MLflowRuntimeInfo | None = None) -> str:
    """Format MLflow tracking readiness for doctor and GUI."""

    current = info or mlflow_runtime_info()
    return "\n".join(
        [
            "MLflow Tracking:",
            f"Distribution: {MLFLOW_DISTRIBUTION_NAME}",
            f"Installiert: {'ja' if current.version else 'nein'}",
            f"Version: {current.version or 'nicht gefunden'}",
            f"Features: {', '.join(current.features)}",
            f"Aion-Export: {current.export_command}",
            "Aion-Umsetzung: Trainingslaeufe schreiben MLflow-nahe Run-Exports "
            "mit Parametern, Metriken, Metrik-Historie und Artefaktliste. "
            "Installiere bei Bedarf das Tracking-Extra: "
            ".\\python.bat -m pip install -e .[tracking]",
        ]
    )


def mlflow_run_export_path(output_dir: Path) -> Path:
    """Return the default JSON export path for an Aion MLflow run."""

    return output_dir / MLFLOW_RUN_EXPORT_FILE


def mlflow_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown export path for an Aion MLflow run."""

    return output_dir / MLFLOW_MARKDOWN_FILE


def build_mlflow_run_export(
    checkpoint_dir: Path,
    *,
    experiment_name: str = "aion-local-ai",
    run_name: str | None = None,
) -> MLflowRunExport:
    """Build an MLflow-style run export from Aion checkpoint artifacts."""

    resolved_dir = checkpoint_dir.resolve()
    recipe = _load_json_object(resolved_dir / "training_recipe.json")
    train_results = _load_json_object(resolved_dir / TRAIN_RESULTS_FILE)
    all_results = _load_json_object(resolved_dir / ALL_RESULTS_FILE)
    evaluation_report = _load_json_object(resolved_dir / EVALUATION_REPORT_FILE)
    history = _load_metric_history(resolved_dir / TRAINING_HISTORY_FILE)

    params = {
        "aion.checkpoint_dir": str(resolved_dir),
        "aion.export.format": "aion-mlflow-run-export",
    }
    params.update(_flatten_params("recipe", recipe))
    if evaluation_report:
        for key in ("task", "training_stage", "dataset", "checkpoint"):
            value = evaluation_report.get(key)
            if value is not None:
                params[f"evaluation.{key}"] = _param_text(value)

    metric_history = tuple(_metric_points_from_history(history))
    metrics: dict[str, float] = {}
    _update_numeric_metrics(metrics, all_results)
    _update_numeric_metrics(metrics, train_results)
    _update_numeric_metrics(metrics, _latest_history_metrics(metric_history), prefix="latest.")
    _update_numeric_metrics(metrics, _evaluation_metrics(evaluation_report), prefix="evaluation.")

    artifacts = _discover_artifacts(resolved_dir)
    source_files = tuple(
        artifact
        for artifact in artifacts
        if artifact
        in {
            "training_recipe.json",
            TRAINING_HISTORY_FILE,
            TRAIN_RESULTS_FILE,
            ALL_RESULTS_FILE,
            EVALUATION_REPORT_FILE,
            EVALUATION_MARKDOWN_FILE,
        }
    )
    return MLflowRunExport(
        experiment_name=experiment_name,
        run_name=run_name or resolved_dir.parent.name or resolved_dir.name,
        params=dict(sorted(params.items())),
        metrics=dict(sorted(metrics.items())),
        metric_history=metric_history,
        artifacts=artifacts,
        source_files=source_files,
    )


def write_mlflow_run_export(
    export: MLflowRunExport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write an MLflow-style JSON run export and Markdown summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or mlflow_run_export_path(output_dir)
    markdown_path = markdown_output or mlflow_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(export.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_mlflow_run_markdown(export), encoding="utf-8")
    return json_path, markdown_path


def render_mlflow_run_markdown(export: MLflowRunExport) -> str:
    """Render a compact Markdown summary for an MLflow-style run export."""

    lines = [
        "# MLflow Run Export",
        "",
        f"- Experiment: `{export.experiment_name}`",
        f"- Run: `{export.run_name}`",
        f"- Parameter: `{len(export.params)}`",
        f"- Metriken: `{len(export.metrics)}`",
        f"- Metrikpunkte: `{len(export.metric_history)}`",
        f"- Artefakte: `{len(export.artifacts)}`",
        "",
        "## Metriken",
        "",
    ]
    if export.metrics:
        lines.extend(["| Name | Wert |", "|---|---|"])
        for key, value in export.metrics.items():
            lines.append(f"| `{key}` | `{value}` |")
    else:
        lines.append("Keine numerischen Metriken gefunden.")
    lines.extend(["", "## Artefakte", ""])
    if export.artifacts:
        lines.extend(f"- `{artifact}`" for artifact in export.artifacts)
    else:
        lines.append("Keine lokalen Artefakte gefunden.")
    lines.extend(
        [
            "",
            "## MLflow-Zuordnung",
            "",
            "- `params` -> `mlflow.log_params`",
            "- `metrics` -> `mlflow.log_metrics`",
            "- `metric_history` -> `mlflow.log_metric(key, value, step=step)`",
            "- `artifacts` -> `mlflow.log_artifacts`",
            "",
        ]
    )
    return "\n".join(lines)


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    parsed = json.loads(path.read_text(encoding="utf-8-sig"))
    return parsed if isinstance(parsed, dict) else {}


def _load_metric_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ungueltiges Metrik-JSONL in Zeile {line_number}: {exc}") from exc
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


def _flatten_params(prefix: str, value: object) -> dict[str, str]:
    if isinstance(value, Mapping):
        flattened: dict[str, str] = {}
        for key, item in value.items():
            if isinstance(key, str):
                flattened.update(_flatten_params(f"{prefix}.{key}", item))
        return flattened
    if isinstance(value, list | tuple):
        return {prefix: json.dumps(value, ensure_ascii=True, sort_keys=True)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return {prefix: _param_text(value)}
    return {prefix: _param_text(str(value))}


def _param_text(value: object) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return str(value)


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        metric = float(value)
        if math.isfinite(metric):
            return metric
    return None


def _step_value(event: Mapping[str, object]) -> int | None:
    value = event.get("step")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _metric_points_from_history(history: Sequence[Mapping[str, object]]) -> list[MLflowMetricPoint]:
    points: list[MLflowMetricPoint] = []
    for event in history:
        step = _step_value(event)
        for key, value in event.items():
            if key == "step":
                continue
            metric = _finite_float(value)
            if metric is not None:
                points.append(
                    MLflowMetricPoint(
                        key=key,
                        value=metric,
                        step=step,
                        source=TRAINING_HISTORY_FILE,
                    )
                )
    return points


def _latest_history_metrics(points: Sequence[MLflowMetricPoint]) -> dict[str, float]:
    latest: dict[str, float] = {}
    for point in points:
        latest[point.key] = point.value
    return latest


def _evaluation_metrics(evaluation_report: Mapping[str, object]) -> dict[str, float]:
    raw_metrics = evaluation_report.get("metrics")
    if not isinstance(raw_metrics, list):
        return {}
    metrics: dict[str, float] = {}
    for item in raw_metrics:
        if not isinstance(item, Mapping):
            continue
        name = item.get("name")
        metric = _finite_float(item.get("value"))
        if isinstance(name, str) and metric is not None:
            metrics[name] = metric
    return metrics


def _update_numeric_metrics(
    target: dict[str, float],
    source: Mapping[str, object],
    *,
    prefix: str = "",
) -> None:
    for key, value in source.items():
        if not isinstance(key, str):
            continue
        metric = _finite_float(value)
        if metric is not None:
            target[f"{prefix}{key}"] = metric


def _discover_artifacts(checkpoint_dir: Path) -> tuple[str, ...]:
    if not checkpoint_dir.exists():
        return ()
    excluded = {MLFLOW_RUN_EXPORT_FILE, MLFLOW_MARKDOWN_FILE}
    artifacts: list[str] = []
    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file() or path.name in excluded:
            continue
        artifacts.append(path.relative_to(checkpoint_dir).as_posix())
    return tuple(artifacts)


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
