"""Build DVC-style data and model versioning exports from Aion runs."""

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
    "DVC_DISTRIBUTION_NAME",
    "DVC_FEATURES",
    "DVC_MARKDOWN_FILE",
    "DVC_RUN_EXPORT_FILE",
    "DvcRuntimeInfo",
    "DvcStageExport",
    "build_dvc_stage_export",
    "dvc_markdown_path",
    "dvc_run_export_path",
    "dvc_runtime_info",
    "format_dvc_runtime_summary",
    "render_dvc_stage_markdown",
    "write_dvc_stage_export",
]

DVC_DISTRIBUTION_NAME = "dvc"
DVC_RUN_EXPORT_FILE = "dvc_run.json"
DVC_MARKDOWN_FILE = "dvc_run.md"
DVC_FEATURES = (
    "data and model version control",
    "git-like local workflows",
    "pipelines",
    "stages",
    "dependencies",
    "outputs",
    "metrics",
    "parameters",
    "plots",
    "experiments",
    "remotes",
)
PARAMETER_FILES = ("training_recipe.json",)
METRIC_FILES = (TRAIN_RESULTS_FILE, ALL_RESULTS_FILE, EVALUATION_REPORT_FILE)
PLOT_FILES = (TRAINING_HISTORY_FILE,)
REPORT_FILES = (EVALUATION_MARKDOWN_FILE,)
MODEL_ARTIFACT_SUFFIXES = {".pt", ".safetensors", ".bin", ".ckpt", ".onnx"}
MODEL_ARTIFACT_NAMES = {"tokenizer.json", "latest.json", "best.json"}


@dataclass(frozen=True, slots=True)
class DvcRuntimeInfo:
    """Describe DVC availability and Aion's local export surface."""

    version: str | None
    features: tuple[str, ...]
    export_command: str


@dataclass(frozen=True, slots=True)
class DvcStageExport:
    """Represent a DVC-style stage export for one Aion checkpoint directory."""

    stage_name: str
    command: str
    deps: tuple[str, ...]
    outs: tuple[str, ...]
    metrics: tuple[str, ...]
    plots: tuple[str, ...]
    param_files: tuple[str, ...]
    params: dict[str, str]
    metric_values: dict[str, float]
    source_files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible DVC-style stage export."""

        stage = {
            "cmd": self.command,
            "deps": list(self.deps),
            "outs": list(self.outs),
            "metrics": list(self.metrics),
            "plots": list(self.plots),
            "params": list(self.param_files),
        }
        return {
            "format": "aion-dvc-stage-export",
            "schema_version": 1,
            "stage_name": self.stage_name,
            "stage": stage,
            "params": self.params,
            "metric_values": self.metric_values,
            "source_files": list(self.source_files),
            "dvc_mapping": {
                "stage": f"dvc.yaml stages.{self.stage_name}",
                "command": f"dvc.yaml stages.{self.stage_name}.cmd",
                "deps": f"dvc.yaml stages.{self.stage_name}.deps",
                "outs": f"dvc.yaml stages.{self.stage_name}.outs",
                "metrics": f"dvc.yaml stages.{self.stage_name}.metrics",
                "plots": f"dvc.yaml stages.{self.stage_name}.plots",
                "params": f"dvc.yaml stages.{self.stage_name}.params",
                "lock": "dvc.lock after a real dvc repro run",
            },
        }


def dvc_runtime_info() -> DvcRuntimeInfo:
    """Return DVC package status and Aion's export command."""

    return DvcRuntimeInfo(
        version=_installed_distribution_version(DVC_DISTRIBUTION_NAME),
        features=DVC_FEATURES,
        export_command=(
            "aion dvc-export --checkpoint-dir models/<modell>/checkpoints "
            "--data data/train.txt --stage-name train"
        ),
    )


def format_dvc_runtime_summary(info: DvcRuntimeInfo | None = None) -> str:
    """Format DVC data-versioning readiness for doctor and GUI."""

    current = info or dvc_runtime_info()
    return "\n".join(
        [
            "DVC Data Versioning:",
            f"Distribution: {DVC_DISTRIBUTION_NAME}",
            f"Installiert: {'ja' if current.version else 'nein'}",
            f"Version: {current.version or 'nicht gefunden'}",
            f"Features: {', '.join(current.features)}",
            f"Aion-Export: {current.export_command}",
            "Aion-Umsetzung: Trainingslaeufe schreiben DVC-nahe Stage-Exports "
            "mit deps, outs, metrics, plots und params. Installiere bei Bedarf "
            "das Data-Versioning-Extra: .\\python.bat -m pip install -e "
            ".[data-versioning]",
        ]
    )


def dvc_run_export_path(output_dir: Path) -> Path:
    """Return the default JSON export path for an Aion DVC stage."""

    return output_dir / DVC_RUN_EXPORT_FILE


def dvc_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown export path for an Aion DVC stage."""

    return output_dir / DVC_MARKDOWN_FILE


def build_dvc_stage_export(
    checkpoint_dir: Path,
    *,
    data_path: Path | str | None = None,
    stage_name: str = "train",
    command: str | None = None,
) -> DvcStageExport:
    """Build a DVC-style stage export from Aion checkpoint artifacts."""

    resolved_dir = checkpoint_dir.resolve()
    recipe = _load_json_object(resolved_dir / "training_recipe.json")
    train_results = _load_json_object(resolved_dir / TRAIN_RESULTS_FILE)
    all_results = _load_json_object(resolved_dir / ALL_RESULTS_FILE)
    evaluation_report = _load_json_object(resolved_dir / EVALUATION_REPORT_FILE)
    history = _load_metric_history(resolved_dir / TRAINING_HISTORY_FILE)

    deps = _deduplicate(_format_optional_path(data_path))
    outs = _discover_output_artifacts(resolved_dir)
    metrics = _existing_named_files(resolved_dir, METRIC_FILES)
    plots = _existing_named_files(resolved_dir, PLOT_FILES)
    param_files = _existing_named_files(resolved_dir, PARAMETER_FILES)
    source_files = _discover_source_files(resolved_dir)

    params = _flatten_params("recipe", recipe)
    metric_values: dict[str, float] = {}
    _update_numeric_metrics(metric_values, all_results)
    _update_numeric_metrics(metric_values, train_results)
    _update_numeric_metrics(metric_values, _latest_history_metrics(history), prefix="latest.")
    _update_numeric_metrics(
        metric_values, _evaluation_metrics(evaluation_report), prefix="evaluation."
    )

    return DvcStageExport(
        stage_name=stage_name,
        command=command or _default_stage_command(data_path, checkpoint_dir),
        deps=deps,
        outs=outs,
        metrics=metrics,
        plots=plots,
        param_files=param_files,
        params=dict(sorted(params.items())),
        metric_values=dict(sorted(metric_values.items())),
        source_files=source_files,
    )


def write_dvc_stage_export(
    export: DvcStageExport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a DVC-style JSON stage export and Markdown summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or dvc_run_export_path(output_dir)
    markdown_path = markdown_output or dvc_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(export.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_dvc_stage_markdown(export), encoding="utf-8")
    return json_path, markdown_path


def render_dvc_stage_markdown(export: DvcStageExport) -> str:
    """Render a compact Markdown summary for a DVC-style stage export."""

    lines = [
        "# DVC Stage Export",
        "",
        f"- Stage: `{export.stage_name}`",
        f"- Command: `{export.command}`",
        f"- Dependencies: `{len(export.deps)}`",
        f"- Outputs: `{len(export.outs)}`",
        f"- Metrics-Dateien: `{len(export.metrics)}`",
        f"- Plot-Dateien: `{len(export.plots)}`",
        f"- Parameter-Dateien: `{len(export.param_files)}`",
        "",
        "## Stage",
        "",
        "| Feld | Dateien/Werte |",
        "|---|---|",
        f"| `deps` | {_markdown_list(export.deps)} |",
        f"| `outs` | {_markdown_list(export.outs)} |",
        f"| `metrics` | {_markdown_list(export.metrics)} |",
        f"| `plots` | {_markdown_list(export.plots)} |",
        f"| `params` | {_markdown_list(export.param_files)} |",
        "",
        "## Metrikwerte",
        "",
    ]
    if export.metric_values:
        lines.extend(["| Name | Wert |", "|---|---|"])
        for key, value in export.metric_values.items():
            lines.append(f"| `{key}` | `{value}` |")
    else:
        lines.append("Keine numerischen Metriken gefunden.")
    lines.extend(
        [
            "",
            "## DVC-Zuordnung",
            "",
            f"- `stage` -> `dvc.yaml stages.{export.stage_name}`",
            f"- `cmd` -> `dvc.yaml stages.{export.stage_name}.cmd`",
            f"- `deps` -> `dvc.yaml stages.{export.stage_name}.deps`",
            f"- `outs` -> `dvc.yaml stages.{export.stage_name}.outs`",
            f"- `metrics` -> `dvc.yaml stages.{export.stage_name}.metrics`",
            f"- `plots` -> `dvc.yaml stages.{export.stage_name}.plots`",
            f"- `params` -> `dvc.yaml stages.{export.stage_name}.params`",
            "- `dvc.lock` entsteht erst durch einen echten `dvc repro`-Lauf.",
            "",
        ]
    )
    return "\n".join(lines)


def _default_stage_command(data_path: Path | str | None, checkpoint_dir: Path) -> str:
    data_arg = f" --data {_path_text(data_path)}" if data_path is not None else ""
    return f"aion train{data_arg} --checkpoint-dir {_path_text(checkpoint_dir)}"


def _format_optional_path(path: Path | str | None) -> tuple[str, ...]:
    if path is None:
        return ()
    return (_path_text(path),)


def _path_text(path: Path | str) -> str:
    return Path(path).as_posix() if isinstance(path, Path) else str(path).replace("\\", "/")


def _existing_named_files(checkpoint_dir: Path, names: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in names if (checkpoint_dir / name).is_file())


def _discover_output_artifacts(checkpoint_dir: Path) -> tuple[str, ...]:
    if not checkpoint_dir.exists():
        return ()
    artifacts: list[str] = []
    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(checkpoint_dir).as_posix()
        if _is_dvc_output_artifact(path):
            artifacts.append(relative)
    return tuple(artifacts)


def _is_dvc_output_artifact(path: Path) -> bool:
    if path.name in MODEL_ARTIFACT_NAMES:
        return True
    return path.suffix.lower() in MODEL_ARTIFACT_SUFFIXES


def _discover_source_files(checkpoint_dir: Path) -> tuple[str, ...]:
    if not checkpoint_dir.exists():
        return ()
    excluded = {DVC_RUN_EXPORT_FILE, DVC_MARKDOWN_FILE}
    source_files: list[str] = []
    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file() or path.name in excluded:
            continue
        source_files.append(path.relative_to(checkpoint_dir).as_posix())
    return tuple(source_files)


def _deduplicate(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _markdown_list(values: Sequence[str]) -> str:
    if not values:
        return "_keine_"
    return "<br>".join(f"`{value}`" for value in values)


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


def _latest_history_metrics(history: Sequence[Mapping[str, object]]) -> dict[str, float]:
    latest: dict[str, float] = {}
    for event in history:
        for key, value in event.items():
            if key == "step":
                continue
            metric = _finite_float(value)
            if metric is not None:
                latest[key] = metric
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


def _installed_distribution_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None
