from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

EvaluationKind = Literal["metric", "measurement", "comparison"]
BenchmarkParallelism = Literal["single", "data", "tensor"]
KNOWN_TRAINING_STAGES = {
    "pretraining",
    "classification-finetuning",
    "instruction-finetuning",
    "preference-or-rl-finetuning",
    "reasoning-evaluation",
    "custom",
}

TRAINING_HISTORY_FILE = "trainer_metrics.jsonl"
TRAIN_RESULTS_FILE = "train_results.json"
ALL_RESULTS_FILE = "all_results.json"
EVALUATION_REPORT_FILE = "evaluation_report.json"
EVALUATION_MARKDOWN_FILE = "evaluation_report.md"
OPEN_R1_DEFAULT_TEMPERATURE = 0.6
OPEN_R1_DEFAULT_TOP_P = 0.95
OPEN_R1_DEFAULT_MAX_NEW_TOKENS = 32_768
OPEN_R1_DEFAULT_RESPONSES_PER_PROMPT = {
    "aime24": 64,
    "math_500": 4,
    "math-500": 4,
    "gpqa:diamond": 8,
    "lcb:codegeneration": 16,
    "livecodebench": 16,
}


@dataclass(frozen=True, slots=True)
class EvaluationItem:
    name: str
    value: float | int | str | None
    kind: EvaluationKind
    split: str
    higher_is_better: bool | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "kind": self.kind,
            "split": self.split,
            "higher_is_better": self.higher_is_better,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    tasks: tuple[str, ...]
    num_fewshot: int | None
    limit: int | None
    log_samples: bool
    sample_log_path: str | None
    cache_dir: str | None
    check_integrity: bool
    responses_per_prompt: int | None
    responses_per_prompt_by_task: dict[str, int]
    generation_temperature: float | None
    generation_top_p: float | None
    generation_max_new_tokens: int | None
    use_chat_template: bool
    parallelism: BenchmarkParallelism

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": list(self.tasks),
            "num_fewshot": self.num_fewshot,
            "limit": self.limit,
            "log_samples": self.log_samples,
            "sample_log_path": self.sample_log_path,
            "cache_dir": self.cache_dir,
            "check_integrity": self.check_integrity,
            "responses_per_prompt": self.responses_per_prompt,
            "responses_per_prompt_by_task": self.responses_per_prompt_by_task,
            "generation_temperature": self.generation_temperature,
            "generation_top_p": self.generation_top_p,
            "generation_max_new_tokens": self.generation_max_new_tokens,
            "use_chat_template": self.use_chat_template,
            "parallelism": self.parallelism,
        }


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    task: str
    training_stage: str
    dataset: str | None
    checkpoint: str | None
    benchmark: BenchmarkConfig | None
    metrics: list[EvaluationItem]
    source_files: list[str]
    history_events: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "training_stage": self.training_stage,
            "dataset": self.dataset,
            "checkpoint": self.checkpoint,
            "benchmark": self.benchmark.to_dict() if self.benchmark else None,
            "history_events": self.history_events,
            "source_files": self.source_files,
            "metrics": [metric.to_dict() for metric in self.metrics],
            "model_card": {
                "task": self.task,
                "training_stage": self.training_stage,
                "dataset": self.dataset,
                "benchmark": self.benchmark.to_dict() if self.benchmark else None,
                "evaluation_results": [
                    metric.to_dict()
                    for metric in self.metrics
                    if metric.kind in {"metric", "measurement"}
                ],
            },
        }


def evaluation_report_path(output_dir: Path) -> Path:
    return output_dir / EVALUATION_REPORT_FILE


def evaluation_markdown_path(output_dir: Path) -> Path:
    return output_dir / EVALUATION_MARKDOWN_FILE


def _json_safe_value(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    parsed = json.loads(path.read_text(encoding="utf-8"))
    return parsed if isinstance(parsed, dict) else {}


def load_metric_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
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


def parse_benchmark_tasks(raw_tasks: Sequence[str] | None) -> tuple[str, ...]:
    if raw_tasks is None:
        return ()
    tasks: list[str] = []
    seen: set[str] = set()
    for raw in raw_tasks:
        for part in raw.split(","):
            task = part.strip()
            if not task:
                continue
            if any(character.isspace() for character in task):
                raise ValueError(
                    f"Benchmark-Task-Namen duerfen keine Leerzeichen enthalten: {task!r}."
                )
            if task not in seen:
                tasks.append(task)
                seen.add(task)
    return tuple(tasks)


def normalize_open_r1_benchmark_task(task: str) -> str:
    """Extract a stable benchmark name from plain names or LightEval task specs."""

    normalized = task.strip().lower()
    if "|" in normalized:
        parts = [part.strip() for part in normalized.split("|") if part.strip()]
        if len(parts) >= 2:
            normalized = parts[1]
    if normalized.startswith("extended:"):
        normalized = normalized.removeprefix("extended:")
    if normalized.startswith("lighteval:"):
        normalized = normalized.removeprefix("lighteval:")
    return normalized


def open_r1_responses_for_task(task: str) -> int | None:
    """Return Open-R1's documented response count for known reasoning benchmarks."""

    normalized = normalize_open_r1_benchmark_task(task)
    return OPEN_R1_DEFAULT_RESPONSES_PER_PROMPT.get(normalized)


def build_responses_per_prompt_by_task(
    tasks: Sequence[str],
    *,
    responses_per_prompt: int | None = None,
    open_r1_reasoning_defaults: bool = False,
) -> dict[str, int]:
    if responses_per_prompt is not None:
        return {task: responses_per_prompt for task in tasks}
    if not open_r1_reasoning_defaults:
        return {}
    return {
        task: response_count
        for task in tasks
        if (response_count := open_r1_responses_for_task(task)) is not None
    }


def build_benchmark_config(
    *,
    tasks: Sequence[str] | None = None,
    num_fewshot: int | None = None,
    limit: int | None = None,
    log_samples: bool = False,
    sample_log_path: Path | None = None,
    cache_dir: Path | None = None,
    check_integrity: bool = False,
    responses_per_prompt: int | None = None,
    generation_temperature: float | None = None,
    generation_top_p: float | None = None,
    generation_max_new_tokens: int | None = None,
    use_chat_template: bool = False,
    parallelism: BenchmarkParallelism = "single",
    open_r1_reasoning_defaults: bool = False,
) -> BenchmarkConfig | None:
    parsed_tasks = parse_benchmark_tasks(tasks)
    if open_r1_reasoning_defaults:
        if generation_temperature is None:
            generation_temperature = OPEN_R1_DEFAULT_TEMPERATURE
        if generation_top_p is None:
            generation_top_p = OPEN_R1_DEFAULT_TOP_P
        if generation_max_new_tokens is None:
            generation_max_new_tokens = OPEN_R1_DEFAULT_MAX_NEW_TOKENS
        use_chat_template = True
    has_benchmark_options = any(
        (
            parsed_tasks,
            num_fewshot is not None,
            limit is not None,
            log_samples,
            sample_log_path is not None,
            cache_dir is not None,
            check_integrity,
            responses_per_prompt is not None,
            generation_temperature is not None,
            generation_top_p is not None,
            generation_max_new_tokens is not None,
            use_chat_template,
            parallelism != "single",
            open_r1_reasoning_defaults,
        )
    )
    if not has_benchmark_options:
        return None
    if not parsed_tasks:
        raise ValueError("Benchmark-Optionen brauchen mindestens einen --benchmark-task.")
    if num_fewshot is not None and num_fewshot < 0:
        raise ValueError("--num-fewshot darf nicht negativ sein.")
    if limit is not None and limit < 1:
        raise ValueError("--limit muss mindestens 1 sein.")
    if sample_log_path is not None and not log_samples:
        raise ValueError("--sample-log braucht --log-samples.")
    if responses_per_prompt is not None and responses_per_prompt < 1:
        raise ValueError("--responses-per-prompt muss mindestens 1 sein.")
    if generation_temperature is not None and generation_temperature < 0:
        raise ValueError("--benchmark-temperature darf nicht negativ sein.")
    if generation_top_p is not None and not 0 < generation_top_p <= 1:
        raise ValueError("--benchmark-top-p muss groesser als 0 und hoechstens 1 sein.")
    if generation_max_new_tokens is not None and generation_max_new_tokens < 1:
        raise ValueError("--benchmark-max-new-tokens muss mindestens 1 sein.")
    if parallelism not in {"single", "data", "tensor"}:
        raise ValueError("--benchmark-parallelism muss single, data oder tensor sein.")
    responses_by_task = build_responses_per_prompt_by_task(
        parsed_tasks,
        responses_per_prompt=responses_per_prompt,
        open_r1_reasoning_defaults=open_r1_reasoning_defaults,
    )
    return BenchmarkConfig(
        tasks=parsed_tasks,
        num_fewshot=num_fewshot,
        limit=limit,
        log_samples=log_samples,
        sample_log_path=str(sample_log_path) if sample_log_path else None,
        cache_dir=str(cache_dir) if cache_dir else None,
        check_integrity=check_integrity,
        responses_per_prompt=responses_per_prompt,
        responses_per_prompt_by_task=responses_by_task,
        generation_temperature=generation_temperature,
        generation_top_p=generation_top_p,
        generation_max_new_tokens=generation_max_new_tokens,
        use_chat_template=use_chat_template,
        parallelism=parallelism,
    )


def _coerce_metric_value(value: object) -> float | int | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int | float | str):
        safe = _json_safe_value(value)
        return safe if isinstance(safe, int | float | str) else None
    return str(value)


def _last_event_with_value(
    events: list[dict[str, Any]],
    key: str,
) -> dict[str, Any] | None:
    for event in reversed(events):
        if key in event:
            return event
    return None


def _add_item(
    items: list[EvaluationItem],
    *,
    values: dict[str, Any],
    key: str,
    name: str,
    kind: EvaluationKind,
    split: str,
    higher_is_better: bool | None,
    description: str,
) -> None:
    if key not in values:
        return
    items.append(
        EvaluationItem(
            name=name,
            value=_coerce_metric_value(values[key]),
            kind=kind,
            split=split,
            higher_is_better=higher_is_better,
            description=description,
        )
    )


def infer_training_stage(task: str) -> str:
    """Map an evaluation task name to Aion's coarse LLM lifecycle stage."""

    normalized = task.strip().lower().replace("_", "-")
    if not normalized:
        return "custom"
    if any(marker in normalized for marker in ("dpo", "grpo", "preference", "rl")):
        return "preference-or-rl-finetuning"
    if "instruction" in normalized or "sft" in normalized or "chat" in normalized:
        return "instruction-finetuning"
    if "class" in normalized or "spam" in normalized or "sentiment" in normalized:
        return "classification-finetuning"
    if any(
        marker in normalized
        for marker in (
            "aime",
            "boxed",
            "codegeneration",
            "gpqa",
            "lcb",
            "livecodebench",
            "math",
            "mmlu",
            "reason",
        )
    ):
        return "reasoning-evaluation"
    if "language-model" in normalized or "pretrain" in normalized or "perplexity" in normalized:
        return "pretraining"
    return "custom"


def resolve_training_stage(task: str, training_stage: str | None = None) -> str:
    if training_stage is None:
        return infer_training_stage(task)
    stage = training_stage.strip().lower().replace("_", "-")
    if stage not in KNOWN_TRAINING_STAGES:
        allowed = ", ".join(sorted(KNOWN_TRAINING_STAGES))
        raise ValueError(f"Unbekannte Trainingsstufe {training_stage!r}. Erlaubt: {allowed}.")
    return stage


def build_evaluation_report(
    output_dir: Path,
    *,
    task: str = "language-modeling",
    training_stage: str | None = None,
    dataset: str | None = None,
    checkpoint: Path | None = None,
    benchmark_tasks: Sequence[str] | None = None,
    num_fewshot: int | None = None,
    limit: int | None = None,
    log_samples: bool = False,
    sample_log_path: Path | None = None,
    cache_dir: Path | None = None,
    check_integrity: bool = False,
    responses_per_prompt: int | None = None,
    generation_temperature: float | None = None,
    generation_top_p: float | None = None,
    generation_max_new_tokens: int | None = None,
    use_chat_template: bool = False,
    benchmark_parallelism: BenchmarkParallelism = "single",
    open_r1_reasoning_defaults: bool = False,
) -> EvaluationReport:
    train_results_path = output_dir / TRAIN_RESULTS_FILE
    all_results_path = output_dir / ALL_RESULTS_FILE
    history_path = output_dir / TRAINING_HISTORY_FILE

    train_results = _load_json_object(train_results_path)
    history = load_metric_history(history_path)
    source_files = [
        str(path) for path in (history_path, train_results_path, all_results_path) if path.exists()
    ]

    items: list[EvaluationItem] = []
    _add_item(
        items,
        values=train_results,
        key="train_loss",
        name="train_loss",
        kind="metric",
        split="train",
        higher_is_better=False,
        description="Letzter Trainings-Loss; niedriger ist besser.",
    )
    _add_item(
        items,
        values=train_results,
        key="best_eval_loss",
        name="best_eval_loss",
        kind="metric",
        split="validation",
        higher_is_better=False,
        description="Bester Validierungs-Loss aus dem Trainingslauf.",
    )
    _add_item(
        items,
        values=train_results,
        key="best_eval_ppl",
        name="best_eval_perplexity",
        kind="metric",
        split="validation",
        higher_is_better=False,
        description="Beste Validierungs-Perplexity aus dem Trainingslauf.",
    )
    _add_item(
        items,
        values=train_results,
        key="train_runtime",
        name="train_runtime_seconds",
        kind="measurement",
        split="train",
        higher_is_better=False,
        description="Gemessene Laufzeit des Trainingslaufs.",
    )
    _add_item(
        items,
        values=train_results,
        key="train_steps",
        name="train_steps",
        kind="measurement",
        split="train",
        higher_is_better=None,
        description="Abgeschlossene Trainingsschritte.",
    )

    latest_train = _last_event_with_value(history, "loss")
    if latest_train is not None:
        _add_item(
            items,
            values=latest_train,
            key="loss",
            name="latest_logged_train_loss",
            kind="metric",
            split="train",
            higher_is_better=False,
            description="Letzter geloggter Trainings-Loss aus trainer_metrics.jsonl.",
        )
        _add_item(
            items,
            values=latest_train,
            key="ram_gb",
            name="latest_logged_ram_gb",
            kind="measurement",
            split="train",
            higher_is_better=False,
            description="Letzte geloggte RAM-Nutzung in GiB.",
        )
    latest_eval = _last_event_with_value(history, "eval_loss")
    if latest_eval is not None:
        _add_item(
            items,
            values=latest_eval,
            key="eval_loss",
            name="latest_logged_eval_loss",
            kind="metric",
            split="validation",
            higher_is_better=False,
            description="Letzter geloggter Validierungs-Loss.",
        )
        _add_item(
            items,
            values=latest_eval,
            key="eval_ppl",
            name="latest_logged_eval_perplexity",
            kind="metric",
            split="validation",
            higher_is_better=False,
            description="Letzte geloggte Validierungs-Perplexity.",
        )

    resolved_checkpoint = str(checkpoint) if checkpoint else None
    if resolved_checkpoint is None and "checkpoint" in train_results:
        checkpoint_value = train_results["checkpoint"]
        if isinstance(checkpoint_value, str):
            resolved_checkpoint = checkpoint_value

    return EvaluationReport(
        task=task,
        training_stage=resolve_training_stage(task, training_stage),
        dataset=dataset,
        checkpoint=resolved_checkpoint,
        benchmark=build_benchmark_config(
            tasks=benchmark_tasks,
            num_fewshot=num_fewshot,
            limit=limit,
            log_samples=log_samples,
            sample_log_path=sample_log_path,
            cache_dir=cache_dir,
            check_integrity=check_integrity,
            responses_per_prompt=responses_per_prompt,
            generation_temperature=generation_temperature,
            generation_top_p=generation_top_p,
            generation_max_new_tokens=generation_max_new_tokens,
            use_chat_template=use_chat_template,
            parallelism=benchmark_parallelism,
            open_r1_reasoning_defaults=open_r1_reasoning_defaults,
        ),
        metrics=items,
        source_files=source_files,
        history_events=len(history),
    )


def render_evaluation_markdown(report: EvaluationReport) -> str:
    lines = [
        "# Evaluation Report",
        "",
        f"- Task: `{report.task}`",
        f"- Training Stage: `{report.training_stage}`",
        f"- Dataset: `{report.dataset or '-'}`",
        f"- Checkpoint: `{report.checkpoint or '-'}`",
        f"- History Events: `{report.history_events}`",
    ]
    if report.benchmark is not None:
        benchmark = report.benchmark
        fewshot = benchmark.num_fewshot if benchmark.num_fewshot is not None else "-"
        limit = benchmark.limit if benchmark.limit is not None else "-"
        responses = benchmark.responses_per_prompt if benchmark.responses_per_prompt else "-"
        responses_by_task = (
            ", ".join(
                f"{task}={count}" for task, count in benchmark.responses_per_prompt_by_task.items()
            )
            or "-"
        )
        temperature = (
            benchmark.generation_temperature
            if benchmark.generation_temperature is not None
            else "-"
        )
        top_p = benchmark.generation_top_p if benchmark.generation_top_p is not None else "-"
        max_new_tokens = (
            benchmark.generation_max_new_tokens
            if benchmark.generation_max_new_tokens is not None
            else "-"
        )
        lines.extend(
            [
                "",
                "## Benchmark-Plan",
                "",
                f"- Tasks: `{', '.join(benchmark.tasks)}`",
                f"- Few-Shot: `{fewshot}`",
                f"- Limit: `{limit}`",
                f"- Antworten pro Prompt: `{responses}`",
                f"- Antworten pro Task: `{responses_by_task}`",
                f"- Temperatur: `{temperature}`",
                f"- Top-p: `{top_p}`",
                f"- Max. neue Tokens: `{max_new_tokens}`",
                f"- Chat-Template: `{'ja' if benchmark.use_chat_template else 'nein'}`",
                f"- Parallelismus: `{benchmark.parallelism}`",
                f"- Samples loggen: `{'ja' if benchmark.log_samples else 'nein'}`",
                f"- Sample-Log: `{benchmark.sample_log_path or '-'}`",
                f"- Cache: `{benchmark.cache_dir or '-'}`",
                f"- Integritaetscheck: `{'ja' if benchmark.check_integrity else 'nein'}`",
            ]
        )
    lines.extend(
        [
            "",
            "| Name | Split | Type | Value | Direction |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for item in report.metrics:
        if item.higher_is_better is True:
            direction = "hoeher besser"
        elif item.higher_is_better is False:
            direction = "niedriger besser"
        else:
            direction = "-"
        lines.append(
            f"| `{item.name}` | `{item.split}` | `{item.kind}` | `{item.value}` | {direction} |"
        )
    lines.extend(["", "## Quellen", ""])
    if report.source_files:
        lines.extend(f"- `{source}`" for source in report.source_files)
    else:
        lines.append("- Keine lokalen Metrikdateien gefunden.")
    lines.append("")
    return "\n".join(lines)


def write_evaluation_report(
    report: EvaluationReport,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    json_path = json_output or evaluation_report_path(output_dir)
    markdown_path = markdown_output or evaluation_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_payload = json.dumps(report.to_dict(), ensure_ascii=True, indent=2, sort_keys=True)
    json_path.write_text(json_payload + "\n", encoding="utf-8")
    markdown_path.write_text(render_evaluation_markdown(report), encoding="utf-8")
    return json_path, markdown_path
