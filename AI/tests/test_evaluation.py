import json
from pathlib import Path

from aion.evaluation import (
    build_benchmark_config,
    build_evaluation_report,
    build_responses_per_prompt_by_task,
    evaluation_markdown_path,
    evaluation_report_path,
    infer_training_stage,
    load_metric_history,
    open_r1_responses_for_task,
    parse_benchmark_tasks,
    render_evaluation_markdown,
    resolve_training_stage,
    write_evaluation_report,
)


def test_load_metric_history_reads_jsonl_events(tmp_path: Path) -> None:
    path = tmp_path / "trainer_metrics.jsonl"
    path.write_text(
        '{"step": 1, "loss": 2.0}\n{"step": 2, "loss": 1.5, "eval_loss": 1.4}\n',
        encoding="utf-8",
    )

    history = load_metric_history(path)

    assert history == [
        {"step": 1, "loss": 2.0},
        {"step": 2, "loss": 1.5, "eval_loss": 1.4},
    ]


def test_parse_benchmark_tasks_splits_commas_and_keeps_wildcards() -> None:
    assert parse_benchmark_tasks(["hellaswag,mmlu", "lambada_openai_mt_*", "mmlu"]) == (
        "hellaswag",
        "mmlu",
        "lambada_openai_mt_*",
    )


def test_build_benchmark_config_validates_options() -> None:
    try:
        build_benchmark_config(num_fewshot=5)
    except ValueError as exc:
        assert "benchmark-task" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Benchmark config accepted options without tasks")

    try:
        build_benchmark_config(tasks=["hellaswag"], limit=0)
    except ValueError as exc:
        assert "--limit" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Benchmark config accepted an empty limit")

    try:
        build_benchmark_config(tasks=["hellaswag"], sample_log_path=Path("samples.jsonl"))
    except ValueError as exc:
        assert "--log-samples" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Benchmark config accepted sample log without logging")

    try:
        build_benchmark_config(tasks=["aime24"], responses_per_prompt=0)
    except ValueError as exc:
        assert "--responses-per-prompt" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Benchmark config accepted zero responses per prompt")

    try:
        build_benchmark_config(tasks=["aime24"], generation_top_p=1.5)
    except ValueError as exc:
        assert "--benchmark-top-p" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Benchmark config accepted invalid top-p")


def test_open_r1_response_defaults_handle_plain_and_lighteval_tasks() -> None:
    assert open_r1_responses_for_task("aime24") == 64
    assert open_r1_responses_for_task("math_500") == 4
    assert open_r1_responses_for_task("gpqa:diamond") == 8
    assert open_r1_responses_for_task("extended|lcb:codegeneration|0|0") == 16
    assert open_r1_responses_for_task("hellaswag") is None

    responses = build_responses_per_prompt_by_task(
        ["aime24", "math_500", "hellaswag"],
        open_r1_reasoning_defaults=True,
    )

    assert responses == {"aime24": 64, "math_500": 4}


def test_infer_training_stage_from_task_name() -> None:
    assert infer_training_stage("language-modeling") == "pretraining"
    assert infer_training_stage("spam-classification") == "classification-finetuning"
    assert infer_training_stage("instruction-sft") == "instruction-finetuning"
    assert infer_training_stage("grpo-reasoning") == "preference-or-rl-finetuning"
    assert infer_training_stage("aime24") == "reasoning-evaluation"
    assert infer_training_stage("unknown") == "custom"


def test_resolve_training_stage_validates_explicit_value() -> None:
    assert (
        resolve_training_stage("language-modeling", "instruction_finetuning")
        == "instruction-finetuning"
    )
    try:
        resolve_training_stage("language-modeling", "mystery-stage")
    except ValueError as exc:
        assert "Unbekannte Trainingsstufe" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("resolve_training_stage accepted an invalid stage")


def test_build_evaluation_report_summarizes_trainer_outputs(tmp_path: Path) -> None:
    (tmp_path / "train_results.json").write_text(
        json.dumps(
            {
                "train_loss": 1.25,
                "train_runtime": 12.5,
                "train_steps": 42,
                "best_eval_loss": 1.1,
                "best_eval_ppl": 3.0,
                "checkpoint": "models/test/checkpoints/latest.pt",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "all_results.json").write_text("{}", encoding="utf-8")
    (tmp_path / "trainer_metrics.jsonl").write_text(
        '{"step": 40, "loss": 1.3, "ram_gb": 0.9}\n'
        '{"step": 42, "loss": 1.25, "eval_loss": 1.1, "eval_ppl": 3.0}\n',
        encoding="utf-8",
    )

    report = build_evaluation_report(
        tmp_path,
        dataset="data/validation.txt",
        task="language-modeling",
    )

    metric_names = {metric.name for metric in report.metrics}
    assert "train_loss" in metric_names
    assert "best_eval_loss" in metric_names
    assert "latest_logged_eval_perplexity" in metric_names
    assert report.history_events == 2
    assert report.dataset == "data/validation.txt"
    assert report.checkpoint == "models/test/checkpoints/latest.pt"
    assert report.training_stage == "pretraining"
    assert report.to_dict()["model_card"]["task"] == "language-modeling"
    assert report.to_dict()["model_card"]["training_stage"] == "pretraining"


def test_build_evaluation_report_includes_benchmark_plan(tmp_path: Path) -> None:
    report = build_evaluation_report(
        tmp_path,
        task="aime24",
        benchmark_tasks=["aime24,math_500"],
        num_fewshot=5,
        limit=10,
        log_samples=True,
        sample_log_path=Path("reports/samples.jsonl"),
        cache_dir=Path("reports/cache"),
        check_integrity=True,
        open_r1_reasoning_defaults=True,
    )

    payload = report.to_dict()

    assert report.training_stage == "reasoning-evaluation"
    assert payload["benchmark"]["tasks"] == ["aime24", "math_500"]
    assert payload["benchmark"]["num_fewshot"] == 5
    assert payload["benchmark"]["limit"] == 10
    assert payload["benchmark"]["log_samples"] is True
    assert Path(payload["benchmark"]["sample_log_path"]) == Path("reports/samples.jsonl")
    assert Path(payload["benchmark"]["cache_dir"]) == Path("reports/cache")
    assert payload["benchmark"]["check_integrity"] is True
    assert payload["benchmark"]["responses_per_prompt_by_task"] == {
        "aime24": 64,
        "math_500": 4,
    }
    assert payload["benchmark"]["generation_temperature"] == 0.6
    assert payload["benchmark"]["generation_top_p"] == 0.95
    assert payload["benchmark"]["generation_max_new_tokens"] == 32768
    assert payload["benchmark"]["use_chat_template"] is True
    assert payload["model_card"]["benchmark"]["tasks"] == [
        "aime24",
        "math_500",
    ]


def test_write_evaluation_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = build_evaluation_report(tmp_path, checkpoint=Path("latest.pt"))

    json_path, markdown_path = write_evaluation_report(report, tmp_path)

    assert json_path == evaluation_report_path(tmp_path)
    assert markdown_path == evaluation_markdown_path(tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["checkpoint"] == "latest.pt"
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Evaluation Report" in markdown
    assert "- Training Stage: `pretraining`" in markdown
    assert "Keine lokalen Metrikdateien gefunden" in markdown


def test_render_evaluation_markdown_contains_metric_table(tmp_path: Path) -> None:
    (tmp_path / "train_results.json").write_text(
        '{"train_loss": 0.5, "train_steps": 3}',
        encoding="utf-8",
    )
    report = build_evaluation_report(tmp_path)

    markdown = render_evaluation_markdown(report)

    assert "| `train_loss` | `train` | `metric` | `0.5` | niedriger besser |" in markdown
    assert "| `train_steps` | `train` | `measurement` | `3` | - |" in markdown


def test_render_evaluation_markdown_contains_benchmark_plan(tmp_path: Path) -> None:
    report = build_evaluation_report(
        tmp_path,
        benchmark_tasks=["aime24"],
        num_fewshot=5,
        limit=10,
        log_samples=True,
        sample_log_path=Path("samples.jsonl"),
        responses_per_prompt=8,
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_max_new_tokens=32768,
        use_chat_template=True,
        benchmark_parallelism="data",
    )

    markdown = render_evaluation_markdown(report)

    assert "## Benchmark-Plan" in markdown
    assert "- Tasks: `aime24`" in markdown
    assert "- Few-Shot: `5`" in markdown
    assert "- Limit: `10`" in markdown
    assert "- Antworten pro Prompt: `8`" in markdown
    assert "- Antworten pro Task: `aime24=8`" in markdown
    assert "- Temperatur: `0.6`" in markdown
    assert "- Top-p: `0.95`" in markdown
    assert "- Max. neue Tokens: `32768`" in markdown
    assert "- Chat-Template: `ja`" in markdown
    assert "- Parallelismus: `data`" in markdown
    assert "- Samples loggen: `ja`" in markdown
