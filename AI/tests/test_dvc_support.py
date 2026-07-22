import json
from importlib import metadata
from pathlib import Path

import pytest

import aion.dvc_support as dvc_support


def test_build_dvc_stage_export_collects_stage_parts(tmp_path: Path) -> None:
    (tmp_path / "training_recipe.json").write_text(
        json.dumps(
            {
                "workflow": "pretraining",
                "train_config": {
                    "learning_rate": 0.001,
                    "batch_size": 2,
                    "moe_num_experts": 8,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "trainer_metrics.jsonl").write_text(
        '{"step": 1, "loss": 0.8, "train_tokens_per_second": 42.0}\n'
        '{"step": 2, "loss": 0.7, "train_tokens_per_second": 45.0}\n',
        encoding="utf-8",
    )
    (tmp_path / "train_results.json").write_text('{"train_loss": 0.7}', encoding="utf-8")
    (tmp_path / "all_results.json").write_text('{"runtime_seconds": 3.5}', encoding="utf-8")
    (tmp_path / "evaluation_report.json").write_text(
        json.dumps({"metrics": [{"name": "eval_loss", "value": 0.6}]}),
        encoding="utf-8",
    )
    (tmp_path / "evaluation_report.md").write_text("# Eval\n", encoding="utf-8")
    (tmp_path / "latest.pt").write_bytes(b"checkpoint")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    export = dvc_support.build_dvc_stage_export(
        tmp_path,
        data_path=Path("data/train.txt"),
        stage_name="train-small",
        command="aion train --data data/train.txt",
    )

    assert export.stage_name == "train-small"
    assert export.command == "aion train --data data/train.txt"
    assert export.deps == ("data/train.txt",)
    assert "latest.pt" in export.outs
    assert "tokenizer.json" in export.outs
    assert "train_results.json" in export.metrics
    assert "all_results.json" in export.metrics
    assert "evaluation_report.json" in export.metrics
    assert export.plots == ("trainer_metrics.jsonl",)
    assert export.param_files == ("training_recipe.json",)
    assert export.params["recipe.train_config.learning_rate"] == "0.001"
    assert export.metric_values["train_loss"] == 0.7
    assert export.metric_values["runtime_seconds"] == 3.5
    assert export.metric_values["latest.loss"] == 0.7
    assert export.metric_values["evaluation.eval_loss"] == 0.6

    payload = export.to_dict()
    assert payload["dvc_mapping"]["stage"] == "dvc.yaml stages.train-small"
    assert payload["stage"]["deps"] == ["data/train.txt"]


def test_write_dvc_stage_export_writes_json_and_markdown(tmp_path: Path) -> None:
    (tmp_path / "train_results.json").write_text('{"train_loss": 0.5}', encoding="utf-8")

    export = dvc_support.build_dvc_stage_export(tmp_path, data_path="data/train.txt")
    json_path, markdown_path = dvc_support.write_dvc_stage_export(export, tmp_path)

    assert json_path == tmp_path / "dvc_run.json"
    assert markdown_path == tmp_path / "dvc_run.md"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["format"] == "aion-dvc-stage-export"
    assert payload["stage"]["metrics"] == ["train_results.json"]
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# DVC Stage Export" in markdown
    assert "`train_results.json`" in markdown
    assert "dvc.yaml stages.train" in markdown


def test_format_dvc_runtime_summary_reports_data_versioning_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dvc_support.metadata, "version", lambda name: "3.60.0")

    summary = dvc_support.format_dvc_runtime_summary()

    assert "DVC Data Versioning:" in summary
    assert "Installiert: ja" in summary
    assert "Version: 3.60.0" in summary
    assert "data-versioning" in summary


def test_format_dvc_runtime_summary_handles_missing_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_distribution(distribution_name: str) -> str:
        raise metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(dvc_support.metadata, "version", missing_distribution)

    summary = dvc_support.format_dvc_runtime_summary()

    assert "Installiert: nein" in summary
    assert "Version: nicht gefunden" in summary
