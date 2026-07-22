from __future__ import annotations

import json
from pathlib import Path

import aion.mlflow_support as mlflow_support


def test_build_mlflow_run_export_collects_params_metrics_and_artifacts(tmp_path: Path) -> None:
    (tmp_path / "training_recipe.json").write_text(
        json.dumps(
            {
                "workflow": "pretraining",
                "train_config": {
                    "batch_size": 2,
                    "model": {"embed_dim": 128, "num_heads": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "trainer_metrics.jsonl").write_text(
        '{"step": 1, "loss": 2.0, "ram_gb": 1.5}\n{"step": 2, "loss": 1.5, "eval_loss": 1.4}\n',
        encoding="utf-8",
    )
    (tmp_path / "train_results.json").write_text(
        '{"train_loss": 1.25, "train_steps": 2}',
        encoding="utf-8",
    )
    (tmp_path / "evaluation_report.json").write_text(
        json.dumps(
            {
                "task": "language-modeling",
                "training_stage": "pretraining",
                "metrics": [
                    {"name": "best_eval_loss", "value": 1.1},
                    {"name": "note", "value": "nicht numerisch"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "latest.pt").write_bytes(b"checkpoint")

    export = mlflow_support.build_mlflow_run_export(
        tmp_path,
        experiment_name="aion-test",
        run_name="tiny-run",
    )

    assert export.experiment_name == "aion-test"
    assert export.run_name == "tiny-run"
    assert export.params["recipe.workflow"] == "pretraining"
    assert export.params["recipe.train_config.model.embed_dim"] == "128"
    assert export.params["evaluation.task"] == "language-modeling"
    assert export.metrics["train_loss"] == 1.25
    assert export.metrics["latest.loss"] == 1.5
    assert export.metrics["evaluation.best_eval_loss"] == 1.1
    assert [point.to_dict() for point in export.metric_history if point.key == "loss"] == [
        {
            "key": "loss",
            "value": 2.0,
            "step": 1,
            "source": "trainer_metrics.jsonl",
        },
        {
            "key": "loss",
            "value": 1.5,
            "step": 2,
            "source": "trainer_metrics.jsonl",
        },
    ]
    assert "latest.pt" in export.artifacts
    assert "training_recipe.json" in export.source_files


def test_write_mlflow_run_export_writes_json_and_markdown(tmp_path: Path) -> None:
    (tmp_path / "train_results.json").write_text('{"train_loss": 0.5}', encoding="utf-8")
    export = mlflow_support.build_mlflow_run_export(tmp_path)

    json_path, markdown_path = mlflow_support.write_mlflow_run_export(export, tmp_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert json_path == tmp_path / "mlflow_run.json"
    assert markdown_path == tmp_path / "mlflow_run.md"
    assert payload["mlflow_mapping"]["params"] == "mlflow.log_params"
    assert payload["metrics"]["train_loss"] == 0.5
    assert "# MLflow Run Export" in markdown
    assert "`train_loss`" in markdown


def test_format_mlflow_runtime_summary_reports_tracking_extra(monkeypatch) -> None:
    monkeypatch.setattr(mlflow_support.metadata, "version", lambda name: "3.1.0")

    summary = mlflow_support.format_mlflow_runtime_summary()

    assert "MLflow Tracking:" in summary
    assert "Distribution: mlflow" in summary
    assert "Version: 3.1.0" in summary
    assert "pip install -e .[tracking]" in summary
