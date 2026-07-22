from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import aion.cli as cli
from aion.cli import build_parser
from aion.secrets_support import GeneratedSecret
from aion.twelve_factor import AION_ACTIVITY_LOG_DIR_ENV


def test_cli_help_shows_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["train", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--steps STEPS" in output
    assert "(default: 500)" in output


def test_cli_accepts_argument_file(tmp_path: Path) -> None:
    args_file = tmp_path / "train.args"
    args_file.write_text(
        "\n".join(
            [
                "# Aion response file",
                "train",
                "--steps",
                "7",
                "",
                "--checkpoint-dir",
                str(tmp_path / "checkpoints with spaces"),
            ]
        ),
        encoding="utf-8",
    )

    args = build_parser().parse_args([f"@{args_file}"])

    assert args.command == "train"
    assert args.steps == 7
    assert args.checkpoint_dir == str(tmp_path / "checkpoints with spaces")


def test_cli_rejects_abbreviated_long_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["train", "--ste", "7"])

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "unrecognized arguments: --ste 7" in error


def test_cli_accepts_commit_message_check_command(tmp_path: Path) -> None:
    message_file = tmp_path / "COMMIT_EDITMSG"

    args = build_parser().parse_args(["check-commit-message", str(message_file)])

    assert args.command == "check-commit-message"
    assert args.message_file == str(message_file)


def test_serve_openai_parser_leaves_runtime_defaults_to_environment() -> None:
    args = build_parser().parse_args(["serve-openai"])

    assert args.command == "serve-openai"
    assert args.checkpoint is None
    assert args.model_name is None
    assert args.host is None
    assert args.port is None
    assert args.device is None
    assert args.cpu_offload_layers is None
    assert args.backend is None
    assert args.openvino_device is None
    assert args.openvino_model is None
    assert args.api_key is None
    assert args.max_request_bytes is None


def test_generate_api_key_parser_uses_secure_default() -> None:
    args = build_parser().parse_args(["generate-api-key"])

    assert args.command == "generate-api-key"
    assert args.random_bytes == 32


def test_generate_api_key_parser_accepts_larger_entropy_budget() -> None:
    args = build_parser().parse_args(["generate-api-key", "--bytes", "48"])

    assert args.command == "generate-api-key"
    assert args.random_bytes == 48


def test_compose_model_config_parser_accepts_hydra_style_overrides() -> None:
    args = build_parser().parse_args(
        [
            "compose-model-config",
            "--config",
            "configs/model.yaml",
            "--override",
            "model.embed_dim=128",
            "--override",
            "model.num_heads=4,8",
            "--multirun",
        ]
    )

    assert args.command == "compose-model-config"
    assert args.config == "configs/model.yaml"
    assert args.override == ["model.embed_dim=128", "model.num_heads=4,8"]
    assert args.multirun is True


def test_compose_model_config_command_outputs_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "compose-model-config",
            "--override",
            "model.embed_dim=128",
            "--override",
            "model.num_heads=4",
        ],
    )

    cli.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["embed_dim"] == 128
    assert payload["num_heads"] == 4


def test_compose_model_config_command_reads_omegaconf_yaml(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "model.yaml"
    config_path.write_text("model:\n  embed_dim: 192\n  num_heads: 6\n", encoding="utf-8")
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "compose-model-config",
            "--config",
            str(config_path),
            "--override",
            "model.num_heads=3",
        ],
    )

    cli.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["embed_dim"] == 192
    assert payload["num_heads"] == 3


def test_mlflow_export_command_writes_run_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "train_results.json").write_text('{"train_loss": 0.5}', encoding="utf-8")
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "mlflow-export",
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--experiment-name",
            "aion-test",
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "MLflow-Run-Export:" in output
    payload = json.loads((checkpoint_dir / "mlflow_run.json").read_text(encoding="utf-8"))
    assert payload["experiment_name"] == "aion-test"
    assert payload["metrics"]["train_loss"] == 0.5


def test_dvc_export_command_writes_stage_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "train_results.json").write_text('{"train_loss": 0.5}', encoding="utf-8")
    (checkpoint_dir / "latest.pt").write_bytes(b"checkpoint")
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "dvc-export",
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--data",
            "data/train.txt",
            "--stage-name",
            "train-test",
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "DVC-Stage-Export:" in output
    payload = json.loads((checkpoint_dir / "dvc_run.json").read_text(encoding="utf-8"))
    assert payload["stage_name"] == "train-test"
    assert payload["stage"]["deps"] == ["data/train.txt"]
    assert payload["stage"]["outs"] == ["latest.pt"]
    assert payload["metric_values"]["train_loss"] == 0.5


def test_docker_plan_command_writes_plan_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "docker"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "docker-plan",
            "--output-dir",
            str(output_dir),
            "--project-name",
            "aion-test",
            "--image-name",
            "aion:test",
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Docker-Python-Plan:" in output
    payload = json.loads((output_dir / "docker_python_plan.json").read_text(encoding="utf-8"))
    assert payload["project_name"] == "aion-test"
    assert payload["image_name"] == "aion:test"
    assert [stage["name"] for stage in payload["stages"]] == [
        "containerize",
        "develop",
        "quality",
        "ci_cd",
        "local_kubernetes",
    ]


def test_docker_scaffold_command_writes_dockerfile_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "docker"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "docker-scaffold",
            "--output-dir",
            str(output_dir),
            "--project-name",
            "aion-test",
            "--base-image",
            "python:3.14-slim",
            "--port",
            "9000",
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    dockerfile = (output_dir / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (output_dir / ".dockerignore").read_text(encoding="utf-8")
    assert "Dockerfile-Scaffold:" in output
    assert "Quelle: https://docs.docker.com/reference/dockerfile/" in output
    assert "EXPOSE 9000" in dockerfile
    assert 'ENTRYPOINT ["python", "-m", "aion.cli"]' in dockerfile
    assert "_research/" in dockerignore


def test_python_devguide_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "python-devguide"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "python-devguide-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Python-Devguide-Report:" in output
    payload = json.loads((output_dir / "python_devguide_report.json").read_text(encoding="utf-8"))
    assert payload["format"] == "aion-python-devguide-report"
    assert "running and writing tests" in payload["source_topics"]
    assert (output_dir / "python_devguide_report.md").exists()


def test_jax_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "jax"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "jax-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "JAX-Report:" in output
    payload = json.loads((output_dir / "jax_readiness_report.json").read_text(encoding="utf-8"))
    assert payload["format"] == "aion-jax-readiness-report"
    assert "jit compilation" in payload["source_topics"]
    assert (output_dir / "jax_readiness_report.md").exists()


def test_flax_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "flax"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "flax-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Flax-Report:" in output
    payload = json.loads((output_dir / "flax_readiness_report.json").read_text(encoding="utf-8"))
    assert payload["format"] == "aion-flax-readiness-report"
    assert "Flax NNX" in payload["source_topics"]
    assert (output_dir / "flax_readiness_report.md").exists()


def test_maxtext_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "maxtext"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "maxtext-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "MaxText-Report:" in output
    payload = json.loads((output_dir / "maxtext_scaling_report.json").read_text(encoding="utf-8"))
    assert payload["format"] == "aion-maxtext-scaling-report"
    assert "large MoE models" in payload["source_topics"]
    assert (output_dir / "maxtext_scaling_report.md").exists()


def test_t5x_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "t5x"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "t5x-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "T5X-Report:" in output
    payload = json.loads((output_dir / "t5x_readiness_report.json").read_text(encoding="utf-8"))
    assert payload["format"] == "aion-t5x-readiness-report"
    assert "SeqIO tasks and mixtures" in payload["source_topics"]
    assert (output_dir / "t5x_readiness_report.md").exists()


def test_ai_principles_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "ai-principles"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "ai-principles-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "AI-Principles-Report:" in output
    payload = json.loads((output_dir / "ai_principles_report.json").read_text(encoding="utf-8"))
    assert payload["format"] == "aion-ai-principles-report"
    assert "avoid unfair bias" in payload["source_topics"]
    assert payload["ready_checkpoints"] == 8
    assert (output_dir / "ai_principles_report.md").exists()


def test_microsoft_responsible_ai_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "microsoft-responsible-ai"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "microsoft-responsible-ai-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Microsoft-Responsible-AI-Report:" in output
    payload = json.loads(
        (output_dir / "microsoft_responsible_ai_report.json").read_text(encoding="utf-8")
    )
    assert payload["format"] == "aion-microsoft-responsible-ai-report"
    assert payload["schema_version"] == 1
    assert "six core values" in payload["source_topics"]
    assert "Responsible AI Dashboard" in payload["source_topics"]
    assert payload["implemented_values"] == 5
    assert (output_dir / "microsoft_responsible_ai_report.md").exists()


def test_meta_llama_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "meta-llama"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "meta-llama-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Meta-Llama-Report:" in output
    payload = json.loads(
        (output_dir / "meta_llama_ecosystem_report.json").read_text(encoding="utf-8")
    )
    assert payload["format"] == "aion-meta-llama-ecosystem-report"
    assert payload["schema_version"] == 2
    assert "Llama Cookbook for inference fine-tuning and RAG" in payload["source_topics"]
    assert payload["repository_count"] == 12
    assert payload["cookbook_recipe_count"] == 7
    assert payload["total_gates"] == 13
    assert "Cookbook-Rezepte: 7" in output
    assert (output_dir / "meta_llama_ecosystem_report.md").exists()


def test_deepspeed_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "deepspeed"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "deepspeed-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "DeepSpeed-Report:" in output
    payload = json.loads(
        (output_dir / "deepspeed_readiness_report.json").read_text(encoding="utf-8")
    )
    assert payload["format"] == "aion-deepspeed-readiness-report"
    assert "DeepSpeed-MoE" in payload["source_topics"]
    assert "ZeRO-Infinity" in payload["source_topics"]
    assert (output_dir / "deepspeed_readiness_report.md").exists()


def test_onnxruntime_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "onnxruntime"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "onnxruntime-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "ONNX-Runtime-Report:" in output
    payload = json.loads(
        (output_dir / "onnxruntime_readiness_report.json").read_text(encoding="utf-8")
    )
    assert payload["format"] == "aion-onnxruntime-readiness-report"
    assert "graph optimizations and transforms" in payload["source_topics"]
    assert "QNN Plugin Execution Provider repository" in payload["source_topics"]
    assert "single-line ORTModule model wrap" in payload["source_topics"]
    assert payload["schema_version"] == 2
    assert payload["training_contracts"][0]["name"] == "Install torch-ort"
    assert payload["torch_ort_configure_command"] == ["python", "-m", "torch_ort.configure"]
    assert (output_dir / "onnxruntime_readiness_report.md").exists()


def test_semantic_kernel_report_command_writes_report_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "semantic-kernel"
    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path / "logs"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aion",
            "semantic-kernel-report",
            "--output-dir",
            str(output_dir),
        ],
    )

    cli.main()

    output = capsys.readouterr().out
    assert "Semantic-Kernel-Report:" in output
    payload = json.loads(
        (output_dir / "semantic_kernel_readiness_report.json").read_text(encoding="utf-8")
    )
    assert payload["format"] == "aion-semantic-kernel-readiness-report"
    assert payload["schema_version"] == 1
    assert "build AI agents" in payload["source_topics"]
    assert "model calls a function through middleware" in payload["source_topics"]
    assert payload["integration_gates"][1]["name"] == "Function call allowlist"
    assert payload["python_package"] == "semantic-kernel"
    assert (output_dir / "semantic_kernel_readiness_report.md").exists()


def test_generate_api_key_command_does_not_log_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = GeneratedSecret(value="terminal-only-secret", random_bytes=32, estimated_bits=256)

    monkeypatch.setenv(AION_ACTIVITY_LOG_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["aion", "generate-api-key"])
    monkeypatch.setattr(cli, "generate_urlsafe_secret", lambda _random_bytes: secret)

    cli.main()

    output = capsys.readouterr().out
    assert "terminal-only-secret" in output

    log_text = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("aion_*.jsonl"))
    assert "api_key_generated" in log_text
    assert '"random_bytes": 32' in log_text
    assert "terminal-only-secret" not in log_text
