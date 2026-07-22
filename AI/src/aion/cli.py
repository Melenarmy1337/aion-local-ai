from __future__ import annotations

import argparse
import atexit
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aion.accelerate_support import accelerate_runtime_summary
from aion.activity_log import (
    ActivityLogger,
    ActivityTextStream,
    configure_activity_logging,
    redact_command_arguments,
)
from aion.ai_principles_support import (
    build_ai_principles_report,
    format_ai_principles_summary,
    write_ai_principles_report,
)
from aion.changelog import format_changelog_summary
from aion.config import (
    AMP_DTYPE_CHOICES,
    DEFAULT_LORA_TARGET_MODULES,
    FEED_FORWARD_VARIANT_CHOICES,
    LEARNING_RATE_SCHEDULE_CHOICES,
    OPTIMIZER_CHOICES,
    POSITION_ENCODING_CHOICES,
    format_model_config_schema_summary,
)
from aion.control import set_control
from aion.conventional_commits import (
    ConventionalCommitError,
    format_conventional_commit_summary,
    parse_conventional_commit,
)
from aion.deepspeed_support import (
    build_deepspeed_readiness_report,
    format_deepspeed_runtime_summary,
    write_deepspeed_readiness_report,
)
from aion.docker_support import (
    build_aion_dockerfile_template,
    build_docker_python_plan,
    format_docker_runtime_summary,
    write_aion_dockerfile_template,
    write_docker_python_plan,
)
from aion.dvc_support import (
    build_dvc_stage_export,
    format_dvc_runtime_summary,
    write_dvc_stage_export,
)
from aion.evaluation import build_evaluation_report, write_evaluation_report
from aion.flax_support import (
    build_flax_readiness_report,
    format_flax_runtime_summary,
    write_flax_readiness_report,
)
from aion.generate import DECODING_STRATEGIES, generate_text
from aion.git_support import format_git_repository_summary
from aion.grpo import (
    GRPO_REWARD_NAMES,
    GRPO_SCALE_REWARDS,
    build_grpo_reward_report,
    load_grpo_jsonl_examples,
    parse_reward_weights,
    write_grpo_reward_report,
)
from aion.hardware import (
    get_hardware_info,
    nvidia_smi_summary,
    pytorch_runtime_summary,
    system_hardware_summary,
)
from aion.hydra_support import (
    expand_hydra_multirun_overrides,
    format_hydra_config_summary,
)
from aion.importers import download_huggingface_dataset, download_web_source
from aion.jax_support import (
    build_jax_readiness_report,
    format_jax_runtime_summary,
    write_jax_readiness_report,
)
from aion.maxtext_support import (
    build_maxtext_readiness_report,
    format_maxtext_runtime_summary,
    write_maxtext_readiness_report,
)
from aion.meta_llama_support import (
    build_meta_llama_readiness_report,
    format_meta_llama_summary,
    write_meta_llama_readiness_report,
)
from aion.microsoft_responsible_ai_support import (
    build_microsoft_responsible_ai_report,
    format_microsoft_responsible_ai_summary,
    write_microsoft_responsible_ai_report,
)
from aion.mkdocs_support import format_mkdocs_site_summary
from aion.mlflow_support import (
    build_mlflow_run_export,
    format_mlflow_runtime_summary,
    write_mlflow_run_export,
)
from aion.omegaconf_support import (
    compose_model_config_with_omegaconf,
    format_omegaconf_config_summary,
)
from aion.onnxruntime_support import (
    build_onnxruntime_readiness_report,
    format_onnxruntime_summary,
    write_onnxruntime_readiness_report,
)
from aion.openvino_backend import (
    export_checkpoint_to_openvino,
    openvino_runtime_summary,
)
from aion.optimizers import bitsandbytes_runtime_summary
from aion.package_info import format_package_runtime_summary, format_pip_install_summary
from aion.perplexity import evaluate_checkpoint_perplexity
from aion.pip_audit_support import format_pip_audit_summary
from aion.python_devguide_support import (
    build_python_devguide_report,
    format_python_devguide_summary,
    write_python_devguide_report,
)
from aion.rich_support import format_rich_runtime_summary
from aion.secrets_support import (
    DEFAULT_SECRET_BYTES,
    format_generated_secret,
    generate_urlsafe_secret,
)
from aion.semantic_kernel_support import (
    build_semantic_kernel_readiness_report,
    format_semantic_kernel_summary,
    write_semantic_kernel_readiness_report,
)
from aion.serving import OpenAIServingConfig, serve_openai_compatible
from aion.sources import DEFAULT_EXTENSIONS, prepare_training_sources, write_preparation_report
from aion.sphinx_support import format_sphinx_docs_summary
from aion.t5x_support import (
    build_t5x_readiness_report,
    format_t5x_runtime_summary,
    write_t5x_readiness_report,
)
from aion.tokenizer import (
    DEFAULT_RARE_SEGMENT_LIMIT,
    DEFAULT_RARE_SEGMENT_MAX_CHARS,
    DEFAULT_TOKENIZER_INSPECTION_CHARS,
    STANDARD_TOKENIZER_PATH,
    format_tokenizer_inspection,
    inspect_tokenizer_raw_text,
    load_tokenizer,
    train_bpe_tokenizer,
    write_tokenizer_inspection_report,
)
from aion.train import format_perplexity, make_train_config, train
from aion.twelve_factor import (
    AION_OPENAI_API_KEY_ENV,
    AION_OPENAI_BACKEND_ENV,
    AION_OPENAI_CHECKPOINT_ENV,
    AION_OPENAI_CPU_OFFLOAD_LAYERS_ENV,
    AION_OPENAI_DEVICE_ENV,
    AION_OPENAI_HOST_ENV,
    AION_OPENAI_MAX_REQUEST_BYTES_ENV,
    AION_OPENAI_MODEL_NAME_ENV,
    AION_OPENAI_OPENVINO_DEVICE_ENV,
    AION_OPENAI_OPENVINO_MODEL_ENV,
    AION_OPENAI_PORT_ENV,
    EnvironmentConfigError,
    env_choice,
    env_int,
    env_optional_text,
    env_text,
    format_twelve_factor_config_summary,
)
from aion.typer_support import format_typer_runtime_summary
from aion.uv_support import format_uv_runtime_summary

LOGGER = logging.getLogger(__name__)


class AionArgumentParser(argparse.ArgumentParser):
    """ArgumentParser defaults shared by all Aion CLI commands."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("formatter_class", argparse.ArgumentDefaultsHelpFormatter)
        kwargs.setdefault("fromfile_prefix_chars", "@")
        kwargs.setdefault("allow_abbrev", False)
        kwargs.setdefault("suggest_on_error", True)
        kwargs.setdefault("color", False)
        super().__init__(*args, **kwargs)

    def convert_arg_line_to_args(self, arg_line: str) -> list[str]:
        line = arg_line.strip()
        if not line or line.startswith("#"):
            return []
        return [line]


def build_parser() -> argparse.ArgumentParser:
    parser = AionArgumentParser(
        prog="aion",
        description=(
            "Aion CLI fuer Training, Inferenz, Evaluation, Quellenaufbereitung "
            "und lokale Diagnosen."
        ),
        epilog=(
            "Lange Kommandos koennen mit @args.txt geladen werden. "
            "Die Datei nutzt ein Argument pro Zeile; leere Zeilen und Zeilen "
            "mit # am Anfang werden ignoriert."
        ),
    )
    sub = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="command",
    )

    sub.add_parser("doctor", help="Hardware und Installation anzeigen.")

    compose_parser = sub.add_parser(
        "compose-model-config",
        help="OmegaConf/Hydra-artige ModelConfig aus YAML und dotlist Overrides erzeugen.",
    )
    compose_parser.add_argument(
        "--config",
        help="Optionale OmegaConf-YAML-Datei als Basis, mit Abschnitt `model` oder flach.",
    )
    compose_parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Hydra-artiger Override, z.B. model.embed_dim=384. Mehrfach nutzbar.",
    )
    compose_parser.add_argument(
        "--multirun",
        "-m",
        action="store_true",
        help="Kommagetrennte Override-Werte zu mehreren Configs ausweiten.",
    )
    compose_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")

    train_parser = sub.add_parser("train", help="Mini-Sprachmodell trainieren.")
    train_parser.add_argument(
        "--data",
        default="data/sample.txt",
        help="UTF-8-Trainingsdatei oder vorbereiteter Korpus.",
    )
    train_parser.add_argument(
        "--tokenizer",
        help=(
            "Expliziter Hugging-Face-tokenizers JSON-Pfad. Ohne Wert nutzt neues "
            f"Training den Standard {STANDARD_TOKENIZER_PATH}; Resume nutzt den "
            "Tokenizer-Sidecar des Checkpoints."
        ),
    )
    train_parser.add_argument("--data-start-char", type=int, default=0)
    train_parser.add_argument("--data-max-chars", type=int)
    train_parser.add_argument(
        "--data-stride",
        type=int,
        default=1,
        help=(
            "Token-Abstand zwischen Trainingsfenstern. "
            "1 = maximal ueberlappend wie bisher; "
            "0 = Kontextlaenge, also volle HF-artige Chunks mit weniger Duplikation."
        ),
    )
    train_parser.add_argument(
        "--eval-data",
        help="Optionale UTF-8-Textdatei fuer Validierungs-Loss waehrend des Trainings.",
    )
    train_parser.add_argument(
        "--eval-every",
        type=int,
        default=100,
        help="Validierungs-Loss alle n Trainingssteps berechnen, wenn --eval-data gesetzt ist.",
    )
    train_parser.add_argument(
        "--eval-batches",
        type=int,
        default=4,
        help="Maximale Anzahl Validierungsbatches pro Eval-Lauf.",
    )
    train_parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Anzahl Trainingssteps fuer einen optionalen PyTorch-Profiler-Lauf. 0 deaktiviert.",
    )
    train_parser.add_argument(
        "--profile-warmup-steps",
        type=int,
        default=1,
        help="Anzahl Trainingssteps vor dem Profiler-Fenster, damit Start-Overhead ausbleibt.",
    )
    train_parser.add_argument(
        "--profile-output-dir",
        default="profiles",
        help="Ordner fuer Profiler-Texttabelle und Chrome-Trace.",
    )
    train_parser.add_argument(
        "--no-profile-memory",
        action="store_true",
        help="Speicherprofil im optionalen Profiler deaktivieren.",
    )
    train_parser.add_argument(
        "--profile-with-stack",
        action="store_true",
        help="Python-Datei/Zeilen im Profiler erfassen. Nuetzlich, aber deutlich teurer.",
    )
    train_parser.add_argument(
        "--profile-row-limit",
        type=int,
        default=10,
        help="Zeilenlimit fuer die Profiler-Zusammenfassung.",
    )
    train_parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="TensorBoard-Event-Logging fuer Trainingsmetriken aktivieren.",
    )
    train_parser.add_argument(
        "--tensorboard-log-dir",
        help=("Ordner fuer TensorBoard-Events. Ohne Wert nutzt Aion <checkpoint-dir>/tensorboard."),
    )
    train_parser.add_argument(
        "--device",
        default="auto",
        help=(
            "Device fuer Training, z.B. auto, cpu, cuda, cuda:0, xpu, xpu:0 "
            "oder mit +cpu fuer Hybrid-Offload."
        ),
    )
    train_parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Zielanzahl Trainingssteps fuer diesen Lauf oder Resume-Ziel.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Micro-Batch-Groesse vor Gradient Accumulation.",
    )
    train_parser.add_argument(
        "--context-length",
        type=int,
        default=256,
        help="Token-Kontextlaenge fuer neue Modelle und Trainingsfenster.",
    )
    train_parser.add_argument(
        "--position-encoding",
        default="rope",
        choices=list(POSITION_ENCODING_CHOICES),
        help="Positionskodierung fuer neue Modelle: rope oder learned.",
    )
    train_parser.add_argument(
        "--rope-theta",
        type=float,
        default=10_000.0,
        help="RoPE-Frequenzbasis. Wirkt nur bei --position-encoding rope.",
    )
    train_parser.add_argument(
        "--feed-forward-variant",
        default="swiglu",
        choices=list(FEED_FORWARD_VARIANT_CHOICES),
        help=("Feed-Forward-Block fuer neue Modelle: swiglu, geglu, glu, bilinear oder gelu."),
    )
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--min-learning-rate", type=float)
    train_parser.add_argument(
        "--lr-schedule",
        default="cosine",
        choices=list(LEARNING_RATE_SCHEDULE_CHOICES),
        help=(
            "Lernratenplan: cosine ist Aions bisheriger Warmup+Cosine-Decay; "
            "transformer nutzt den Annotated-Transformer/Noam-Plan mit "
            "d_model^-0.5 und inverser Quadratwurzel nach dem Warmup."
        ),
    )
    train_parser.add_argument("--lr-warmup-steps", type=int, default=0)
    train_parser.add_argument("--weight-decay", type=float, default=0.1)
    train_parser.add_argument("--grad-clip", type=float, default=1.0)
    train_parser.add_argument(
        "--optimizer",
        default="adamw",
        choices=list(OPTIMIZER_CHOICES),
        help="Optimizer: adamw oder adamw8bit ueber bitsandbytes.",
    )
    train_parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
        help="Ordner fuer Checkpoints, Metriken und Trainingsartefakte.",
    )
    train_parser.add_argument(
        "--resume",
        help="Vorhandener Checkpoint, aus dem weitertrainiert wird.",
    )
    train_parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Checkpoint alle n Steps speichern.",
    )
    train_parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Trainingsmetriken alle n Steps ausgeben und schreiben.",
    )
    train_parser.add_argument(
        "--cpu-threads",
        type=int,
        help="CPU-Threadlimit fuer Torch. Ohne Wert bleibt Torch-Default aktiv.",
    )
    train_parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader-Worker-Prozesse. 0 laedt im Hauptprozess.",
    )
    train_parser.add_argument(
        "--data-seed",
        type=int,
        help=(
            "Optionaler Seed nur fuer DataLoader-Shuffle. Ohne Wert nutzt Aion "
            "den normalen Trainingsseed."
        ),
    )
    train_parser.add_argument(
        "--pin-memory",
        action="store_true",
        help="CUDA-Pinned-Memory fuer schnellere CPU-zu-GPU-Batches aktivieren.",
    )
    train_parser.add_argument("--ram-limit-gb", type=float)
    train_parser.add_argument("--vram-fraction", type=float)
    train_parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Automatic Mixed Precision fuer Training deaktivieren.",
    )
    train_parser.add_argument(
        "--amp-dtype",
        default="auto",
        choices=list(AMP_DTYPE_CHOICES),
        help="Autocast-Dtype fuer AMP: auto, float16 oder bfloat16.",
    )
    train_parser.add_argument(
        "--cpu-offload-layers",
        type=int,
        default=1,
        help="Finale Transformer-Layer, die bei +cpu-Hybridmodi auf CPU liegen.",
    )
    train_parser.add_argument("--step-sleep-seconds", type=float, default=0.0)
    train_parser.add_argument("--max-steps-per-minute", type=float)
    train_parser.add_argument("--control-dir", default="control")
    train_parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Aktivierungen neu berechnen statt komplett im RAM/VRAM zu halten.",
    )
    train_parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Mehrere kleine Micro-Batches vor einem Optimizer-Schritt sammeln.",
    )
    train_parser.add_argument(
        "--gradient-accumulation-warmup-steps",
        type=int,
        default=0,
        help=(
            "Effektive Gradient Accumulation ueber so viele Optimizer-Updates "
            "von 1 bis --gradient-accumulation-steps ansteigen lassen."
        ),
    )
    train_parser.add_argument(
        "--compile-model",
        action="store_true",
        help=(
            "Optional torch.compile fuer stabile dense CPU/CUDA-Trainingslaeufe nutzen. "
            "Aion deaktiviert es automatisch fuer Sparse MoE, XPU und +cpu-Offload."
        ),
    )
    train_parser.add_argument("--dense", action="store_true", help="MoE deaktivieren.")
    train_parser.add_argument("--num-experts", type=int, default=4)
    train_parser.add_argument("--experts-per-token", type=int, default=2)
    train_parser.add_argument("--num-shared-experts", type=int, default=1)
    train_parser.add_argument("--moe-layer-frequency", type=int, default=1)
    train_parser.add_argument("--moe-aux-loss-weight", type=float, default=0.01)
    train_parser.add_argument("--moe-router-z-loss-weight", type=float, default=0.001)
    train_parser.add_argument("--expert-hidden-multiplier", type=float, default=4.0)
    train_parser.add_argument("--routed-expert-hidden-multiplier", type=float, default=1.0)
    train_parser.add_argument("--shared-expert-hidden-multiplier", type=float, default=4.0)
    train_parser.add_argument(
        "--lora-rank",
        type=int,
        default=0,
        help="LoRA-Adapter-Rang. 0 deaktiviert Adapter-Finetuning.",
    )
    train_parser.add_argument(
        "--lora-alpha",
        type=float,
        default=16.0,
        help="LoRA-Skalierungsfaktor alpha.",
    )
    train_parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.0,
        help="Dropout vor dem LoRA-Adapterpfad.",
    )
    train_parser.add_argument(
        "--lora-target-modules",
        default=",".join(DEFAULT_LORA_TARGET_MODULES),
        help=(
            "Kommagetrennte Modulnamen fuer LoRA, z.B. attn.qkv,attn.proj. "
            "all-linear waehlt alle Linear-Layer."
        ),
    )
    train_parser.add_argument(
        "--lora-no-rslora",
        action="store_true",
        help="Klassische LoRA-Skalierung alpha/r statt rsLoRA alpha/sqrt(r) nutzen.",
    )
    train_parser.add_argument(
        "--lora-train-bias",
        action="store_true",
        help="Bias-Parameter zusaetzlich zu LoRA-Adaptern trainierbar lassen.",
    )
    train_parser.add_argument(
        "--mtp-depth",
        type=int,
        default=1,
        help="Optionaler Multi-Token-Prediction-Horizont; 1 deaktiviert MTP.",
    )
    train_parser.add_argument(
        "--mtp-loss-weight",
        type=float,
        default=0.0,
        help="Gewicht des optionalen Multi-Token-Prediction-Zusatzverlusts.",
    )

    gen_parser = sub.add_parser("generate", help="Text aus einem Checkpoint generieren.")
    gen_parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    gen_parser.add_argument("--prompt", required=True)
    gen_parser.add_argument(
        "--device",
        default="auto",
        help=(
            "Device fuer Prompting, z.B. auto, cpu, cuda, cuda:0, xpu, xpu:0 "
            "oder mit +cpu fuer Hybrid-Offload."
        ),
    )
    gen_parser.add_argument(
        "--cpu-offload-layers",
        type=int,
        default=1,
        help="Finale Transformer-Layer, die bei +cpu-Hybridmodi auf CPU liegen.",
    )
    gen_parser.add_argument("--max-new-tokens", type=int, default=80)
    gen_parser.add_argument(
        "--decoding-strategy",
        default="auto",
        choices=list(DECODING_STRATEGIES),
        help="Decoding: auto, greedy, sample oder beam.",
    )
    gen_parser.add_argument(
        "--num-beams",
        type=int,
        default=1,
        help="Anzahl Beams fuer --decoding-strategy beam. 1 deaktiviert Beam Search.",
    )
    gen_parser.add_argument("--temperature", type=float)
    gen_parser.add_argument("--top-k", type=int, default=40)
    gen_parser.add_argument("--top-p", type=float)
    gen_parser.add_argument("--context-file", action="append", default=[])
    gen_parser.add_argument("--grounding-max-chars", type=int, default=16_000)
    gen_parser.add_argument(
        "--few-shot-file",
        help="JSONL mit geordneten prompt/completion-Demonstrationen fuer In-Context-Lernen.",
    )
    gen_parser.add_argument(
        "--few-shot-max-examples",
        type=int,
        default=0,
        help="Hoechstens so viele Few-Shot-Beispiele nutzen. 0 bedeutet alle Zeilen.",
    )
    gen_parser.add_argument(
        "--strict-grounding",
        action="store_true",
        help="Antworten nur aus Kontext ableiten, sonst 'Ich weiss es nicht' verlangen.",
    )
    gen_parser.add_argument(
        "--json-output",
        action="store_true",
        help="Antwort als kompaktes JSON-Objekt mit answer/confidence/unknown ausgeben.",
    )
    gen_parser.add_argument(
        "--reasoning-mode",
        action="store_true",
        help="DeepSeek-R1-nahe Prompting-Defaults nutzen.",
    )
    gen_parser.add_argument(
        "--force-think-prefix",
        action="store_true",
        help="Prompt vor der Generierung mit <think> beginnen lassen.",
    )
    gen_parser.add_argument(
        "--backend",
        default="torch",
        choices=["torch", "openvino"],
        help="Inference-Backend: torch oder openvino.",
    )
    gen_parser.add_argument(
        "--openvino-device",
        default="AUTO",
        help="OpenVINO-Zielgeraet fuer --backend openvino, z.B. AUTO, CPU, GPU oder NPU.",
    )
    gen_parser.add_argument(
        "--openvino-model",
        help="Optionaler Pfad zu einem vorhandenen oder zu schreibenden OpenVINO-IR .xml.",
    )

    serve_parser = sub.add_parser(
        "serve-openai",
        help="Lokalen OpenAI-kompatiblen HTTP-Server fuer Aion-Inference starten.",
    )
    serve_parser.add_argument(
        "--checkpoint",
        help=(
            f"Checkpoint-Pfad. Ohne Wert: {AION_OPENAI_CHECKPOINT_ENV} oder checkpoints/latest.pt."
        ),
    )
    serve_parser.add_argument(
        "--model-name",
        help=f"Server-Modellname. Ohne Wert: {AION_OPENAI_MODEL_NAME_ENV} oder aion-local.",
    )
    serve_parser.add_argument(
        "--host",
        help=f"Bind-Host. Ohne Wert: {AION_OPENAI_HOST_ENV} oder 127.0.0.1.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        help=f"Bind-Port. Ohne Wert: {AION_OPENAI_PORT_ENV} oder 8000.",
    )
    serve_parser.add_argument(
        "--device",
        help=(
            "Device fuer Inference, z.B. auto, cpu, cuda:0 oder xpu:0. "
            f"Ohne Wert: {AION_OPENAI_DEVICE_ENV} oder auto."
        ),
    )
    serve_parser.add_argument(
        "--cpu-offload-layers",
        type=int,
        help=(
            "Finale Transformer-Layer, die bei +cpu-Hybridmodi auf CPU liegen. "
            f"Ohne Wert: {AION_OPENAI_CPU_OFFLOAD_LAYERS_ENV} oder 1."
        ),
    )
    serve_parser.add_argument(
        "--backend",
        choices=["torch", "openvino"],
        help=f"Inference-Backend fuer Requests. Ohne Wert: {AION_OPENAI_BACKEND_ENV} oder torch.",
    )
    serve_parser.add_argument(
        "--openvino-device",
        help=(
            "OpenVINO-Zielgeraet fuer --backend openvino, z.B. AUTO, CPU, GPU oder NPU. "
            f"Ohne Wert: {AION_OPENAI_OPENVINO_DEVICE_ENV} oder AUTO."
        ),
    )
    serve_parser.add_argument(
        "--openvino-model",
        help=(
            "Optionaler Pfad zu einem vorhandenen oder zu schreibenden OpenVINO-IR .xml. "
            f"Ohne Wert: {AION_OPENAI_OPENVINO_MODEL_ENV}."
        ),
    )
    serve_parser.add_argument(
        "--api-key",
        help=(
            f"Optionaler Bearer-Token fuer /v1/* Requests. Ohne Wert: {AION_OPENAI_API_KEY_ENV}."
        ),
    )
    serve_parser.add_argument(
        "--max-request-bytes",
        type=int,
        help=(
            "Maximale Groesse eines JSON-Requests. "
            f"Ohne Wert: {AION_OPENAI_MAX_REQUEST_BYTES_ENV} oder 1048576."
        ),
    )

    secret_parser = sub.add_parser(
        "generate-api-key",
        help="Sicheren API-Key fuer serve-openai erzeugen.",
    )
    secret_parser.add_argument(
        "--bytes",
        dest="random_bytes",
        type=int,
        default=DEFAULT_SECRET_BYTES,
        help=(
            "Zufallsbytes fuer den URL-sicheren Key. "
            f"Aion erzwingt mindestens {DEFAULT_SECRET_BYTES} Bytes."
        ),
    )

    ov_export_parser = sub.add_parser(
        "export-openvino",
        help="Checkpoint als OpenVINO IR fuer Inference exportieren.",
    )
    ov_export_parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    ov_export_parser.add_argument("--output")
    ov_export_parser.add_argument("--force", action="store_true")

    prep_parser = sub.add_parser(
        "prepare-sources",
        help="Quellen bereinigen und Trainingskorpus bauen.",
    )
    prep_parser.add_argument("--input", action="append", required=True)
    prep_parser.add_argument("--output", default="data/prepared_corpus.txt")
    prep_parser.add_argument("--min-clean-chars", type=int, default=500)
    prep_parser.add_argument("--min-quality-score", type=float, default=0.25)
    prep_parser.add_argument("--max-files", type=int)
    prep_parser.add_argument("--report-output")
    prep_parser.add_argument(
        "--fim-rate",
        type=float,
        default=0.0,
        help="Anteil akzeptierter Codequellen, fuer die ein FIM-Beispiel ergaenzt wird.",
    )
    prep_parser.add_argument(
        "--extensions",
        default=",".join(sorted(DEFAULT_EXTENSIONS)),
        help="Kommagetrennte Liste erlaubter Dateiendungen.",
    )

    hf_parser = sub.add_parser(
        "download-hf-dataset",
        help="Hugging-Face-Dataset als UTF-8-Textdatei exportieren.",
    )
    hf_parser.add_argument("dataset")
    hf_parser.add_argument("--output", required=True)
    hf_parser.add_argument("--split", default="train")
    hf_parser.add_argument("--config")
    hf_parser.add_argument("--data-files")
    hf_parser.add_argument("--data-dir")
    hf_parser.add_argument("--revision")
    hf_parser.add_argument("--field")
    hf_parser.add_argument("--text-columns", default="")
    hf_parser.add_argument("--max-rows", type=int)
    hf_parser.add_argument("--skip-rows", type=int, default=0)
    hf_parser.add_argument("--shuffle-buffer", type=int)
    hf_parser.add_argument("--shuffle-seed", type=int)
    hf_parser.add_argument("--streaming", action="store_true")
    hf_parser.add_argument("--token")
    hf_parser.add_argument("--token-env", default="HF_TOKEN")

    grpo_parser = sub.add_parser(
        "score-grpo-rewards",
        help="GRPO-Reward-Funktionen auf JSONL-Prompt/Completion-Beispiele anwenden.",
    )
    grpo_parser.add_argument("--input", required=True, help="JSONL mit prompt/completion.")
    grpo_parser.add_argument("--output", required=True, help="JSON-Report-Ausgabe.")
    grpo_parser.add_argument(
        "--reward",
        action="append",
        choices=list(GRPO_REWARD_NAMES),
        default=[],
        help="Reward-Funktion. Mehrfach nutzbar; Default ist think-answer-format.",
    )
    grpo_parser.add_argument(
        "--reward-weights",
        help="Kommagetrennte Gewichte passend zur Reihenfolge der --reward-Werte.",
    )
    grpo_parser.add_argument(
        "--num-generations",
        type=int,
        default=1,
        help="Anzahl Completion-Kandidaten pro Prompt fuer gruppenrelative Advantages.",
    )
    grpo_parser.add_argument(
        "--scale-rewards",
        choices=list(GRPO_SCALE_REWARDS),
        default="group",
        help="group normalisiert pro Prompt-Gruppe; none zentriert nur.",
    )
    grpo_parser.add_argument("--max-rows", type=int, help="Optionale maximale JSONL-Zeilenzahl.")

    eval_report_parser = sub.add_parser(
        "eval-report",
        help="Trainer-Metriken als reproduzierbaren Evaluation-/Model-Card-Report sammeln.",
    )
    eval_report_parser.add_argument("--checkpoint-dir", default="checkpoints")
    eval_report_parser.add_argument("--output", help="JSON-Ausgabe; Default im Checkpoint-Ordner.")
    eval_report_parser.add_argument(
        "--markdown-output",
        help="Markdown-Ausgabe; Default im Checkpoint-Ordner.",
    )
    eval_report_parser.add_argument("--task", default="language-modeling")
    eval_report_parser.add_argument(
        "--training-stage",
        help=(
            "Optionale LLM-Lifecycle-Stufe fuer den Report, z.B. pretraining, "
            "classification-finetuning, instruction-finetuning oder "
            "preference-or-rl-finetuning. Ohne Wert wird sie aus --task abgeleitet."
        ),
    )
    eval_report_parser.add_argument("--dataset")
    eval_report_parser.add_argument("--checkpoint")
    eval_report_parser.add_argument(
        "--benchmark-task",
        action="append",
        default=[],
        help=(
            "Harness-artige Benchmark-Task(s) fuer den Report. Mehrfach nutzbar "
            "oder kommagetrennt; Wildcards wie lambada_openai_mt_* bleiben erlaubt."
        ),
    )
    eval_report_parser.add_argument(
        "--num-fewshot",
        type=int,
        help="Few-Shot-Beispiele pro Benchmark-Task dokumentieren.",
    )
    eval_report_parser.add_argument(
        "--limit",
        type=int,
        help="Maximale Anzahl Benchmark-Beispiele fuer einen schnellen Prueflauf.",
    )
    eval_report_parser.add_argument(
        "--log-samples",
        action="store_true",
        help="Modellantworten/Samples fuer spaetere Fehleranalyse loggen.",
    )
    eval_report_parser.add_argument(
        "--sample-log",
        help="Geplanter Pfad fuer Sample-Logs; braucht --log-samples.",
    )
    eval_report_parser.add_argument(
        "--cache-dir",
        help="Geplanter Cache-Ordner fuer wiederaufnehmbare Benchmark-Laeufe.",
    )
    eval_report_parser.add_argument(
        "--check-integrity",
        action="store_true",
        help="Integritaetscheck fuer Benchmark-Daten im Report vormerken.",
    )
    eval_report_parser.add_argument(
        "--responses-per-prompt",
        type=int,
        help="Geplante Anzahl generierter Antworten pro Benchmark-Prompt.",
    )
    eval_report_parser.add_argument(
        "--benchmark-temperature",
        type=float,
        help="Geplante Sampling-Temperatur fuer Benchmark-Generierung.",
    )
    eval_report_parser.add_argument(
        "--benchmark-top-p",
        type=float,
        help="Geplantes nucleus/top-p fuer Benchmark-Generierung.",
    )
    eval_report_parser.add_argument(
        "--benchmark-max-new-tokens",
        type=int,
        help="Geplante maximale Antwortlaenge pro Benchmark-Prompt.",
    )
    eval_report_parser.add_argument(
        "--benchmark-use-chat-template",
        action="store_true",
        help="Chat-Template-Nutzung fuer Benchmark-Generierung im Report vormerken.",
    )
    eval_report_parser.add_argument(
        "--benchmark-parallelism",
        default="single",
        choices=["single", "data", "tensor"],
        help="Geplanter Benchmark-Parallelismus: single, data oder tensor.",
    )
    eval_report_parser.add_argument(
        "--open-r1-reasoning-defaults",
        action="store_true",
        help=(
            "Open-R1-nahe Reasoning-Eval-Defaults vormerken: temperature=0.6, "
            "top_p=0.95, max_new_tokens=32768, Chat-Template und bekannte "
            "Antwortzahlen pro Task."
        ),
    )

    mlflow_parser = sub.add_parser(
        "mlflow-export",
        help="Aion-Checkpoint-Ordner als MLflow-nahe Run-Dateien exportieren.",
    )
    mlflow_parser.add_argument("--checkpoint-dir", required=True)
    mlflow_parser.add_argument("--experiment-name", default="aion-local-ai")
    mlflow_parser.add_argument("--run-name")
    mlflow_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    mlflow_parser.add_argument("--markdown-output", help="Optionaler Markdown-Ausgabepfad.")

    dvc_parser = sub.add_parser(
        "dvc-export",
        help="Aion-Checkpoint-Ordner als DVC-nahe Stage-Dateien exportieren.",
    )
    dvc_parser.add_argument("--checkpoint-dir", required=True)
    dvc_parser.add_argument("--data", help="Trainingsdatenpfad als DVC dependency.")
    dvc_parser.add_argument("--stage-name", default="train")
    dvc_parser.add_argument(
        "--cmd",
        dest="stage_command",
        help="Optionaler DVC stage cmd statt automatisch erzeugtem aion train.",
    )
    dvc_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    dvc_parser.add_argument("--markdown-output", help="Optionaler Markdown-Ausgabepfad.")

    docker_plan_parser = sub.add_parser(
        "docker-plan",
        help="Docker-Python-Workflow-Plan fuer Aion als JSON/Markdown exportieren.",
    )
    docker_plan_parser.add_argument("--project-name", default="aion-local-ai")
    docker_plan_parser.add_argument("--image-name")
    docker_plan_parser.add_argument("--output-dir", default="reports/docker")
    docker_plan_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    docker_plan_parser.add_argument("--markdown-output", help="Optionaler Markdown-Ausgabepfad.")

    docker_scaffold_parser = sub.add_parser(
        "docker-scaffold",
        help="Quellenbasiertes Dockerfile und .dockerignore fuer Aion erzeugen.",
    )
    docker_scaffold_parser.add_argument("--project-name", default="aion-local-ai")
    docker_scaffold_parser.add_argument("--base-image", default="python:3.14-slim")
    docker_scaffold_parser.add_argument("--workdir", default="/app")
    docker_scaffold_parser.add_argument("--port", type=int, default=8000)
    docker_scaffold_parser.add_argument("--app-user", default="aion")
    docker_scaffold_parser.add_argument("--app-uid", type=int, default=10001)
    docker_scaffold_parser.add_argument("--app-gid", type=int)
    docker_scaffold_parser.add_argument(
        "--entrypoint",
        nargs="+",
        default=("python", "-m", "aion.cli"),
        help="Exec-Form ENTRYPOINT als Argumentliste.",
    )
    docker_scaffold_parser.add_argument(
        "--cmd",
        nargs="+",
        default=("doctor",),
        help="Exec-Form CMD-Defaults als Argumentliste.",
    )
    docker_scaffold_parser.add_argument(
        "--no-healthcheck",
        action="store_true",
        help="HEALTHCHECK aus dem Dockerfile-Scaffold entfernen.",
    )
    docker_scaffold_parser.add_argument("--output-dir", default=".")
    docker_scaffold_parser.add_argument("--dockerfile-output", help="Optionaler Dockerfile-Pfad.")
    docker_scaffold_parser.add_argument(
        "--dockerignore-output",
        help="Optionaler .dockerignore-Pfad.",
    )
    docker_scaffold_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Vorhandene Zieldateien bewusst ueberschreiben.",
    )

    python_devguide_parser = sub.add_parser(
        "python-devguide-report",
        help="Python-Developer-Guide-Workflow fuer Aion als JSON/Markdown exportieren.",
    )
    python_devguide_parser.add_argument("--output-dir", default="reports/python-devguide")
    python_devguide_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    python_devguide_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    ai_principles_parser = sub.add_parser(
        "ai-principles-report",
        help="Google-AI-Principles-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    ai_principles_parser.add_argument("--output-dir", default="reports/ai-principles")
    ai_principles_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    ai_principles_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    microsoft_responsible_ai_parser = sub.add_parser(
        "microsoft-responsible-ai-report",
        help="Microsoft-Responsible-AI-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    microsoft_responsible_ai_parser.add_argument(
        "--output-dir",
        default="reports/microsoft-responsible-ai",
    )
    microsoft_responsible_ai_parser.add_argument(
        "--output",
        help="Optionaler JSON-Ausgabepfad.",
    )
    microsoft_responsible_ai_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    meta_llama_parser = sub.add_parser(
        "meta-llama-report",
        help="Meta-Llama-Oekosystem-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    meta_llama_parser.add_argument("--output-dir", default="reports/meta-llama")
    meta_llama_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    meta_llama_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    deepspeed_parser = sub.add_parser(
        "deepspeed-report",
        help="DeepSpeed-Skalierungs-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    deepspeed_parser.add_argument("--output-dir", default="reports/deepspeed")
    deepspeed_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    deepspeed_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    onnxruntime_parser = sub.add_parser(
        "onnxruntime-report",
        help="ONNX-Runtime-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    onnxruntime_parser.add_argument("--output-dir", default="reports/onnxruntime")
    onnxruntime_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    onnxruntime_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    semantic_kernel_parser = sub.add_parser(
        "semantic-kernel-report",
        help="Semantic-Kernel-Agenten-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    semantic_kernel_parser.add_argument("--output-dir", default="reports/semantic-kernel")
    semantic_kernel_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    semantic_kernel_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    jax_parser = sub.add_parser(
        "jax-report",
        help="JAX-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    jax_parser.add_argument("--output-dir", default="reports/jax")
    jax_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    jax_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    flax_parser = sub.add_parser(
        "flax-report",
        help="Flax-NNX-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    flax_parser.add_argument("--output-dir", default="reports/flax")
    flax_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    flax_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    maxtext_parser = sub.add_parser(
        "maxtext-report",
        help="MaxText-Skalierungs-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    maxtext_parser.add_argument("--output-dir", default="reports/maxtext")
    maxtext_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    maxtext_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    t5x_parser = sub.add_parser(
        "t5x-report",
        help="T5X/SeqIO-Readiness fuer Aion als JSON/Markdown exportieren.",
    )
    t5x_parser.add_argument("--output-dir", default="reports/t5x")
    t5x_parser.add_argument("--output", help="Optionaler JSON-Ausgabepfad.")
    t5x_parser.add_argument(
        "--markdown-output",
        help="Optionaler Markdown-Ausgabepfad.",
    )

    ppl_parser = sub.add_parser(
        "perplexity",
        help="Checkpoint-Perplexity auf einer UTF-8-Textdatei messen.",
    )
    ppl_parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    ppl_parser.add_argument("--data", required=True)
    ppl_parser.add_argument(
        "--device",
        default="auto",
        help="Device fuer Evaluation, z.B. auto, cpu, cuda:0, xpu:0 oder +cpu.",
    )
    ppl_parser.add_argument(
        "--cpu-offload-layers",
        type=int,
        default=1,
        help="Finale Transformer-Layer, die bei +cpu-Hybridmodi auf CPU liegen.",
    )
    ppl_parser.add_argument("--batch-size", type=int, default=8)
    ppl_parser.add_argument(
        "--context-length",
        type=int,
        help="Optionale kuerzere Eval-Kontextlaenge. Groesser als Checkpoint ist ungueltig.",
    )
    ppl_parser.add_argument(
        "--data-stride",
        type=int,
        default=0,
        help="Token-Abstand zwischen Eval-Fenstern. 0 = Kontextlaenge.",
    )
    ppl_parser.add_argument(
        "--max-batches",
        type=int,
        default=100,
        help="Maximale Anzahl Eval-Batches fuer schnelle Stichproben.",
    )
    ppl_parser.add_argument("--data-start-char", type=int, default=0)
    ppl_parser.add_argument("--data-max-chars", type=int)
    ppl_parser.add_argument("--no-amp", action="store_true")
    ppl_parser.add_argument(
        "--amp-dtype",
        default="auto",
        choices=list(AMP_DTYPE_CHOICES),
        help="Autocast-Dtype fuer AMP: auto, float16 oder bfloat16.",
    )
    ppl_parser.add_argument(
        "--output",
        help="Optionaler JSON-Reportpfad fuer die Perplexity-Messung.",
    )

    tokenizer_parser = sub.add_parser(
        "train-tokenizer",
        help="Aion-Standard-ByteLevel-BPE-Tokenizer aus lokalen UTF-8-Textdateien trainieren.",
    )
    tokenizer_parser.add_argument("--input", action="append", required=True)
    tokenizer_parser.add_argument("--output", default=str(STANDARD_TOKENIZER_PATH))
    tokenizer_parser.add_argument("--vocab-size", type=int, default=32_000)
    tokenizer_parser.add_argument("--min-frequency", type=int, default=2)
    tokenizer_parser.add_argument("--max-token-length", type=int, default=64)
    tokenizer_parser.add_argument(
        "--limit-alphabet",
        type=int,
        default=0,
        help=(
            "Maximale Alphabetgroesse fuer BpeTrainer. 0 bedeutet unbegrenzt; "
            "bei ByteLevel-BPE muss ein gesetzter Wert mindestens 256 sein."
        ),
    )
    tokenizer_parser.add_argument(
        "--no-tokenizer-progress",
        action="store_true",
        help="HF-Tokenizer-Fortschrittsbalken beim Training unterdruecken.",
    )

    tokenizer_inspection_parser = sub.add_parser(
        "inspect-tokenizer",
        help="Aion-Tokenizer direkt auf rohen UTF-8-Textproben pruefen.",
    )
    tokenizer_inspection_parser.add_argument("--tokenizer", default=str(STANDARD_TOKENIZER_PATH))
    tokenizer_inspection_parser.add_argument("--input", action="append", required=True)
    tokenizer_inspection_parser.add_argument(
        "--max-chars-per-file",
        type=int,
        default=DEFAULT_TOKENIZER_INSPECTION_CHARS,
        help=(
            "Hoechstens so viele rohe Zeichen pro Datei pruefen. "
            "Der Standard begrenzt die RAM-Nutzung der Analyse."
        ),
    )
    tokenizer_inspection_parser.add_argument(
        "--rare-segment-limit",
        type=int,
        default=DEFAULT_RARE_SEGMENT_LIMIT,
        help=(
            "So viele stark fragmentierte Wort-/Textsegmente im Report behalten. "
            "0 deaktiviert die seltene-Woerter-Subword-Diagnose."
        ),
    )
    tokenizer_inspection_parser.add_argument(
        "--rare-segment-max-chars",
        type=int,
        default=DEFAULT_RARE_SEGMENT_MAX_CHARS,
        help="Textlaenge je gemeldetem fragmentiertem Segment begrenzen.",
    )
    tokenizer_inspection_parser.add_argument(
        "--output",
        help="Optionaler JSON-Reportpfad fuer die Tokenizer-Pruefung.",
    )

    url_parser = sub.add_parser(
        "download-url",
        help="Webquelle in eine lokale Datei herunterladen.",
    )
    url_parser.add_argument("url")
    url_parser.add_argument("--output", required=True)
    url_parser.add_argument("--bearer-token")
    url_parser.add_argument("--bearer-token-env")
    url_parser.add_argument("--timeout-seconds", type=int, default=120)

    commit_message_parser = sub.add_parser(
        "check-commit-message",
        help="Git-Commit-Message gegen Conventional Commits pruefen.",
    )
    commit_message_parser.add_argument(
        "message_file",
        help="Pfad zur Commit-Message-Datei, wie sie Git an commit-msg Hooks uebergibt.",
    )

    sub.add_parser("gui", help="GPU-bewusste GUI starten.")

    control_parser = sub.add_parser("control", help="Training pausieren, fortsetzen oder stoppen.")
    control_parser.add_argument(
        "action",
        choices=["pause", "resume", "stop", "clear-stop", "status"],
    )
    control_parser.add_argument("--control-dir", default="control")
    return parser


def print_doctor_report() -> None:
    info = get_hardware_info("auto")
    print(f"Torch: {info.torch_version}")
    print(f"CUDA verfuegbar: {info.cuda_available}")
    print(f"XPU verfuegbar: {info.xpu_available}")
    print(f"CUDA Version: {info.cuda_version}")
    print(f"Geraet: {info.device_name}")
    print(f"Auswahl: {info.selected_device}")
    print(format_package_runtime_summary())
    print(format_changelog_summary())
    print(format_model_config_schema_summary())
    print(format_hydra_config_summary())
    print(format_omegaconf_config_summary())
    print(format_typer_runtime_summary())
    print(format_rich_runtime_summary())
    print(format_pip_install_summary())
    print(format_pip_audit_summary())
    print(format_sphinx_docs_summary())
    print(format_mkdocs_site_summary())
    print(format_mlflow_runtime_summary())
    print(format_dvc_runtime_summary())
    print(format_docker_runtime_summary())
    print(format_python_devguide_summary())
    print(format_ai_principles_summary())
    print(format_microsoft_responsible_ai_summary())
    print(format_meta_llama_summary())
    print(format_deepspeed_runtime_summary())
    print(format_onnxruntime_summary())
    print(format_semantic_kernel_summary())
    print(format_jax_runtime_summary())
    print(format_flax_runtime_summary())
    print(format_maxtext_runtime_summary())
    print(format_t5x_runtime_summary())
    print(format_uv_runtime_summary())
    print(format_twelve_factor_config_summary())
    print(format_git_repository_summary())
    print(pytorch_runtime_summary("auto"))
    print(openvino_runtime_summary())
    print(accelerate_runtime_summary())
    print(bitsandbytes_runtime_summary())
    print(system_hardware_summary())
    print(nvidia_smi_summary())


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    original_stdout = sys.stdout
    activity_log = ActivityLogger("cli")
    configure_activity_logging(activity_log)
    LOGGER.info("CLI activity logging configured")
    activity_log.record("cli_started", arguments=redact_command_arguments(sys.argv[1:]))
    sys.stdout = ActivityTextStream(sys.stdout, activity_log, "stdout")
    sys.stderr = ActivityTextStream(sys.stderr, activity_log, "stderr")
    atexit.register(activity_log.record, "cli_finished")
    args = build_parser().parse_args()
    activity_log.record(
        "cli_command_selected",
        command=args.command,
        arguments=redact_command_arguments(sys.argv[1:]),
    )
    LOGGER.info("CLI command selected: %s", args.command)
    if args.command == "generate-api-key":
        try:
            secret = generate_urlsafe_secret(args.random_bytes)
        except ValueError as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        activity_log.record(
            "api_key_generated",
            random_bytes=secret.random_bytes,
            estimated_bits=secret.estimated_bits,
            environment_variable=AION_OPENAI_API_KEY_ENV,
        )
        print(
            format_generated_secret(secret, env_name=AION_OPENAI_API_KEY_ENV),
            file=original_stdout,
        )
        return

    if args.command == "doctor":
        print_doctor_report()
        return

    if args.command == "compose-model-config":
        try:
            override_groups = (
                expand_hydra_multirun_overrides(tuple(args.override))
                if args.multirun
                else (tuple(args.override),)
            )
            composed = [
                asdict(
                    compose_model_config_with_omegaconf(
                        config_path=Path(args.config) if args.config else None,
                        overrides=override_group,
                    )
                )
                for override_group in override_groups
            ]
        except ValueError as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        payload: dict[str, object] | list[dict[str, object]]
        payload = composed if args.multirun else composed[0]
        text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8")
            print(f"ModelConfig geschrieben: {output}")
            return
        print(text, end="")
        return

    if args.command == "train":
        try:
            config = make_train_config(
                data=args.data,
                tokenizer_path=args.tokenizer,
                data_start_char=args.data_start_char,
                data_max_chars=args.data_max_chars,
                data_stride=args.data_stride,
                device=args.device,
                steps=args.steps,
                batch_size=args.batch_size,
                context_length=args.context_length,
                position_encoding=args.position_encoding,
                rope_theta=args.rope_theta,
                feed_forward_variant=args.feed_forward_variant,
                checkpoint_dir=args.checkpoint_dir,
                resume=args.resume,
                save_every=args.save_every,
                log_every=args.log_every,
                cpu_threads=args.cpu_threads,
                num_workers=args.num_workers,
                data_seed=args.data_seed,
                pin_memory=args.pin_memory,
                ram_limit_gb=args.ram_limit_gb,
                vram_fraction=args.vram_fraction,
                cpu_offload_layers=args.cpu_offload_layers,
                step_sleep_seconds=args.step_sleep_seconds,
                max_steps_per_minute=args.max_steps_per_minute,
                control_dir=args.control_dir,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                gradient_accumulation_warmup_steps=args.gradient_accumulation_warmup_steps,
                use_moe=not args.dense,
                num_experts=args.num_experts,
                experts_per_token=args.experts_per_token,
                num_shared_experts=args.num_shared_experts,
                moe_layer_frequency=args.moe_layer_frequency,
                moe_aux_loss_weight=args.moe_aux_loss_weight,
                moe_router_z_loss_weight=args.moe_router_z_loss_weight,
                expert_hidden_multiplier=args.expert_hidden_multiplier,
                routed_expert_hidden_multiplier=args.routed_expert_hidden_multiplier,
                shared_expert_hidden_multiplier=args.shared_expert_hidden_multiplier,
                lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                lora_target_modules=args.lora_target_modules,
                lora_use_rslora=not args.lora_no_rslora,
                lora_train_bias=args.lora_train_bias,
                gradient_checkpointing=args.gradient_checkpointing,
                mtp_depth=args.mtp_depth,
                mtp_loss_weight=args.mtp_loss_weight,
                learning_rate=args.learning_rate,
                min_learning_rate=args.min_learning_rate,
                lr_schedule=args.lr_schedule,
                lr_warmup_steps=args.lr_warmup_steps,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                optimizer=args.optimizer,
                amp=not args.no_amp,
                amp_dtype=args.amp_dtype,
                compile_model=args.compile_model,
                eval_data=args.eval_data,
                eval_every=args.eval_every,
                eval_batches=args.eval_batches,
                profile_steps=args.profile_steps,
                profile_warmup_steps=args.profile_warmup_steps,
                profile_output_dir=args.profile_output_dir,
                profile_memory=not args.no_profile_memory,
                profile_with_stack=args.profile_with_stack,
                profile_row_limit=args.profile_row_limit,
                tensorboard=args.tensorboard,
                tensorboard_log_dir=args.tensorboard_log_dir,
            )
            checkpoint = train(config)
        except (RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Checkpoint gespeichert: {checkpoint}")
        return

    if args.command == "generate":
        try:
            text = generate_text(
                Path(args.checkpoint),
                args.prompt,
                device_choice=args.device,
                cpu_offload_layers=args.cpu_offload_layers,
                max_new_tokens=args.max_new_tokens,
                decoding_strategy=args.decoding_strategy,
                num_beams=args.num_beams,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                reasoning_mode=args.reasoning_mode,
                force_think_prefix=args.force_think_prefix,
                context_files=[Path(item) for item in args.context_file],
                grounding_max_chars=args.grounding_max_chars,
                few_shot_file=Path(args.few_shot_file) if args.few_shot_file else None,
                few_shot_max_examples=args.few_shot_max_examples,
                strict_grounding=args.strict_grounding,
                json_output=args.json_output,
                inference_backend=args.backend,
                openvino_device=args.openvino_device,
                openvino_model_path=Path(args.openvino_model) if args.openvino_model else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(text)
        return

    if args.command == "serve-openai":
        try:
            checkpoint_path_text = env_text(
                AION_OPENAI_CHECKPOINT_ENV,
                args.checkpoint,
                "checkpoints/latest.pt",
            )
            model_name = env_text(
                AION_OPENAI_MODEL_NAME_ENV,
                args.model_name,
                "aion-local",
            )
            host = env_text(AION_OPENAI_HOST_ENV, args.host, "127.0.0.1")
            port = env_int(AION_OPENAI_PORT_ENV, args.port, 8000, minimum=1, maximum=65_535)
            device_choice = env_text(AION_OPENAI_DEVICE_ENV, args.device, "auto")
            cpu_offload_layers = env_int(
                AION_OPENAI_CPU_OFFLOAD_LAYERS_ENV,
                args.cpu_offload_layers,
                1,
                minimum=0,
            )
            backend = env_choice(
                AION_OPENAI_BACKEND_ENV,
                args.backend,
                "torch",
                choices=["torch", "openvino"],
            )
            openvino_device = env_text(
                AION_OPENAI_OPENVINO_DEVICE_ENV,
                args.openvino_device,
                "AUTO",
            )
            openvino_model = env_optional_text(
                AION_OPENAI_OPENVINO_MODEL_ENV,
                args.openvino_model,
            )
            api_key = env_optional_text(AION_OPENAI_API_KEY_ENV, args.api_key)
            max_request_bytes = env_int(
                AION_OPENAI_MAX_REQUEST_BYTES_ENV,
                args.max_request_bytes,
                1_048_576,
                minimum=1,
            )
            serve_openai_compatible(
                OpenAIServingConfig(
                    checkpoint=Path(checkpoint_path_text),
                    model_name=model_name,
                    device_choice=device_choice,
                    cpu_offload_layers=cpu_offload_layers,
                    inference_backend=backend,
                    openvino_device=openvino_device,
                    openvino_model_path=Path(openvino_model) if openvino_model else None,
                    api_key=api_key,
                    max_request_bytes=max_request_bytes,
                ),
                host=host,
                port=port,
            )
        except (EnvironmentConfigError, OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        return

    if args.command == "export-openvino":
        try:
            artifact = export_checkpoint_to_openvino(
                Path(args.checkpoint),
                Path(args.output) if args.output else None,
                force=args.force,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        action = "exportiert" if artifact.exported else "bereits aktuell"
        print(f"OpenVINO IR {action}: {artifact.xml_path}")
        return

    if args.command == "prepare-sources":
        extensions = {
            cleaned if (cleaned := ext.strip()).startswith(".") else f".{cleaned}"
            for ext in args.extensions.split(",")
            if ext.strip()
        }
        report = prepare_training_sources(
            [Path(item) for item in args.input],
            Path(args.output),
            min_clean_chars=args.min_clean_chars,
            min_quality_score=args.min_quality_score,
            max_files=args.max_files,
            extensions=extensions,
            fim_rate=args.fim_rate,
        )
        print(f"Output: {report.output_path}")
        print(f"Akzeptiert: {report.accepted_files}")
        print(f"Verworfen: {report.rejected_files}")
        print(f"Geschrieben: {report.written_chars} Bytes")
        print(f"FIM-Beispiele: {report.fim_examples}")
        for item in report.reports[:30]:
            status = "OK" if item.accepted else "SKIP"
            fairness = ""
            if item.fairness_signal_count:
                terms = ", ".join(item.fairness_terms[:6])
                fairness = f" fairness={item.fairness_signal_count} [{terms}]"
            print(
                f"{status} type={item.source_kind} lang={item.language} "
                f"score={item.quality_score:.2f} "
                f"code={item.code_signal_count:>3} fim={item.fim_chars:>5} "
                f"chars={item.clean_chars:>8}"
                f"{fairness} {item.path} - {item.reason}"
            )
        if len(report.reports) > 30:
            print(f"... {len(report.reports) - 30} weitere Quellen")
        if args.report_output:
            write_preparation_report(report, Path(args.report_output))
            print(f"Report: {args.report_output}")
        return

    if args.command == "download-hf-dataset":
        columns = [item.strip() for item in args.text_columns.split(",") if item.strip()]
        try:
            hf_report = download_huggingface_dataset(
                args.dataset,
                Path(args.output),
                split=args.split,
                config_name=args.config,
                data_files=args.data_files,
                data_dir=args.data_dir,
                revision=args.revision,
                json_field=args.field,
                text_columns=columns,
                max_rows=args.max_rows,
                skip_rows=args.skip_rows,
                shuffle_buffer=args.shuffle_buffer,
                shuffle_seed=args.shuffle_seed,
                token=args.token,
                token_env=args.token_env,
                streaming=args.streaming,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Output: {hf_report.output_path}")
        print(f"Quelle: {hf_report.source}")
        print(f"Geschriebene Beispiele: {hf_report.written_items}")
        print(f"Geschrieben: {hf_report.written_chars} Bytes")
        return

    if args.command == "score-grpo-rewards":
        reward_names = tuple(args.reward or ["think-answer-format"])
        try:
            reward_weights = parse_reward_weights(args.reward_weights, reward_names)
            examples = load_grpo_jsonl_examples(Path(args.input), max_rows=args.max_rows)
            grpo_report = build_grpo_reward_report(
                examples,
                reward_names=reward_names,
                reward_weights=reward_weights,
                num_generations=args.num_generations,
                scale_rewards=args.scale_rewards,
            )
            write_grpo_reward_report(grpo_report, Path(args.output))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"GRPO Reward Report: {args.output}")
        print(f"Beispiele: {grpo_report.metrics['examples']}")
        print(f"Gruppen: {grpo_report.metrics['groups']}")
        print(f"Reward mean: {grpo_report.metrics['reward_mean']:.4f}")
        print(f"Advantage std: {grpo_report.metrics['advantage_std']:.4f}")
        return

    if args.command == "eval-report":
        checkpoint_dir = Path(args.checkpoint_dir)
        try:
            eval_report = build_evaluation_report(
                checkpoint_dir,
                task=args.task,
                training_stage=args.training_stage,
                dataset=args.dataset,
                checkpoint=Path(args.checkpoint) if args.checkpoint else None,
                benchmark_tasks=args.benchmark_task,
                num_fewshot=args.num_fewshot,
                limit=args.limit,
                log_samples=args.log_samples,
                sample_log_path=Path(args.sample_log) if args.sample_log else None,
                cache_dir=Path(args.cache_dir) if args.cache_dir else None,
                check_integrity=args.check_integrity,
                responses_per_prompt=args.responses_per_prompt,
                generation_temperature=args.benchmark_temperature,
                generation_top_p=args.benchmark_top_p,
                generation_max_new_tokens=args.benchmark_max_new_tokens,
                use_chat_template=args.benchmark_use_chat_template,
                benchmark_parallelism=args.benchmark_parallelism,
                open_r1_reasoning_defaults=args.open_r1_reasoning_defaults,
            )
            json_path, markdown_path = write_evaluation_report(
                eval_report,
                checkpoint_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Evaluation-Report: {json_path}")
        print(f"Evaluation-Markdown: {markdown_path}")
        print(f"Trainingsstufe: {eval_report.training_stage}")
        print(f"Metriken: {len(eval_report.metrics)}")
        print(f"History Events: {eval_report.history_events}")
        return

    if args.command == "mlflow-export":
        checkpoint_dir = Path(args.checkpoint_dir)
        try:
            mlflow_export = build_mlflow_run_export(
                checkpoint_dir,
                experiment_name=args.experiment_name,
                run_name=args.run_name,
            )
            json_path, markdown_path = write_mlflow_run_export(
                mlflow_export,
                checkpoint_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"MLflow-Run-Export: {json_path}")
        print(f"MLflow-Markdown: {markdown_path}")
        print(f"Parameter: {len(mlflow_export.params)}")
        print(f"Metriken: {len(mlflow_export.metrics)}")
        print(f"Metrikpunkte: {len(mlflow_export.metric_history)}")
        print(f"Artefakte: {len(mlflow_export.artifacts)}")
        return

    if args.command == "dvc-export":
        checkpoint_dir = Path(args.checkpoint_dir)
        try:
            dvc_export = build_dvc_stage_export(
                checkpoint_dir,
                data_path=args.data,
                stage_name=args.stage_name,
                command=args.stage_command,
            )
            json_path, markdown_path = write_dvc_stage_export(
                dvc_export,
                checkpoint_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"DVC-Stage-Export: {json_path}")
        print(f"DVC-Markdown: {markdown_path}")
        print(f"Dependencies: {len(dvc_export.deps)}")
        print(f"Outputs: {len(dvc_export.outs)}")
        print(f"Metrikdateien: {len(dvc_export.metrics)}")
        print(f"Plotdateien: {len(dvc_export.plots)}")
        print(f"Parameter: {len(dvc_export.params)}")
        return

    if args.command == "docker-plan":
        output_dir = Path(args.output_dir)
        try:
            docker_plan = build_docker_python_plan(
                project_name=args.project_name,
                image_name=args.image_name,
            )
            json_path, markdown_path = write_docker_python_plan(
                docker_plan,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Docker-Python-Plan: {json_path}")
        print(f"Docker-Python-Markdown: {markdown_path}")
        print(f"Projekt: {docker_plan.project_name}")
        print(f"Image: {docker_plan.image_name}")
        print(f"Stages: {len(docker_plan.stages)}")
        return

    if args.command == "docker-scaffold":
        output_dir = Path(args.output_dir)
        try:
            docker_template = build_aion_dockerfile_template(
                project_name=args.project_name,
                base_image=args.base_image,
                workdir=args.workdir,
                port=args.port,
                app_user=args.app_user,
                app_uid=args.app_uid,
                app_gid=args.app_gid,
                entrypoint=args.entrypoint,
                cmd=args.cmd,
                include_healthcheck=not args.no_healthcheck,
            )
            dockerfile_path, dockerignore_path = write_aion_dockerfile_template(
                docker_template,
                output_dir,
                dockerfile_output=Path(args.dockerfile_output) if args.dockerfile_output else None,
                dockerignore_output=(
                    Path(args.dockerignore_output) if args.dockerignore_output else None
                ),
                overwrite=args.overwrite,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Dockerfile-Scaffold: {dockerfile_path}")
        print(f"Dockerignore-Scaffold: {dockerignore_path}")
        print(f"Quelle: {docker_template.source_url}")
        print(f"Instruktionen: {len(docker_template.instructions_used)}")
        return

    if args.command == "python-devguide-report":
        output_dir = Path(args.output_dir)
        try:
            devguide_report = build_python_devguide_report()
            json_path, markdown_path = write_python_devguide_report(
                devguide_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Python-Devguide-Report: {json_path}")
        print(f"Python-Devguide-Markdown: {markdown_path}")
        print(f"Readiness: {devguide_report.ready_checks}/{len(devguide_report.checks)}")
        print(f"Commands: {len(devguide_report.commands)}")
        return

    if args.command == "ai-principles-report":
        output_dir = Path(args.output_dir)
        try:
            ai_principles_report = build_ai_principles_report()
            json_path, markdown_path = write_ai_principles_report(
                ai_principles_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"AI-Principles-Report: {json_path}")
        print(f"AI-Principles-Markdown: {markdown_path}")
        print(
            "Readiness: "
            f"{ai_principles_report.ready_checkpoints}/{len(ai_principles_report.checkpoints)}"
        )
        print(f"Checkpoints: {len(ai_principles_report.checkpoints)}")
        return

    if args.command == "microsoft-responsible-ai-report":
        output_dir = Path(args.output_dir)
        try:
            microsoft_responsible_ai_report = build_microsoft_responsible_ai_report()
            json_path, markdown_path = write_microsoft_responsible_ai_report(
                microsoft_responsible_ai_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Microsoft-Responsible-AI-Report: {json_path}")
        print(f"Microsoft-Responsible-AI-Markdown: {markdown_path}")
        print(
            "Werte-Readiness: "
            f"{microsoft_responsible_ai_report.implemented_values}/"
            f"{len(microsoft_responsible_ai_report.values)}"
        )
        print(f"Practice-Gates: {len(microsoft_responsible_ai_report.practices)}")
        return

    if args.command == "meta-llama-report":
        output_dir = Path(args.output_dir)
        try:
            meta_llama_report = build_meta_llama_readiness_report()
            json_path, markdown_path = write_meta_llama_readiness_report(
                meta_llama_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Meta-Llama-Report: {json_path}")
        print(f"Meta-Llama-Markdown: {markdown_path}")
        print(f"Repositories: {len(meta_llama_report.repositories)}")
        print(f"Cookbook-Rezepte: {len(meta_llama_report.cookbook_recipes)}")
        print(f"Readiness-Gates: {len(meta_llama_report.gates)}")
        return

    if args.command == "deepspeed-report":
        output_dir = Path(args.output_dir)
        try:
            deepspeed_report = build_deepspeed_readiness_report()
            json_path, markdown_path = write_deepspeed_readiness_report(
                deepspeed_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"DeepSpeed-Report: {json_path}")
        print(f"DeepSpeed-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if deepspeed_report.runtime.is_installed else 'nein'}")
        print(f"Faehigkeiten: {len(deepspeed_report.capabilities)}")
        return

    if args.command == "onnxruntime-report":
        output_dir = Path(args.output_dir)
        try:
            onnxruntime_report = build_onnxruntime_readiness_report()
            json_path, markdown_path = write_onnxruntime_readiness_report(
                onnxruntime_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"ONNX-Runtime-Report: {json_path}")
        print(f"ONNX-Runtime-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if onnxruntime_report.runtime.is_installed else 'nein'}")
        print(f"Faehigkeiten: {len(onnxruntime_report.capabilities)}")
        return

    if args.command == "semantic-kernel-report":
        output_dir = Path(args.output_dir)
        try:
            semantic_kernel_report = build_semantic_kernel_readiness_report()
            json_path, markdown_path = write_semantic_kernel_readiness_report(
                semantic_kernel_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Semantic-Kernel-Report: {json_path}")
        print(f"Semantic-Kernel-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if semantic_kernel_report.runtime.is_installed else 'nein'}")
        print(f"Integrations-Gates: {len(semantic_kernel_report.integration_gates)}")
        return

    if args.command == "jax-report":
        output_dir = Path(args.output_dir)
        try:
            jax_report = build_jax_readiness_report()
            json_path, markdown_path = write_jax_readiness_report(
                jax_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"JAX-Report: {json_path}")
        print(f"JAX-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if jax_report.runtime.is_installed else 'nein'}")
        print(f"Transformationen: {len(jax_report.transformations)}")
        return

    if args.command == "flax-report":
        output_dir = Path(args.output_dir)
        try:
            flax_report = build_flax_readiness_report()
            json_path, markdown_path = write_flax_readiness_report(
                flax_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Flax-Report: {json_path}")
        print(f"Flax-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if flax_report.runtime.is_installed else 'nein'}")
        print(f"NNX: {'ja' if flax_report.runtime.has_nnx else 'nein'}")
        print(f"Konzepte: {len(flax_report.concepts)}")
        return

    if args.command == "maxtext-report":
        output_dir = Path(args.output_dir)
        try:
            maxtext_report = build_maxtext_readiness_report()
            json_path, markdown_path = write_maxtext_readiness_report(
                maxtext_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"MaxText-Report: {json_path}")
        print(f"MaxText-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if maxtext_report.runtime.is_installed else 'nein'}")
        print(f"Faehigkeiten: {len(maxtext_report.capabilities)}")
        return

    if args.command == "t5x-report":
        output_dir = Path(args.output_dir)
        try:
            t5x_report = build_t5x_readiness_report()
            json_path, markdown_path = write_t5x_readiness_report(
                t5x_report,
                output_dir,
                json_output=Path(args.output) if args.output else None,
                markdown_output=Path(args.markdown_output) if args.markdown_output else None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"T5X-Report: {json_path}")
        print(f"T5X-Markdown: {markdown_path}")
        print(f"Installiert: {'ja' if t5x_report.runtime.is_installed else 'nein'}")
        print(f"Faehigkeiten: {len(t5x_report.capabilities)}")
        return

    if args.command == "perplexity":
        try:
            ppl_result = evaluate_checkpoint_perplexity(
                Path(args.checkpoint),
                Path(args.data),
                device_choice=args.device,
                cpu_offload_layers=args.cpu_offload_layers,
                batch_size=args.batch_size,
                context_length=args.context_length,
                data_stride=args.data_stride,
                max_batches=args.max_batches,
                data_start_char=args.data_start_char,
                data_max_chars=args.data_max_chars,
                amp=not args.no_amp,
                amp_dtype=args.amp_dtype,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Perplexity: {format_perplexity(ppl_result.loss)}")
        print(f"Loss: {ppl_result.loss:.4f}")
        print(f"Batches: {ppl_result.evaluated_batches}/{ppl_result.available_batches}")
        print(f"Kontext: {ppl_result.context_length}")
        print(f"Data-Stride: {ppl_result.data_stride}")
        print(f"Device: {ppl_result.device}")
        print(f"Placement: {ppl_result.placement}")
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(ppl_result.as_dict(), indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
            print(f"Report: {output}")
        return

    if args.command == "train-tokenizer":
        try:
            tokenizer = train_bpe_tokenizer(
                [Path(item) for item in args.input],
                Path(args.output),
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
                max_token_length=args.max_token_length,
                show_progress=not args.no_tokenizer_progress,
                limit_alphabet=args.limit_alphabet or None,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Tokenizer gespeichert: {tokenizer.path}")
        print(f"Vokabular: {tokenizer.vocab_size}")
        print(
            "Spezialtokens: "
            f"pad={tokenizer.pad_token_id} bos={tokenizer.bos_token_id} "
            f"eos={tokenizer.eos_token_id} unk={tokenizer.unk_token_id}"
        )
        return

    if args.command == "inspect-tokenizer":
        try:
            inspection_tokenizer = load_tokenizer(Path(args.tokenizer))
            inspection = inspect_tokenizer_raw_text(
                inspection_tokenizer,
                [Path(item) for item in args.input],
                max_chars_per_file=args.max_chars_per_file,
                rare_segment_limit=args.rare_segment_limit,
                rare_segment_max_chars=args.rare_segment_max_chars,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(format_tokenizer_inspection(inspection))
        if args.output:
            report_path = write_tokenizer_inspection_report(inspection, Path(args.output))
            print(f"Report: {report_path}")
        return

    if args.command == "download-url":
        try:
            web_report = download_web_source(
                args.url,
                Path(args.output),
                bearer_token=args.bearer_token,
                bearer_token_env=args.bearer_token_env,
                timeout_seconds=args.timeout_seconds,
            )
        except (OSError, ValueError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"Output: {web_report.output_path}")
        print(f"Quelle: {web_report.source}")
        print(f"Geschrieben: {web_report.written_chars} Bytes")
        return

    if args.command == "check-commit-message":
        try:
            commit_message = Path(args.message_file).read_text(encoding="utf-8")
            commit = parse_conventional_commit(commit_message)
        except (OSError, ConventionalCommitError) as exc:
            print(f"Fehler: {exc}", file=sys.stderr)
            print(
                "Format: <type>[optional scope][!]: <description>",
                file=sys.stderr,
            )
            print(
                "Beispiele: feat(gui): add metrics chart | "
                "fix: handle missing tokenizer | chore!: drop legacy format",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
        print(format_conventional_commit_summary(commit))
        return

    if args.command == "gui":
        from aion.gui import run_gui

        run_gui()
        return

    if args.command == "control":
        print(set_control(args.action, Path(args.control_dir)))


if __name__ == "__main__":
    main()
