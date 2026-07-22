from __future__ import annotations

import json
import math
import random
import signal
import sys
import time
from collections.abc import Sized
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import psutil
import torch
from torch.utils.data import DataLoader

from aion.checkpoint import load_model_from_checkpoint, save_checkpoint
from aion.config import (
    AMP_DTYPE_CHOICES,
    DEFAULT_LORA_TARGET_MODULES,
    FEED_FORWARD_VARIANT_CHOICES,
    LEARNING_RATE_SCHEDULE_CHOICES,
    OPTIMIZER_CHOICES,
    POSITION_ENCODING_CHOICES,
    AmpDtypeChoice,
    LearningRateScheduleChoice,
    TrainConfig,
    parse_lora_target_modules,
)
from aion.control import get_control_paths
from aion.data import build_dataset, resolve_data_stride
from aion.distributed import distributed_environment_from_env, require_single_process_training
from aion.dvc_support import build_dvc_stage_export, write_dvc_stage_export
from aion.evaluation import build_evaluation_report, write_evaluation_report
from aion.hardware import (
    DevicePlacement,
    format_cuda_memory_summary,
    place_model_on_devices,
    select_device,
    synchronize_if_cuda,
)
from aion.mlflow_support import build_mlflow_run_export, write_mlflow_run_export
from aion.model import (
    AionGPT,
    apply_lora_adapters,
    count_active_parameters_per_token,
    count_parameters,
    count_trainable_parameters,
    format_attention_kernel_summary,
    format_feed_forward_summary,
    format_kv_cache_estimate,
    format_layer_norm_summary,
    format_moe_architecture_summary,
    format_moe_routing_stats,
    format_parameter_summary,
    lora_adapter_summary,
    moe_routing_metrics,
)
from aion.optimizers import (
    build_optimizer_regularization_report,
    create_optimizer,
    format_optimizer_regularization,
    optimizer_display_name,
)
from aion.tensorboard_logging import create_tensorboard_logger
from aion.tokenizer import (
    STANDARD_TOKENIZER_PATH,
    AionTokenizer,
    HfTokenizerAdapter,
    copy_tokenizer_to_checkpoint_dir,
    load_tokenizer,
    tokenizer_path_from_checkpoint_payload,
)
from aion.training_plan import (
    build_training_scale_progress,
    build_training_token_plan,
    estimate_optimizer_steps_for_micro_steps,
    format_training_scale_progress,
    format_training_token_plan,
    gradient_accumulation_steps_for_update,
    training_scale_progress_metrics,
)


@dataclass(frozen=True, slots=True)
class AmpSettings:
    enabled: bool
    dtype: torch.dtype | None
    scaler_enabled: bool
    description: str


@dataclass(slots=True)
class ActiveTrainingProfiler:
    profiler: Any
    output_dir: Path
    start_step: int
    row_limit: int
    active_steps: int = 0


def training_metrics_history_path(output_dir: Path) -> Path:
    return output_dir / "trainer_metrics.jsonl"


def training_recipe_path(output_dir: Path) -> Path:
    return output_dir / "training_recipe.json"


def best_checkpoint_path(output_dir: Path) -> Path:
    return output_dir / "best.pt"


def training_results_path(output_dir: Path, split: str) -> Path:
    return output_dir / f"{split}_results.json"


def all_training_results_path(output_dir: Path) -> Path:
    return output_dir / "all_results.json"


def load_existing_best_eval_state(
    output_dir: Path,
) -> tuple[float | None, int | None, Path | None]:
    best_path = best_checkpoint_path(output_dir)
    if not best_path.exists():
        return None, None, None

    for metadata_path, loss_key, step_key in (
        (best_path.with_suffix(".json"), "loss", "step"),
        (training_results_path(output_dir, "train"), "best_eval_loss", "best_eval_step"),
    ):
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        loss_value = payload.get(loss_key)
        if not isinstance(loss_value, (int, float)) or isinstance(loss_value, bool):
            continue
        loss = float(loss_value)
        if not math.isfinite(loss):
            continue
        step_value = payload.get(step_key)
        step = (
            step_value if isinstance(step_value, int) and not isinstance(step_value, bool) else None
        )
        return loss, step, best_path

    return None, None, None


def build_data_generator(seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def dataloader_pin_memory_enabled(config: TrainConfig, device: torch.device) -> bool:
    return bool(config.pin_memory and device.type == "cuda")


def _json_safe_metric_value(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


def json_safe_metrics(metrics: dict[str, object]) -> dict[str, object]:
    return {key: _json_safe_metric_value(value) for key, value in metrics.items()}


def tokens_per_second(tokens: int, seconds: float) -> float:
    if tokens < 0:
        raise ValueError("tokens darf nicht negativ sein.")
    if seconds <= 0 or not math.isfinite(seconds):
        return math.inf
    return tokens / seconds


def format_step_timing(step_seconds: float, tokens: int) -> str:
    throughput = tokens_per_second(tokens, step_seconds)
    throughput_text = "inf" if math.isinf(throughput) else f"{throughput:.1f}"
    return f"step_ms={step_seconds * 1000:.1f} tok_s={throughput_text}"


def infer_training_workflow(config: TrainConfig) -> str:
    if config.resume is not None and config.model.lora_rank > 0:
        return "lora-finetuning"
    if config.resume is not None:
        return "continued-pretraining"
    return "pretraining"


def infer_recipe_training_stage(workflow: str) -> str:
    if workflow in {"pretraining", "continued-pretraining"}:
        return "pretraining"
    return "custom"


def build_training_recipe(config: TrainConfig, *, data_stride_effective: int) -> dict[str, object]:
    """Build a compact reproducibility recipe from the effective training config."""

    workflow = infer_training_workflow(config)
    return {
        "format": "aion-training-recipe",
        "schema_version": 1,
        "workflow": workflow,
        "train_config": config.as_dict(),
        "derived": {
            "data_stride_effective": data_stride_effective,
            "training_stage": infer_recipe_training_stage(workflow),
        },
    }


def save_training_recipe(
    output_dir: Path,
    recipe: dict[str, object],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = training_recipe_path(output_dir)
    path.write_text(
        json.dumps(recipe, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def append_training_metrics(output_dir: Path, metrics: dict[str, object]) -> Path:
    """Append one raw Trainer-style metric event as JSONL."""

    output_dir.mkdir(parents=True, exist_ok=True)
    path = training_metrics_history_path(output_dir)
    payload = json_safe_metrics(metrics)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
    return path


def save_training_metrics(
    output_dir: Path,
    split: str,
    metrics: dict[str, object],
    *,
    combined: bool = True,
) -> Path:
    """Save raw split metrics and optionally update a combined results file."""

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json_safe_metrics(metrics)
    split_path = training_results_path(output_dir, split)
    split_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if combined:
        combined_path = all_training_results_path(output_dir)
        combined_payload: dict[str, object] = {}
        if combined_path.exists():
            try:
                parsed = json.loads(combined_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                parsed = {}
            if isinstance(parsed, dict):
                combined_payload.update(parsed)
        combined_payload.update(payload)
        combined_path.write_text(
            json.dumps(combined_payload, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return split_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_resource_limits(config: TrainConfig, device: torch.device) -> None:
    if config.cpu_threads is not None and config.cpu_threads > 0:
        torch.set_num_threads(config.cpu_threads)
    if config.vram_fraction is not None:
        if not 0 < config.vram_fraction <= 1:
            raise ValueError("--vram-fraction muss zwischen 0 und 1 liegen.")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(config.vram_fraction, device=device)
            print(f"CUDA VRAM-Limit: {config.vram_fraction:.0%} des sichtbaren GPU-Speichers")
        else:
            print(
                "--vram-fraction ist aktuell nur fuer CUDA ein hartes Limit. "
                "Fuer CPU/XPU begrenzen RAM-Limit, Batch Size, "
                "Kontextlaenge, Gradient Accumulation und Step-Bremsen den "
                "Ressourcenverbrauch."
            )


def resolve_amp_settings(
    *,
    enabled: bool,
    device: torch.device,
    dtype_choice: AmpDtypeChoice,
) -> AmpSettings:
    """Resolve autocast dtype and GradScaler usage for the active accelerator."""

    if dtype_choice not in AMP_DTYPE_CHOICES:
        raise ValueError(f"amp_dtype muss eines von {', '.join(AMP_DTYPE_CHOICES)} sein.")
    if not enabled:
        return AmpSettings(
            enabled=False,
            dtype=None,
            scaler_enabled=False,
            description="AMP deaktiviert",
        )
    if device.type not in {"cuda", "xpu"}:
        return AmpSettings(
            enabled=False,
            dtype=None,
            scaler_enabled=False,
            description=f"AMP deaktiviert auf {device.type}",
        )

    if dtype_choice == "auto":
        try:
            dtype = torch.get_autocast_dtype(device.type)
        except RuntimeError:
            dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    else:
        dtype = torch.float16 if dtype_choice == "float16" else torch.bfloat16

    scaler_enabled = dtype is torch.float16
    return AmpSettings(
        enabled=True,
        dtype=dtype,
        scaler_enabled=scaler_enabled,
        description=(
            f"AMP autocast {device.type} dtype={str(dtype).replace('torch.', '')} "
            f"grad_scaler={'an' if scaler_enabled else 'aus'}"
        ),
    )


def current_ram_gb() -> float:
    return float(psutil.Process().memory_info().rss / (1024**3))


def sleep_for_utilization_limit(config: TrainConfig, step_started: float) -> None:
    if config.step_sleep_seconds > 0:
        time.sleep(config.step_sleep_seconds)
    if config.max_steps_per_minute is not None and config.max_steps_per_minute > 0:
        min_step_seconds = 60.0 / config.max_steps_per_minute
        remaining = min_step_seconds - (time.time() - step_started)
        if remaining > 0:
            time.sleep(remaining)


def compute_learning_rate(
    *,
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float | None,
    schedule: str = "cosine",
    warmup_steps: int,
    model_size: int | None = None,
) -> float:
    """Return the configured training learning rate for one optimizer step."""

    if step < 1:
        raise ValueError("step muss mindestens 1 sein.")
    if total_steps < 1:
        raise ValueError("total_steps muss mindestens 1 sein.")
    if base_lr <= 0:
        raise ValueError("learning_rate muss groesser als 0 sein.")
    if schedule not in LEARNING_RATE_SCHEDULE_CHOICES:
        raise ValueError(
            f"lr_schedule muss eines von {', '.join(LEARNING_RATE_SCHEDULE_CHOICES)} sein."
        )
    if warmup_steps < 0:
        raise ValueError("lr_warmup_steps darf nicht negativ sein.")

    if schedule == "transformer":
        if warmup_steps < 1:
            raise ValueError("lr_warmup_steps muss fuer lr_schedule=transformer groesser 0 sein.")
        if model_size is None or model_size < 1:
            raise ValueError("model_size muss fuer lr_schedule=transformer groesser 0 sein.")
        if min_lr is not None:
            raise ValueError("min_learning_rate ist fuer lr_schedule=transformer nicht nutzbar.")
        return float(
            base_lr * (model_size ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5)))
        )

    resolved_min_lr = base_lr if min_lr is None else min_lr
    if resolved_min_lr < 0:
        raise ValueError("min_learning_rate darf nicht negativ sein.")
    if resolved_min_lr > base_lr:
        raise ValueError("min_learning_rate darf learning_rate nicht uebersteigen.")

    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    if resolved_min_lr == base_lr:
        return base_lr

    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(max(step - warmup_steps, 0), decay_steps) / decay_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return resolved_min_lr + (base_lr - resolved_min_lr) * cosine


def set_optimizer_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def loss_to_perplexity(loss: float) -> float:
    """Convert causal language-model loss to perplexity with overflow protection."""

    if math.isnan(loss):
        return math.nan
    if loss > math.log(sys.float_info.max):
        return math.inf
    return math.exp(loss)


def format_perplexity(loss: float) -> str:
    perplexity = loss_to_perplexity(loss)
    if math.isinf(perplexity):
        return "inf"
    if math.isnan(perplexity):
        return "nan"
    return f"{perplexity:.2f}"


def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_settings: AmpSettings,
    max_batches: int,
) -> float:
    """Evaluate average loss with eval mode and no gradient tracking."""

    if max_batches < 1:
        raise ValueError("eval_batches muss mindestens 1 sein.")

    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        with torch.no_grad():
            for batch_index, (x, y) in enumerate(loader):
                if batch_index >= max_batches:
                    break
                x = x.to(device)
                y = y.to(device)
                amp_context = (
                    torch.amp.autocast(device_type=device.type, dtype=amp_settings.dtype)
                    if amp_settings.enabled and amp_settings.dtype is not None
                    else nullcontext()
                )
                with amp_context:
                    _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("Validierung hat keinen Loss erzeugt.")
                losses.append(float(loss.detach().cpu()))
    finally:
        if was_training:
            model.train()

    if not losses:
        raise RuntimeError("Validierungsdaten haben keine Batches erzeugt.")
    return sum(losses) / len(losses)


def training_profile_paths(output_dir: Path, start_step: int, end_step: int) -> tuple[Path, Path]:
    prefix = f"train_steps_{start_step:06d}_to_{end_step:06d}"
    return (
        output_dir / f"{prefix}_summary.txt",
        output_dir / f"{prefix}_trace.json",
    )


def profiler_activities_for_device(device: torch.device) -> list[torch.profiler.ProfilerActivity]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    elif device.type == "xpu":
        xpu_activity = getattr(torch.profiler.ProfilerActivity, "XPU", None)
        if xpu_activity is not None:
            activities.append(xpu_activity)
    return activities


def validate_profiler_config(config: TrainConfig) -> None:
    if config.profile_steps < 0:
        raise ValueError("profile_steps darf nicht negativ sein.")
    if config.profile_warmup_steps < 0:
        raise ValueError("profile_warmup_steps darf nicht negativ sein.")
    if config.profile_row_limit < 1:
        raise ValueError("profile_row_limit muss mindestens 1 sein.")


def start_training_profiler(
    config: TrainConfig,
    *,
    device: torch.device,
    step: int,
) -> ActiveTrainingProfiler:
    config.profile_output_dir.mkdir(parents=True, exist_ok=True)
    activities = profiler_activities_for_device(device)
    profiler_kwargs: dict[str, Any] = {
        "activities": activities,
        "profile_memory": config.profile_memory,
        "with_stack": config.profile_with_stack,
        "record_shapes": True,
    }
    try:
        profiler = torch.profiler.profile(**profiler_kwargs, acc_events=True)
    except TypeError:
        profiler = torch.profiler.profile(**profiler_kwargs)
    profiler.__enter__()
    activity_text = ", ".join(activity.name for activity in activities)
    print(
        "Profiler aktiv: "
        f"start_step={step} steps={config.profile_steps} "
        f"activities={activity_text} memory={'an' if config.profile_memory else 'aus'} "
        f"stack={'an' if config.profile_with_stack else 'aus'} "
        f"output={config.profile_output_dir}"
    )
    return ActiveTrainingProfiler(
        profiler=profiler,
        output_dir=config.profile_output_dir,
        start_step=step,
        row_limit=config.profile_row_limit,
    )


def profile_record(active: ActiveTrainingProfiler | None, label: str) -> Any:
    if active is None:
        return nullcontext()
    return torch.profiler.record_function(label)


def finish_training_profiler(
    active: ActiveTrainingProfiler,
    *,
    end_step: int,
) -> tuple[Path, Path] | None:
    try:
        active.profiler.__exit__(None, None, None)
        summary_path, trace_path = training_profile_paths(
            active.output_dir,
            active.start_step,
            end_step,
        )
        summary = active.profiler.key_averages().table(
            sort_by="self_cpu_time_total",
            row_limit=active.row_limit,
        )
        summary_path.write_text(summary + "\n", encoding="utf-8")
        active.profiler.export_chrome_trace(str(trace_path))
    except Exception as exc:
        print(f"Profiler konnte nicht gespeichert werden: {exc}")
        return None

    print(f"Profiler gespeichert: summary={summary_path} trace={trace_path}")
    return summary_path, trace_path


def align_optimizer_state_devices(optimizer: torch.optim.Optimizer) -> None:
    """Keep optimizer state tensors on the same device as their parameters.

    This matters after resume when CPU-offloaded parameters and accelerator
    parameters share one optimizer state dict.
    """

    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            if not state:
                continue
            for key, value in list(state.items()):
                if torch.is_tensor(value) and value.device != parameter.device:
                    state[key] = value.to(parameter.device)


def resolve_training_tokenizer(
    config: TrainConfig,
    *,
    resume_checkpoint: Path | None,
    payload: dict[str, Any] | None,
) -> AionTokenizer:
    """Resolve and pin the tokenizer used for this training run."""

    tokenizer_path = config.tokenizer_path
    if resume_checkpoint is not None:
        if payload is None:
            raise FileNotFoundError(
                "Resume-Checkpoint konnte nicht gelesen werden; Tokenizer kann nicht "
                "zugeordnet werden."
            )
        checkpoint_tokenizer_path = tokenizer_path_from_checkpoint_payload(
            resume_checkpoint,
            payload,
        )
        if tokenizer_path is None:
            tokenizer_path = checkpoint_tokenizer_path
        if tokenizer_path is None:
            raise FileNotFoundError(
                "Resume-Checkpoint enthaelt keinen tokenizer.json-Sidecar. "
                "Alte Checkpoints ohne Standard-Tokenizer werden nicht mehr "
                "fortgesetzt, weil Aion jetzt strikt den Standard-ByteLevel-BPE-"
                "Tokenizer nutzt."
            )
    elif tokenizer_path is None:
        tokenizer_path = STANDARD_TOKENIZER_PATH
    tokenizer = load_tokenizer(tokenizer_path)
    if not isinstance(tokenizer, HfTokenizerAdapter):
        raise TypeError("Aion unterstuetzt nur noch den Standard-ByteLevel-BPE-Tokenizer.")
    copied = copy_tokenizer_to_checkpoint_dir(tokenizer.path, config.checkpoint_dir)
    config.tokenizer_path = copied
    if copied != tokenizer.path:
        tokenizer = HfTokenizerAdapter.from_file(copied)
    return tokenizer


def describe_tokenizer(tokenizer: AionTokenizer, config: TrainConfig) -> str:
    if isinstance(tokenizer, HfTokenizerAdapter):
        return f"hf-bpe vocab={tokenizer.vocab_size} path={config.tokenizer_path}"
    return f"standard-bpe vocab={tokenizer.vocab_size} path={config.tokenizer_path}"


def disable_unsafe_activation_checkpointing(config: TrainConfig) -> bool:
    """Disable checkpointing combinations that are known to be nondeterministic.

    Sparse MoE routes every batch dynamically through a changing subset of
    experts. PyTorch activation checkpointing replays the forward pass during
    backward and expects the recomputed tensor metadata to match exactly. With
    routed experts, especially in hybrid accelerator+CPU placement, expert
    token counts can differ between the saved and recomputed graph path.
    """

    if config.model.gradient_checkpointing and config.model.use_moe:
        config.model.gradient_checkpointing = False
        return True
    return False


def torch_compile_skip_reason(
    config: TrainConfig,
    device: torch.device,
    placement: DevicePlacement,
) -> str | None:
    """Return why torch.compile should not be used for this training run."""

    if not config.compile_model:
        return None
    if not hasattr(torch, "compile"):
        return "torch.compile ist in dieser PyTorch-Version nicht verfuegbar"
    if config.model.use_moe:
        return (
            "Sparse MoE nutzt dynamisches Expert-Routing; das erzeugt haeufig "
            "Graph-Breaks oder Recompiles"
        )
    if placement.cpu_offload_enabled:
        return "+cpu-Offload verteilt Module auf mehrere Devices"
    if device.type not in {"cpu", "cuda"}:
        return f"Backend {device.type} ist fuer Aion torch.compile noch nicht freigegeben"
    return None


def maybe_compile_model(
    model: AionGPT,
    config: TrainConfig,
    device: torch.device,
    placement: DevicePlacement,
) -> torch.nn.Module:
    if not config.compile_model:
        return model
    skip_reason = torch_compile_skip_reason(config, device, placement)
    if skip_reason is not None:
        print(f"torch.compile deaktiviert: {skip_reason}.")
        return model
    print(
        "torch.compile aktiv: PyTorch kompiliert den Modellgraphen. "
        "Der erste Trainingsstep kann dadurch deutlich laenger dauern."
    )
    return torch.compile(model)  # type: ignore[return-value]


def train(config: TrainConfig) -> Path:
    validate_profiler_config(config)
    if config.eval_data is not None:
        if config.eval_every < 1:
            raise ValueError("eval_every muss mindestens 1 sein, wenn eval_data gesetzt ist.")
        if config.eval_batches < 1:
            raise ValueError("eval_batches muss mindestens 1 sein.")

    set_seed(config.seed)
    distributed_environment = distributed_environment_from_env()
    require_single_process_training(distributed_environment)
    device = select_device(config.device)
    configure_resource_limits(config, device)

    requested_gradient_checkpointing = config.model.gradient_checkpointing
    requested_context_length = config.model.context_length
    requested_position_encoding = config.model.position_encoding
    requested_rope_theta = config.model.rope_theta
    requested_feed_forward_variant = config.model.feed_forward_variant
    requested_lora_rank = config.model.lora_rank
    requested_lora_alpha = config.model.lora_alpha
    requested_lora_dropout = config.model.lora_dropout
    requested_lora_target_modules = config.model.lora_target_modules
    requested_lora_use_rslora = config.model.lora_use_rslora
    requested_lora_train_bias = config.model.lora_train_bias
    payload: dict[str, Any] | None = None
    if config.resume:
        model, payload = load_model_from_checkpoint(config.resume, map_location=device)
        config.model = model.config
        config.model.gradient_checkpointing = requested_gradient_checkpointing
        model.config.gradient_checkpointing = requested_gradient_checkpointing
        if requested_lora_rank > 0 and model.config.lora_rank == 0:
            model.config.lora_rank = requested_lora_rank
            model.config.lora_alpha = requested_lora_alpha
            model.config.lora_dropout = requested_lora_dropout
            model.config.lora_target_modules = requested_lora_target_modules
            model.config.lora_use_rslora = requested_lora_use_rslora
            model.config.lora_train_bias = requested_lora_train_bias
            model.config.validate()
            model.lora_layers = apply_lora_adapters(model, model.config)
            config.model = model.config
            print(
                "LoRA-Adapter fuer Resume aktiviert: "
                f"rank={model.config.lora_rank} alpha={model.config.lora_alpha:g} "
                f"targets={','.join(model.config.lora_target_modules)} "
                f"layers={model.lora_layers}"
            )
        elif requested_lora_rank > 0 and model.config.lora_rank > 0:
            print(
                "LoRA-Konfiguration kommt aus dem Resume-Checkpoint: "
                f"rank={model.config.lora_rank} alpha={model.config.lora_alpha:g} "
                f"targets={','.join(model.config.lora_target_modules)}"
            )
        start_step = int(payload.get("step", 0)) + 1
        if requested_context_length != config.model.context_length:
            print(
                "Resume-Checkpoint gibt die Kontextlaenge vor: "
                f"{config.model.context_length} Tokens "
                f"(GUI/CLI-Wert {requested_context_length} wird ignoriert)."
            )
        if requested_position_encoding != config.model.position_encoding:
            print(
                "Resume-Checkpoint gibt die Positionskodierung vor: "
                f"{config.model.position_encoding} "
                f"(GUI/CLI-Wert {requested_position_encoding} wird ignoriert)."
            )
        if (
            config.model.position_encoding == "rope"
            and requested_rope_theta != config.model.rope_theta
        ):
            print(
                "Resume-Checkpoint gibt RoPE theta vor: "
                f"{config.model.rope_theta:g} "
                f"(GUI/CLI-Wert {requested_rope_theta:g} wird ignoriert)."
            )
        if requested_feed_forward_variant != config.model.feed_forward_variant:
            print(
                "Resume-Checkpoint gibt Feed-Forward-Variante vor: "
                f"{config.model.feed_forward_variant} "
                f"(GUI/CLI-Wert {requested_feed_forward_variant} wird ignoriert)."
            )
        tokenizer = resolve_training_tokenizer(
            config,
            resume_checkpoint=config.resume,
            payload=payload,
        )
        if tokenizer.vocab_size != config.model.vocab_size:
            raise ValueError(
                "Tokenizer-Vokabular passt nicht zum Resume-Checkpoint: "
                f"Tokenizer={tokenizer.vocab_size}, Modell={config.model.vocab_size}."
            )
    else:
        tokenizer = resolve_training_tokenizer(
            config,
            resume_checkpoint=None,
            payload=None,
        )
        config.model.vocab_size = tokenizer.vocab_size
        model = AionGPT(config.model)
        start_step = 1

    config.model.vocab_size = tokenizer.vocab_size
    data_stride = resolve_data_stride(config.data_stride, config.model.context_length)
    disabled_gradient_checkpointing = disable_unsafe_activation_checkpointing(config)
    model.config.gradient_checkpointing = config.model.gradient_checkpointing
    recipe_path = save_training_recipe(
        config.checkpoint_dir,
        build_training_recipe(config, data_stride_effective=data_stride),
    )
    dataset = build_dataset(
        config.data,
        tokenizer,
        config.model.context_length,
        start_char=config.data_start_char,
        max_chars=config.data_max_chars,
        stride=data_stride,
    )
    dataset_size = len(dataset)
    completed_optimizer_steps_before_run = estimate_optimizer_steps_for_micro_steps(
        micro_steps=max(0, start_step - 1),
        target_accumulation_steps=config.gradient_accumulation_steps,
        warmup_steps=config.gradient_accumulation_warmup_steps,
    )
    training_token_plan = build_training_token_plan(
        start_step=start_step,
        target_step=config.steps,
        batch_size=config.batch_size,
        context_length=config.model.context_length,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_accumulation_warmup_steps=config.gradient_accumulation_warmup_steps,
        completed_optimizer_steps=completed_optimizer_steps_before_run,
        dataset_tokens=dataset.token_count,
        total_parameters=count_parameters(model),
        active_parameters_per_token=count_active_parameters_per_token(model),
    )
    dataset_randomizes_indices = bool(getattr(dataset, "randomizes_sequential_indices", False))
    data_generator = build_data_generator(config.data_seed)
    pin_memory = dataloader_pin_memory_enabled(config, device)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=not dataset_randomizes_indices,
        drop_last=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        generator=data_generator,
    )
    iterator = iter(loader)
    eval_loader: DataLoader | None = None
    eval_dataset_size: int | None = None
    if config.eval_data is not None:
        eval_dataset = build_dataset(
            config.eval_data,
            tokenizer,
            config.model.context_length,
            stride=data_stride,
        )
        eval_dataset_size = len(cast(Sized, eval_dataset))
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        )

    placement = place_model_on_devices(
        model,
        device_choice=config.device,
        primary_device=device,
        cpu_offload_layers=config.cpu_offload_layers,
    )

    training_model = maybe_compile_model(model, config, device, placement)

    trainable_parameters = [
        parameter for parameter in training_model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("Keine trainierbaren Parameter gefunden.")
    optimizer = create_optimizer(
        trainable_parameters,
        optimizer_choice=config.optimizer,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    print(f"Optimizer: {optimizer_display_name(config.optimizer)}")
    print(
        "LR-Schedule: "
        f"{config.lr_schedule} base_lr={config.learning_rate:g} "
        f"min_lr={config.min_learning_rate if config.min_learning_rate is not None else '-'} "
        f"warmup_steps={config.lr_warmup_steps} model_size={config.model.embed_dim}"
    )
    regularization_report = build_optimizer_regularization_report(
        optimizer,
        config.optimizer,
    )
    print(format_optimizer_regularization(regularization_report))
    if config.resume:
        if payload is None:
            payload = torch.load(config.resume, map_location="cpu")
        optimizer_state = payload.get("optimizer_state")
        if optimizer_state is None:
            print("Checkpoint enthaelt keinen Optimizer-State; Optimizer wird neu initialisiert.")
        else:
            try:
                optimizer.load_state_dict(optimizer_state)
                align_optimizer_state_devices(optimizer)
            except ValueError as exc:
                print(
                    "Optimizer-State passt nicht zur aktuellen trainierbaren Parametergruppe "
                    f"und wird neu initialisiert: {exc}"
                )

    amp_settings = resolve_amp_settings(
        enabled=config.amp,
        device=device,
        dtype_choice=config.amp_dtype,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp_settings.scaler_enabled)
    latest_path = config.checkpoint_dir / "latest.pt"
    best_path = best_checkpoint_path(config.checkpoint_dir)
    existing_best_eval_loss, existing_best_eval_step, existing_best_eval_checkpoint = (
        load_existing_best_eval_state(config.checkpoint_dir)
    )
    control_paths = get_control_paths(config.control_dir, config.pause_file, config.stop_file)
    control_paths.control_dir.mkdir(parents=True, exist_ok=True)
    stop_requested = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print(f"Device: {device}")
    print(f"Device-Placement: {placement.description}")
    print(f"Tokenizer: {describe_tokenizer(tokenizer, config)}")
    print(f"Trainings-Rezept: {recipe_path}")
    print(f"Mixed Precision: {amp_settings.description}")
    print(f"Parameter: {format_parameter_summary(model)}")
    print(format_moe_architecture_summary(config.model))
    print(format_feed_forward_summary(model))
    print(format_attention_kernel_summary(model))
    print(format_layer_norm_summary(model))
    print(format_training_token_plan(training_token_plan))
    if config.model.lora_rank > 0:
        print(
            "LoRA-Training: "
            f"rank={config.model.lora_rank} alpha={config.model.lora_alpha:g} "
            f"dropout={config.model.lora_dropout:g} "
            f"scaling={'rsLoRA' if config.model.lora_use_rslora else 'classic'} "
            f"targets={','.join(config.model.lora_target_modules)} "
            f"layers={getattr(model, 'lora_layers', 0)} "
            f"trainable={count_trainable_parameters(model):,}"
        )
        print(lora_adapter_summary(model))
    print(
        "KV-Cache Schaetzung: "
        f"{format_kv_cache_estimate(config.model, batch_size=config.batch_size)}"
    )
    print(f"Dataset-Bloecke: {dataset_size:,}")
    if config.data_seed is not None:
        print(f"Daten-Seed: {config.data_seed}")
    if config.num_workers or config.pin_memory:
        pin_memory_state = "an" if pin_memory else "aus"
        print(f"DataLoader: workers={config.num_workers} pin_memory={pin_memory_state}")
    if config.pin_memory and not pin_memory:
        print("DataLoader Pin Memory: angefordert, aber nur fuer CUDA aktiviert.")
    if data_stride > 1:
        print(
            "Dataset-Stride: "
            f"{data_stride} Tokens zwischen Startpositionen; "
            "zu kurze Rest-Chunks werden verworfen."
        )
    if eval_loader is not None:
        print(
            "Validierung: "
            f"data={config.eval_data} bloecke={eval_dataset_size:,} "
            f"alle={config.eval_every} steps batches={config.eval_batches}"
        )
        if existing_best_eval_loss is not None and existing_best_eval_checkpoint is not None:
            print(
                "Vorhandener Best-Checkpoint: "
                f"{existing_best_eval_checkpoint} "
                f"step={existing_best_eval_step if existing_best_eval_step is not None else '?'} "
                f"eval_loss={existing_best_eval_loss:.4f}"
            )
    if config.profile_steps > 0:
        print(
            "Profiler geplant: "
            f"warmup_steps={config.profile_warmup_steps} "
            f"profile_steps={config.profile_steps} "
            f"output={config.profile_output_dir}. "
            "Nur fuer Diagnose nutzen, weil Profiling das Training verlangsamt."
        )
    if dataset_randomizes_indices:
        print(
            "Dataset-Modus: grosse Datei wird blockweise gelesen; "
            "Sequenzindizes werden ohne RAM-hungrige Shuffle-Liste verteilt."
        )
    if config.data_start_char or config.data_max_chars is not None:
        max_chars = "Ende" if config.data_max_chars is None else str(config.data_max_chars)
        print(
            f"Trainingsdaten-Ausschnitt: start_char={config.data_start_char} max_chars={max_chars}"
        )
    if disabled_gradient_checkpointing:
        print(
            "Speichermodus: Activation checkpointing deaktiviert, weil Sparse MoE "
            "dynamisches Routing nutzt. Nutze kleinere Batch-/Kontextwerte oder "
            "Gradient Accumulation zum Speichersparen."
        )
    elif config.model.gradient_checkpointing:
        print("Speichermodus: Activation checkpointing aktiv")
    if config.gradient_accumulation_steps > 1:
        print(f"Gradient Accumulation: {config.gradient_accumulation_steps} Micro-Steps")
    if config.gradient_accumulation_warmup_steps > 0:
        print(
            "Gradient Accumulation Warmup: "
            f"1 -> {config.gradient_accumulation_steps} Micro-Steps ueber "
            f"{config.gradient_accumulation_warmup_steps} Optimizer-Updates"
        )
    if config.model.mtp_depth > 1 and config.model.mtp_loss_weight > 0:
        print(
            "Multi-Token Prediction: "
            f"depth={config.model.mtp_depth} weight={config.model.mtp_loss_weight}"
        )
    print(f"Pause-Datei: {control_paths.pause_file}")
    print(f"Stop-Datei: {control_paths.stop_file}")
    print(f"Trainer-Metriken: {training_metrics_history_path(config.checkpoint_dir)}")
    tensorboard_logger = create_tensorboard_logger(
        enabled=config.tensorboard,
        log_dir=config.tensorboard_log_dir,
        checkpoint_dir=config.checkpoint_dir,
    )
    if tensorboard_logger.enabled:
        print(f"TensorBoard Logdir: {tensorboard_logger.log_dir}")

    model.train()
    training_model.train()
    last_loss: float | None = None
    best_eval_loss: float | None = existing_best_eval_loss
    best_eval_step: int | None = existing_best_eval_step
    best_eval_checkpoint: Path | None = existing_best_eval_checkpoint
    completed_step = start_step - 1
    started = time.time()
    active_profiler: ActiveTrainingProfiler | None = None
    profiled_steps = 0
    optimizer_update_step = completed_optimizer_steps_before_run
    accumulation_micro_steps = 0
    active_accumulation_steps = gradient_accumulation_steps_for_update(
        update_step=1,
        target_steps=config.gradient_accumulation_steps,
        warmup_steps=config.gradient_accumulation_warmup_steps,
    )

    try:
        for step in range(start_step, config.steps + 1):
            step_started = time.time()
            local_micro_step = step - start_step + 1
            should_profile_step = (
                config.profile_steps > 0
                and local_micro_step > config.profile_warmup_steps
                and profiled_steps < config.profile_steps
            )
            if should_profile_step and active_profiler is None:
                active_profiler = start_training_profiler(config, device=device, step=step)

            if stop_requested or control_paths.stop_file.exists():
                print("Stop angefordert. Speichere Checkpoint und beende Training.")
                break

            if control_paths.pause_file.exists():
                print("Pause aktiv. Speichere Checkpoint und warte auf Resume oder Stop.")
                save_checkpoint(
                    latest_path,
                    model=model,
                    optimizer=optimizer,
                    step=completed_step,
                    train_config=config,
                    loss=last_loss,
                )
                while control_paths.pause_file.exists() and not control_paths.stop_file.exists():
                    time.sleep(2)
                if control_paths.stop_file.exists():
                    print("Stop waehrend Pause angefordert.")
                    break

            if config.ram_limit_gb is not None and current_ram_gb() > config.ram_limit_gb:
                print(
                    f"RAM-Limit erreicht ({current_ram_gb():.2f} GB > "
                    f"{config.ram_limit_gb:.2f} GB)."
                )
                break

            with profile_record(active_profiler, "aion_train/get_batch"):
                try:
                    x, y = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    x, y = next(iterator)

            scheduled_lr = compute_learning_rate(
                step=step,
                total_steps=config.steps,
                base_lr=config.learning_rate,
                min_lr=config.min_learning_rate,
                schedule=config.lr_schedule,
                warmup_steps=config.lr_warmup_steps,
                model_size=config.model.embed_dim,
            )
            set_optimizer_learning_rate(optimizer, scheduled_lr)
            with profile_record(active_profiler, "aion_train/to_device"):
                x = x.to(device)
                y = y.to(device)
            if accumulation_micro_steps == 0:
                active_accumulation_steps = gradient_accumulation_steps_for_update(
                    update_step=optimizer_update_step + 1,
                    target_steps=config.gradient_accumulation_steps,
                    warmup_steps=config.gradient_accumulation_warmup_steps,
                )
                optimizer.zero_grad(set_to_none=True)

            amp_context = (
                torch.amp.autocast(device_type=device.type, dtype=amp_settings.dtype)
                if amp_settings.enabled and amp_settings.dtype is not None
                else nullcontext()
            )
            with profile_record(active_profiler, "aion_train/forward"), amp_context:
                _, loss = training_model(x, y)
            if loss is None:
                raise RuntimeError("Training hat keinen Loss erzeugt.")
            scaled_loss = loss / active_accumulation_steps

            with profile_record(active_profiler, "aion_train/backward"):
                scaler.scale(scaled_loss).backward()
            accumulation_micro_steps += 1
            should_step_optimizer = (
                accumulation_micro_steps >= active_accumulation_steps or step == config.steps
            )
            if should_step_optimizer:
                with profile_record(active_profiler, "aion_train/optimizer_step"):
                    if config.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            training_model.parameters(),
                            config.grad_clip,
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_update_step += 1
                    accumulation_micro_steps = 0

            completed_step = step
            last_loss = float(loss.detach().cpu())
            train_step_seconds = time.time() - step_started
            train_tokens_per_second = tokens_per_second(
                training_token_plan.tokens_per_micro_step,
                train_step_seconds,
            )
            should_evaluate = (
                eval_loader is not None
                and should_step_optimizer
                and (step % config.eval_every == 0 or step == config.steps)
            )
            eval_text = ""
            eval_loss_for_metrics: float | None = None
            eval_improved = False
            if should_evaluate:
                assert eval_loader is not None
                with profile_record(active_profiler, "aion_train/evaluate"):
                    eval_loss = evaluate_loss(
                        training_model,
                        eval_loader,
                        device=device,
                        amp_settings=amp_settings,
                        max_batches=config.eval_batches,
                    )
                model.train()
                training_model.train()
                eval_improved = best_eval_loss is None or eval_loss < best_eval_loss
                if eval_improved:
                    best_eval_loss = eval_loss
                    best_eval_step = step
                    best_eval_checkpoint = best_path
                    with profile_record(active_profiler, "aion_train/save_best_checkpoint"):
                        save_checkpoint(
                            best_path,
                            model=model,
                            optimizer=optimizer,
                            step=step,
                            train_config=config,
                            loss=eval_loss,
                        )
                    print(
                        "Best-Checkpoint gespeichert: "
                        f"{best_path} step={step} eval_loss={eval_loss:.4f}"
                    )
                eval_loss_for_metrics = eval_loss
                eval_text = f" eval_loss={eval_loss:.4f} eval_ppl={format_perplexity(eval_loss)}"
                if eval_improved:
                    eval_text = f"{eval_text} best=ja"
            if step % config.log_every == 0 or step == 1 or should_evaluate:
                synchronize_if_cuda(device)
                elapsed = time.time() - started
                ram_gb = current_ram_gb()
                ram_text = f" ram={ram_gb:.2f}GB"
                if device.type == "cuda":
                    ram_text = f"{ram_text} {format_cuda_memory_summary(device)}"
                moe_text = format_moe_routing_stats(model)
                if moe_text:
                    ram_text = f"{ram_text} {moe_text}"
                moe_metrics = moe_routing_metrics(model)
                scale_progress = build_training_scale_progress(
                    training_token_plan,
                    completed_step=completed_step,
                )
                metric_event: dict[str, object] = {
                    "split": "train",
                    "step": step,
                    "loss": last_loss,
                    "learning_rate": scheduled_lr,
                    "elapsed_seconds": elapsed,
                    "ram_gb": ram_gb,
                    "train_step_seconds": train_step_seconds,
                    "train_tokens_per_second": train_tokens_per_second,
                    "gradient_accumulation_steps_active": active_accumulation_steps,
                    "gradient_accumulation_micro_step": accumulation_micro_steps,
                    "optimizer_update_step": optimizer_update_step,
                }
                metric_event.update(training_scale_progress_metrics(scale_progress))
                if eval_loss_for_metrics is not None:
                    metric_event["eval_loss"] = eval_loss_for_metrics
                    metric_event["eval_ppl"] = loss_to_perplexity(eval_loss_for_metrics)
                    metric_event["best_eval_loss"] = best_eval_loss
                    metric_event["best_eval_step"] = best_eval_step
                    metric_event["eval_improved"] = eval_improved
                    metric_event["eval_train_loss_gap"] = eval_loss_for_metrics - last_loss
                    if best_eval_checkpoint is not None:
                        metric_event["best_checkpoint"] = str(best_eval_checkpoint)
                if moe_metrics:
                    metric_event.update(moe_metrics)
                append_training_metrics(config.checkpoint_dir, metric_event)
                tensorboard_logger.add_metrics(metric_event)
                tensorboard_logger.flush()
                step_timing = format_step_timing(
                    train_step_seconds,
                    training_token_plan.tokens_per_micro_step,
                )
                print(
                    f"step={step} loss={last_loss:.4f} lr={scheduled_lr:.2e} "
                    f"elapsed={elapsed:.1f}s {format_training_scale_progress(scale_progress)}"
                    f" {step_timing}"
                    f" grad_accum={active_accumulation_steps}/"
                    f"{config.gradient_accumulation_steps}{ram_text}{eval_text}"
                )
            if step % config.save_every == 0 or step == config.steps:
                with profile_record(active_profiler, "aion_train/save_checkpoint"):
                    save_checkpoint(
                        latest_path,
                        model=model,
                        optimizer=optimizer,
                        step=step,
                        train_config=config,
                        loss=last_loss,
                    )

            if active_profiler is not None:
                active_profiler.active_steps += 1
                profiled_steps += 1
                if profiled_steps >= config.profile_steps:
                    finish_training_profiler(active_profiler, end_step=step)
                    active_profiler = None

            sleep_for_utilization_limit(config, step_started)
    finally:
        if active_profiler is not None:
            finish_training_profiler(
                active_profiler,
                end_step=max(completed_step, active_profiler.start_step),
            )
        save_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            step=completed_step,
            train_config=config,
            loss=last_loss,
        )
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
        tensorboard_logger.close()

    final_metrics: dict[str, object] = {
        "train_runtime": time.time() - started,
        "train_steps": completed_step,
        "train_loss": last_loss,
        "checkpoint": str(latest_path),
    }
    final_scale_progress = build_training_scale_progress(
        training_token_plan,
        completed_step=completed_step,
    )
    final_metrics.update(training_scale_progress_metrics(final_scale_progress))
    if best_eval_loss is not None:
        final_metrics["best_eval_loss"] = best_eval_loss
        final_metrics["best_eval_ppl"] = loss_to_perplexity(best_eval_loss)
        final_metrics["best_eval_step"] = best_eval_step
        if best_eval_checkpoint is not None:
            final_metrics["best_checkpoint"] = str(best_eval_checkpoint)
    save_training_metrics(config.checkpoint_dir, "train", final_metrics)
    results_path = training_results_path(config.checkpoint_dir, "train")
    print(f"Trainer-Ergebnisse gespeichert: {results_path}")
    evaluation_report = build_evaluation_report(
        config.checkpoint_dir,
        dataset=str(config.eval_data or config.data),
        checkpoint=latest_path,
    )
    evaluation_json, evaluation_markdown = write_evaluation_report(
        evaluation_report,
        config.checkpoint_dir,
    )
    print(f"Evaluation-Report gespeichert: {evaluation_json}")
    print(f"Evaluation-Markdown gespeichert: {evaluation_markdown}")
    mlflow_export = build_mlflow_run_export(config.checkpoint_dir)
    mlflow_json, mlflow_markdown = write_mlflow_run_export(
        mlflow_export,
        config.checkpoint_dir,
    )
    print(f"MLflow-Run-Export gespeichert: {mlflow_json}")
    print(f"MLflow-Markdown gespeichert: {mlflow_markdown}")
    dvc_export = build_dvc_stage_export(
        config.checkpoint_dir,
        data_path=config.data,
        stage_name="train",
    )
    dvc_json, dvc_markdown = write_dvc_stage_export(
        dvc_export,
        config.checkpoint_dir,
    )
    print(f"DVC-Stage-Export gespeichert: {dvc_json}")
    print(f"DVC-Markdown gespeichert: {dvc_markdown}")
    return latest_path


def make_train_config(
    *,
    data: str,
    data_start_char: int,
    data_max_chars: int | None,
    data_stride: int,
    device: str,
    steps: int,
    batch_size: int,
    context_length: int,
    checkpoint_dir: str,
    resume: str | None,
    save_every: int,
    log_every: int,
    cpu_threads: int | None,
    num_workers: int,
    data_seed: int | None = None,
    pin_memory: bool = False,
    ram_limit_gb: float | None,
    vram_fraction: float | None,
    cpu_offload_layers: int,
    step_sleep_seconds: float,
    max_steps_per_minute: float | None,
    control_dir: str,
    gradient_accumulation_steps: int,
    gradient_accumulation_warmup_steps: int = 0,
    use_moe: bool,
    num_experts: int,
    experts_per_token: int,
    num_shared_experts: int,
    moe_layer_frequency: int,
    moe_aux_loss_weight: float,
    moe_router_z_loss_weight: float,
    expert_hidden_multiplier: float,
    routed_expert_hidden_multiplier: float,
    shared_expert_hidden_multiplier: float,
    lora_rank: int = 0,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    lora_target_modules: str | tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES,
    lora_use_rslora: bool = True,
    lora_train_bias: bool = False,
    gradient_checkpointing: bool,
    mtp_depth: int,
    mtp_loss_weight: float,
    learning_rate: float,
    min_learning_rate: float | None,
    lr_warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
    lr_schedule: str = "cosine",
    optimizer: str = "adamw",
    amp: bool = True,
    amp_dtype: str = "auto",
    compile_model: bool = False,
    eval_data: str | None = None,
    eval_every: int = 0,
    eval_batches: int = 4,
    profile_steps: int = 0,
    profile_warmup_steps: int = 1,
    profile_output_dir: str = "profiles",
    profile_memory: bool = True,
    profile_with_stack: bool = False,
    profile_row_limit: int = 10,
    tensorboard: bool = False,
    tensorboard_log_dir: str | None = None,
    position_encoding: str = "rope",
    rope_theta: float = 10_000.0,
    feed_forward_variant: str = "swiglu",
    tokenizer_path: str | None = None,
) -> TrainConfig:
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps muss mindestens 1 sein.")
    if gradient_accumulation_warmup_steps < 0:
        raise ValueError("gradient_accumulation_warmup_steps darf nicht negativ sein.")
    if data_start_char < 0:
        raise ValueError("data_start_char darf nicht negativ sein.")
    if data_max_chars is not None and data_max_chars <= 0:
        raise ValueError("data_max_chars muss groesser als 0 sein.")
    resolve_data_stride(data_stride, context_length)
    if cpu_offload_layers < 0:
        raise ValueError("cpu_offload_layers darf nicht negativ sein.")
    if num_workers < 0:
        raise ValueError("num_workers darf nicht negativ sein.")
    if data_seed is not None and data_seed < 0:
        raise ValueError("data_seed darf nicht negativ sein.")
    if weight_decay < 0:
        raise ValueError("weight_decay darf nicht negativ sein.")
    if grad_clip < 0:
        raise ValueError("grad_clip darf nicht negativ sein.")
    if optimizer not in OPTIMIZER_CHOICES:
        raise ValueError(f"optimizer muss eines von {', '.join(OPTIMIZER_CHOICES)} sein.")
    if amp_dtype not in AMP_DTYPE_CHOICES:
        raise ValueError(f"amp_dtype muss eines von {', '.join(AMP_DTYPE_CHOICES)} sein.")
    if position_encoding not in POSITION_ENCODING_CHOICES:
        raise ValueError(
            f"position_encoding muss eines von {', '.join(POSITION_ENCODING_CHOICES)} sein."
        )
    if not math.isfinite(rope_theta) or rope_theta <= 0:
        raise ValueError("rope_theta muss eine positive endliche Zahl sein.")
    if feed_forward_variant not in FEED_FORWARD_VARIANT_CHOICES:
        raise ValueError(
            f"feed_forward_variant muss eines von {', '.join(FEED_FORWARD_VARIANT_CHOICES)} sein."
        )
    resolved_optimizer = optimizer
    resolved_lr_schedule = cast(LearningRateScheduleChoice, lr_schedule)
    resolved_amp_dtype = amp_dtype
    resolved_position_encoding = position_encoding
    resolved_feed_forward_variant = feed_forward_variant
    if eval_data is not None:
        if eval_every < 1:
            raise ValueError("eval_every muss mindestens 1 sein, wenn eval_data gesetzt ist.")
        if eval_batches < 1:
            raise ValueError("eval_batches muss mindestens 1 sein.")
    profile_config = TrainConfig(
        profile_steps=profile_steps,
        profile_warmup_steps=profile_warmup_steps,
        profile_row_limit=profile_row_limit,
    )
    validate_profiler_config(profile_config)

    config = TrainConfig(
        data=Path(data),
        tokenizer_path=Path(tokenizer_path) if tokenizer_path else None,
        data_start_char=data_start_char,
        data_max_chars=data_max_chars,
        data_stride=data_stride,
        device=device,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
        lr_schedule=resolved_lr_schedule,
        lr_warmup_steps=lr_warmup_steps,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        optimizer=resolved_optimizer,
        checkpoint_dir=Path(checkpoint_dir),
        resume=Path(resume) if resume else None,
        save_every=save_every,
        log_every=log_every,
        cpu_threads=cpu_threads,
        num_workers=num_workers,
        data_seed=data_seed,
        pin_memory=pin_memory,
        ram_limit_gb=ram_limit_gb,
        vram_fraction=vram_fraction,
        cpu_offload_layers=cpu_offload_layers,
        step_sleep_seconds=step_sleep_seconds,
        max_steps_per_minute=max_steps_per_minute,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_accumulation_warmup_steps=gradient_accumulation_warmup_steps,
        control_dir=Path(control_dir),
        amp=amp,
        amp_dtype=resolved_amp_dtype,
        compile_model=compile_model,
        eval_data=Path(eval_data) if eval_data else None,
        eval_every=eval_every,
        eval_batches=eval_batches,
        profile_steps=profile_steps,
        profile_warmup_steps=profile_warmup_steps,
        profile_output_dir=Path(profile_output_dir),
        profile_memory=profile_memory,
        profile_with_stack=profile_with_stack,
        profile_row_limit=profile_row_limit,
        tensorboard=tensorboard,
        tensorboard_log_dir=Path(tensorboard_log_dir) if tensorboard_log_dir else None,
    )
    config.model.context_length = context_length
    config.model.position_encoding = resolved_position_encoding
    config.model.rope_theta = rope_theta
    config.model.feed_forward_variant = resolved_feed_forward_variant
    config.model.use_moe = use_moe
    config.model.num_experts = num_experts
    config.model.experts_per_token = experts_per_token
    config.model.num_shared_experts = num_shared_experts
    config.model.moe_layer_frequency = moe_layer_frequency
    config.model.moe_aux_loss_weight = moe_aux_loss_weight
    config.model.moe_router_z_loss_weight = moe_router_z_loss_weight
    config.model.expert_hidden_multiplier = expert_hidden_multiplier
    config.model.routed_expert_hidden_multiplier = routed_expert_hidden_multiplier
    config.model.shared_expert_hidden_multiplier = shared_expert_hidden_multiplier
    config.model.lora_rank = lora_rank
    config.model.lora_alpha = lora_alpha
    config.model.lora_dropout = lora_dropout
    config.model.lora_target_modules = parse_lora_target_modules(lora_target_modules)
    config.model.lora_use_rslora = lora_use_rslora
    config.model.lora_train_bias = lora_train_bias
    config.model.gradient_checkpointing = gradient_checkpointing
    config.model.mtp_depth = mtp_depth
    config.model.mtp_loss_weight = mtp_loss_weight
    config.model.validate()
    compute_learning_rate(
        step=1,
        total_steps=max(1, steps),
        base_lr=learning_rate,
        min_lr=min_learning_rate,
        schedule=lr_schedule,
        warmup_steps=lr_warmup_steps,
        model_size=config.model.embed_dim,
    )
    return config
