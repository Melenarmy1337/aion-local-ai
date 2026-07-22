from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

DeviceChoice = str
PYDANTIC_DISTRIBUTION_NAME = "pydantic"

DEVICE_CHOICES: tuple[str, ...] = (
    "auto",
    "cpu",
    "cuda",
    "xpu",
    "auto+cpu",
    "cuda+cpu",
    "xpu+cpu",
)

OptimizerChoice = Literal["adamw", "adamw8bit"]
OPTIMIZER_CHOICES: tuple[OptimizerChoice, ...] = ("adamw", "adamw8bit")
LearningRateScheduleChoice = Literal["cosine", "transformer"]
LEARNING_RATE_SCHEDULE_CHOICES: tuple[LearningRateScheduleChoice, ...] = (
    "cosine",
    "transformer",
)
AmpDtypeChoice = Literal["auto", "float16", "bfloat16"]
AMP_DTYPE_CHOICES: tuple[AmpDtypeChoice, ...] = ("auto", "float16", "bfloat16")
PositionEncodingChoice = Literal["rope", "learned"]
POSITION_ENCODING_CHOICES: tuple[PositionEncodingChoice, ...] = ("rope", "learned")
FeedForwardVariantChoice = Literal["swiglu", "geglu", "glu", "bilinear", "gelu"]
FEED_FORWARD_VARIANT_CHOICES: tuple[FeedForwardVariantChoice, ...] = (
    "swiglu",
    "geglu",
    "glu",
    "bilinear",
    "gelu",
)
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("attn.qkv", "attn.proj")


def parse_lora_target_modules(value: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(value, str):
        targets = tuple(part.strip() for part in value.split(",") if part.strip())
    else:
        targets = tuple(part.strip() for part in value if part.strip())
    if not targets:
        raise ValueError("lora_target_modules darf nicht leer sein.")
    return targets


@dataclass(slots=True)
class ModelConfig:
    vocab_size: int = 260
    context_length: int = 256
    embed_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    use_bias: bool = True
    layer_norm_eps: float = 1e-5
    position_encoding: PositionEncodingChoice = "rope"
    rope_theta: float = 10_000.0
    feed_forward_variant: FeedForwardVariantChoice = "swiglu"
    use_moe: bool = True
    num_experts: int = 4
    experts_per_token: int = 2
    num_shared_experts: int = 1
    moe_layer_frequency: int = 1
    moe_aux_loss_weight: float = 0.01
    moe_router_z_loss_weight: float = 0.001
    expert_hidden_multiplier: float = 4.0
    routed_expert_hidden_multiplier: float = 1.0
    shared_expert_hidden_multiplier: float = 4.0
    gradient_checkpointing: bool = False
    residual_init_scaling: bool = True
    mtp_depth: int = 1
    mtp_loss_weight: float = 0.0
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    lora_use_rslora: bool = True
    lora_train_bias: bool = False

    def validate(self) -> None:
        validated = validate_model_config_data(asdict(self))
        for model_field in fields(ModelConfig):
            setattr(self, model_field.name, getattr(validated, model_field.name))


@dataclass(slots=True)
class TrainConfig:
    data: Path = Path("data/sample.txt")
    tokenizer_path: Path | None = None
    data_start_char: int = 0
    data_max_chars: int | None = None
    data_stride: int = 1
    checkpoint_dir: Path = Path("checkpoints")
    batch_size: int = 16
    steps: int = 500
    learning_rate: float = 3e-4
    min_learning_rate: float | None = None
    lr_schedule: LearningRateScheduleChoice = "cosine"
    lr_warmup_steps: int = 0
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    optimizer: OptimizerChoice = "adamw"
    log_every: int = 10
    save_every: int = 100
    seed: int = 1337
    data_seed: int | None = None
    device: DeviceChoice = "auto"
    amp: bool = True
    amp_dtype: AmpDtypeChoice = "auto"
    compile_model: bool = False
    eval_data: Path | None = None
    eval_every: int = 0
    eval_batches: int = 4
    profile_steps: int = 0
    profile_warmup_steps: int = 1
    profile_output_dir: Path = Path("profiles")
    profile_memory: bool = True
    profile_with_stack: bool = False
    profile_row_limit: int = 10
    tensorboard: bool = False
    tensorboard_log_dir: Path | None = None
    resume: Path | None = None
    control_dir: Path = Path("control")
    pause_file: Path | None = None
    stop_file: Path | None = None
    cpu_threads: int | None = None
    num_workers: int = 0
    pin_memory: bool = False
    ram_limit_gb: float | None = None
    vram_fraction: float | None = None
    cpu_offload_layers: int = 0
    step_sleep_seconds: float = 0.0
    max_steps_per_minute: float | None = None
    gradient_accumulation_steps: int = 1
    gradient_accumulation_warmup_steps: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["data"] = str(self.data)
        data["tokenizer_path"] = str(self.tokenizer_path) if self.tokenizer_path else None
        data["checkpoint_dir"] = str(self.checkpoint_dir)
        data["eval_data"] = str(self.eval_data) if self.eval_data else None
        data["profile_output_dir"] = str(self.profile_output_dir)
        data["tensorboard_log_dir"] = (
            str(self.tensorboard_log_dir) if self.tensorboard_log_dir else None
        )
        data["resume"] = str(self.resume) if self.resume else None
        data["control_dir"] = str(self.control_dir)
        data["pause_file"] = str(self.pause_file) if self.pause_file else None
        data["stop_file"] = str(self.stop_file) if self.stop_file else None
        return data


class ModelConfigSchema(BaseModel):
    """Pydantic v2 schema for Aion model configuration validation."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    vocab_size: int = Field(default=260, ge=8)
    context_length: int = Field(default=256, gt=1)
    embed_dim: int = Field(default=256, gt=0)
    num_layers: int = Field(default=6, ge=1)
    num_heads: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    use_bias: bool = True
    layer_norm_eps: float = Field(default=1e-5, gt=0.0)
    position_encoding: PositionEncodingChoice = "rope"
    rope_theta: float = Field(default=10_000.0, gt=0.0)
    feed_forward_variant: FeedForwardVariantChoice = "swiglu"
    use_moe: bool = True
    num_experts: int = Field(default=4, ge=1)
    experts_per_token: int = Field(default=2, ge=1)
    num_shared_experts: int = Field(default=1, ge=0)
    moe_layer_frequency: int = Field(default=1, ge=1)
    moe_aux_loss_weight: float = Field(default=0.01, ge=0.0)
    moe_router_z_loss_weight: float = Field(default=0.001, ge=0.0)
    expert_hidden_multiplier: float = Field(default=4.0, gt=0.0)
    routed_expert_hidden_multiplier: float = Field(default=1.0, gt=0.0)
    shared_expert_hidden_multiplier: float = Field(default=4.0, gt=0.0)
    gradient_checkpointing: bool = False
    residual_init_scaling: bool = True
    mtp_depth: int = Field(default=1, ge=1)
    mtp_loss_weight: float = Field(default=0.0, ge=0.0)
    lora_rank: int = Field(default=0, ge=0)
    lora_alpha: float = Field(default=16.0, gt=0.0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    lora_target_modules: tuple[str, ...] = Field(default=DEFAULT_LORA_TARGET_MODULES)
    lora_use_rslora: bool = True
    lora_train_bias: bool = False

    @field_validator("lora_target_modules", mode="before")
    @classmethod
    def _normalize_lora_target_modules(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, str):
            return parse_lora_target_modules(value)
        if isinstance(value, list | tuple):
            if not all(isinstance(item, str) for item in value):
                raise ValueError("lora_target_modules darf nur Strings enthalten.")
            return parse_lora_target_modules(tuple(value))
        raise ValueError("lora_target_modules muss String, Liste oder Tuple sein.")

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> Self:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim muss durch num_heads teilbar sein.")
        head_dim = self.embed_dim // self.num_heads
        if self.position_encoding == "rope" and head_dim % 2 != 0:
            raise ValueError("RoPE braucht eine gerade head_dim.")
        if self.experts_per_token > self.num_experts:
            raise ValueError("experts_per_token muss zwischen 1 und num_experts liegen.")
        return self


MODEL_CONFIG_ADAPTER: TypeAdapter[ModelConfigSchema] = TypeAdapter(ModelConfigSchema)


def validate_model_config_data(data: Mapping[str, object]) -> ModelConfig:
    """Validate raw model config data with Pydantic and return a ModelConfig."""

    try:
        validated = MODEL_CONFIG_ADAPTER.validate_python(dict(data), strict=True)
    except ValidationError as exc:
        raise ValueError(_format_pydantic_errors("model_config", exc)) from exc
    return ModelConfig(**validated.model_dump(mode="python"))


def model_config_json_schema() -> dict[str, Any]:
    """Return the JSON Schema for Aion's model configuration."""

    return ModelConfigSchema.model_json_schema()


def format_model_config_schema_summary() -> str:
    """Format Pydantic model-config schema status for doctor and GUI output."""

    schema = model_config_json_schema()
    properties = schema.get("properties", {})
    version = _installed_pydantic_version()
    return "\n".join(
        [
            "Pydantic Config Schema:",
            f"Distribution: {PYDANTIC_DISTRIBUTION_NAME}",
            f"Installiert: {'ja' if version else 'nein'}",
            f"Version: {version or 'nicht gefunden'}",
            "Validierung: BaseModel + TypeAdapter, strict=True, extra=forbid",
            f"ModelConfig-Felder: {len(properties) if isinstance(properties, dict) else 0}",
            "JSON Schema: ja",
            "Cross-Field-Regeln: embed_dim%num_heads, RoPE head_dim gerade, "
            "experts_per_token<=num_experts",
        ]
    )


def _installed_pydantic_version() -> str | None:
    try:
        return metadata.version(PYDANTIC_DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return None


def _format_pydantic_errors(context: str, exc: ValidationError) -> str:
    messages = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or context
        messages.append(f"{location}: {error.get('msg', 'ungueltiger Wert')}")
    return f"{context} ungueltig: " + "; ".join(messages)
