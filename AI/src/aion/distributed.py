from __future__ import annotations

import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class DistributedEnvironment:
    """Small torchrun/DDP environment snapshot.

    Aion does not silently run multiple independent training processes against
    one checkpoint. Detecting the environment early keeps future DDP work safe.
    """

    rank: int
    local_rank: int
    world_size: int

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    def describe(self) -> str:
        if not self.enabled:
            return "single process"
        return (
            "distributed "
            f"rank={self.rank} local_rank={self.local_rank} world_size={self.world_size}"
        )


def _parse_env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Ungueltige Distributed-Umgebungsvariable {name}={raw_value!r}") from exc


def distributed_environment_from_env() -> DistributedEnvironment:
    environment = DistributedEnvironment(
        rank=_parse_env_int("RANK", 0),
        local_rank=_parse_env_int("LOCAL_RANK", 0),
        world_size=_parse_env_int("WORLD_SIZE", 1),
    )
    validate_distributed_environment(environment)
    return environment


def validate_distributed_environment(environment: DistributedEnvironment) -> None:
    if environment.world_size < 1:
        raise ValueError("WORLD_SIZE muss mindestens 1 sein.")
    if environment.rank < 0:
        raise ValueError("RANK darf nicht negativ sein.")
    if environment.local_rank < 0:
        raise ValueError("LOCAL_RANK darf nicht negativ sein.")
    if environment.rank >= environment.world_size:
        raise ValueError(
            f"RANK muss kleiner als WORLD_SIZE sein ({environment.rank} >= "
            f"{environment.world_size})."
        )


def distributed_environment_as_dict(
    environment: DistributedEnvironment | None = None,
) -> dict[str, int | bool | str]:
    resolved = environment or distributed_environment_from_env()
    return {
        **asdict(resolved),
        "enabled": resolved.enabled,
        "is_main_process": resolved.is_main_process,
        "description": resolved.describe(),
    }


def torch_distributed_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    distributed = getattr(torch, "distributed", None)
    try:
        return bool(distributed and distributed.is_available())
    except Exception:
        return False


def ddp_readiness_summary(environment: DistributedEnvironment | None = None) -> str:
    """Summarize whether the current process looks like a safe DDP launch."""

    resolved = environment or distributed_environment_from_env()
    lines: list[str] = [
        f"Distributed: {resolved.describe()}",
        f"torch.distributed verfuegbar: {torch_distributed_available()}",
    ]
    if resolved.enabled:
        lines.append("Aion DDP-Training: blockiert bis rank-sichere Umsetzung fertig ist")
    else:
        lines.append("Aion DDP-Training: nicht aktiv, Single-Process-Pfad")
    lines.append(
        "DDP-Datenregel: spaeter DistributedSampler nutzen, damit Ranks "
        "nicht dieselben Batches trainieren"
    )
    return "\n".join(lines)


def require_single_process_training(environment: DistributedEnvironment) -> None:
    """Prevent accidental checkpoint corruption when launched through torchrun.

    Real DDP needs one process group, one model replica per process, synchronized
    gradients and rank-aware checkpointing. Until that complete path exists,
    Aion trains in exactly one process.
    """

    if not environment.enabled:
        return
    raise RuntimeError(
        "Torchrun/DDP-Umgebung erkannt "
        f"({environment.describe()}). Aion blockiert diesen Lauf, damit nicht mehrere "
        "unkoordinierte Prozesse denselben Checkpoint schreiben. Nutze aktuell einen "
        "einzelnen Trainingsprozess; echtes DDP/FSDP wird als separater, rank-sicherer "
        "Trainingspfad umgesetzt."
    )
