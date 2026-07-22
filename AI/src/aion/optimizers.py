from __future__ import annotations

import importlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import torch

from aion.config import OPTIMIZER_CHOICES, OptimizerChoice

ADAMW_BETAS = (0.9, 0.95)


@dataclass(frozen=True, slots=True)
class OptimizerRegularizationReport:
    """Observable regularization contract for one optimizer instance."""

    optimizer_choice: OptimizerChoice
    optimizer_name: str
    decoupled_weight_decay: bool
    parameter_groups: int
    parameters_total: int
    parameters_with_weight_decay: int
    parameters_without_weight_decay: int
    learning_rates: tuple[float, ...]
    weight_decays: tuple[float, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer_choice,
            "optimizer_name": self.optimizer_name,
            "decoupled_weight_decay": self.decoupled_weight_decay,
            "parameter_groups": self.parameter_groups,
            "parameters_total": self.parameters_total,
            "parameters_with_weight_decay": self.parameters_with_weight_decay,
            "parameters_without_weight_decay": self.parameters_without_weight_decay,
            "learning_rates": list(self.learning_rates),
            "weight_decays": list(self.weight_decays),
        }


def optimizer_display_name(choice: OptimizerChoice) -> str:
    if choice == "adamw":
        return "AdamW (torch)"
    if choice == "adamw8bit":
        return "AdamW 8-bit (bitsandbytes)"
    raise ValueError(f"Unbekannter Optimizer: {choice}")


def _load_bitsandbytes() -> Any:
    try:
        return importlib.import_module("bitsandbytes")
    except Exception as exc:
        raise RuntimeError(
            "Optimizer adamw8bit wurde gewaehlt, aber bitsandbytes ist in dieser "
            "Runtime nicht nutzbar. Installiere das optionale Paket passend zu "
            "deinem CUDA/Backend oder waehle optimizer=adamw."
        ) from exc


def create_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    *,
    optimizer_choice: OptimizerChoice,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    params = list(parameters)
    if optimizer_choice not in OPTIMIZER_CHOICES:
        raise ValueError("optimizer muss eines von " + ", ".join(OPTIMIZER_CHOICES) + " sein.")
    if optimizer_choice == "adamw":
        return torch.optim.AdamW(
            params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=ADAMW_BETAS,
        )

    bnb = _load_bitsandbytes()
    bnb_optim = getattr(bnb, "optim", None)
    optimizer_cls = getattr(bnb_optim, "AdamW8bit", None)
    if optimizer_cls is None:
        raise RuntimeError(
            "bitsandbytes ist installiert, stellt aber optim.AdamW8bit nicht bereit. "
            "Aktualisiere bitsandbytes oder waehle optimizer=adamw."
        )
    optimizer = optimizer_cls(
        params,
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=ADAMW_BETAS,
    )
    return cast(torch.optim.Optimizer, optimizer)


def build_optimizer_regularization_report(
    optimizer: torch.optim.Optimizer,
    optimizer_choice: OptimizerChoice,
) -> OptimizerRegularizationReport:
    """Summarize whether regularization is decoupled and where it is applied."""

    if optimizer_choice not in OPTIMIZER_CHOICES:
        raise ValueError("optimizer muss eines von " + ", ".join(OPTIMIZER_CHOICES) + " sein.")

    parameters_total = 0
    parameters_with_weight_decay = 0
    parameters_without_weight_decay = 0
    learning_rates: set[float] = set()
    weight_decays: set[float] = set()
    for group in optimizer.param_groups:
        group_params = [param for param in group.get("params", []) if param is not None]
        group_param_count = sum(int(param.numel()) for param in group_params)
        parameters_total += group_param_count
        learning_rates.add(float(group.get("lr", 0.0)))
        weight_decay = float(group.get("weight_decay", 0.0))
        weight_decays.add(weight_decay)
        if weight_decay > 0.0:
            parameters_with_weight_decay += group_param_count
        else:
            parameters_without_weight_decay += group_param_count

    return OptimizerRegularizationReport(
        optimizer_choice=optimizer_choice,
        optimizer_name=optimizer_display_name(optimizer_choice),
        decoupled_weight_decay=optimizer_choice in {"adamw", "adamw8bit"},
        parameter_groups=len(optimizer.param_groups),
        parameters_total=parameters_total,
        parameters_with_weight_decay=parameters_with_weight_decay,
        parameters_without_weight_decay=parameters_without_weight_decay,
        learning_rates=tuple(sorted(learning_rates)),
        weight_decays=tuple(sorted(weight_decays)),
    )


def format_optimizer_regularization(report: OptimizerRegularizationReport) -> str:
    """Format the AdamW/weight-decay contract for training logs."""

    decoupled = "ja" if report.decoupled_weight_decay else "nein"
    lrs = ",".join(f"{value:.3g}" for value in report.learning_rates)
    decays = ",".join(f"{value:.3g}" for value in report.weight_decays)
    return (
        "Optimizer-Regularisierung: "
        f"decoupled_weight_decay={decoupled} "
        f"groups={report.parameter_groups} "
        f"params_total={report.parameters_total:,} "
        f"params_decay={report.parameters_with_weight_decay:,} "
        f"params_no_decay={report.parameters_without_weight_decay:,} "
        f"lr={lrs or '-'} "
        f"weight_decay={decays or '-'}"
    )


def bitsandbytes_runtime_summary() -> str:
    try:
        bnb = importlib.import_module("bitsandbytes")
    except Exception as exc:
        return (
            "bitsandbytes: nicht nutzbar "
            f"({exc.__class__.__name__}: {exc}). "
            "AdamW 8-bit bleibt aus; Standard ist torch AdamW."
        )
    version = getattr(bnb, "__version__", "unbekannt")
    has_adamw8bit = hasattr(getattr(bnb, "optim", None), "AdamW8bit")
    status = "AdamW8bit verfuegbar" if has_adamw8bit else "AdamW8bit fehlt"
    return f"bitsandbytes: {version} ({status})"
