from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainingTokenPlan:
    """Token accounting for a configured training run, including resume work."""

    start_step: int
    target_step: int
    additional_micro_steps: int
    additional_optimizer_steps: int
    tokens_per_micro_step: int
    gradient_accumulation_steps: int
    gradient_accumulation_warmup_steps: int
    additional_tokens: int
    target_tokens: int
    dataset_tokens: int
    estimated_dataset_passes: float
    total_parameters: int
    active_parameters_per_token: int
    target_tokens_per_total_parameter: float
    target_tokens_per_active_parameter: float


def gradient_accumulation_steps_for_update(
    *,
    update_step: int,
    target_steps: int,
    warmup_steps: int,
) -> int:
    """Return the active micro-batch count for one optimizer update."""

    if update_step < 1:
        raise ValueError("update_step muss mindestens 1 sein.")
    if target_steps < 1:
        raise ValueError("target_steps muss mindestens 1 sein.")
    if warmup_steps < 0:
        raise ValueError("warmup_steps darf nicht negativ sein.")
    if target_steps == 1 or warmup_steps <= 0:
        return target_steps
    if warmup_steps == 1 or update_step >= warmup_steps:
        return target_steps

    progress = (update_step - 1) / max(1, warmup_steps - 1)
    return max(1, min(target_steps, 1 + math.floor((target_steps - 1) * progress)))


def estimate_optimizer_steps_for_micro_steps(
    *,
    micro_steps: int,
    target_accumulation_steps: int,
    warmup_steps: int,
    completed_optimizer_steps: int = 0,
) -> int:
    """Estimate optimizer updates, counting a final partial accumulation window."""

    if micro_steps < 0:
        raise ValueError("micro_steps darf nicht negativ sein.")
    if target_accumulation_steps < 1:
        raise ValueError("target_accumulation_steps muss mindestens 1 sein.")
    if warmup_steps < 0:
        raise ValueError("warmup_steps darf nicht negativ sein.")
    if completed_optimizer_steps < 0:
        raise ValueError("completed_optimizer_steps darf nicht negativ sein.")

    remaining = micro_steps
    optimizer_steps = 0
    while remaining > 0:
        update_step = completed_optimizer_steps + optimizer_steps + 1
        optimizer_steps += 1
        remaining -= gradient_accumulation_steps_for_update(
            update_step=update_step,
            target_steps=target_accumulation_steps,
            warmup_steps=warmup_steps,
        )
    return optimizer_steps


@dataclass(frozen=True, slots=True)
class TrainingScaleProgress:
    """Observed token exposure for the current invocation of a training plan."""

    completed_micro_steps: int
    planned_micro_steps: int
    run_tokens_seen: int
    run_token_progress: float
    run_tokens_per_total_parameter: float
    run_tokens_per_active_parameter: float


def build_training_token_plan(
    *,
    start_step: int,
    target_step: int,
    batch_size: int,
    context_length: int,
    gradient_accumulation_steps: int,
    gradient_accumulation_warmup_steps: int = 0,
    completed_optimizer_steps: int = 0,
    dataset_tokens: int,
    total_parameters: int,
    active_parameters_per_token: int,
) -> TrainingTokenPlan:
    """Summarize planned token exposure without assuming a universal target ratio."""

    if start_step < 1:
        raise ValueError("start_step muss mindestens 1 sein.")
    if target_step < 0:
        raise ValueError("target_step darf nicht negativ sein.")
    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein.")
    if context_length < 1:
        raise ValueError("context_length muss mindestens 1 sein.")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps muss mindestens 1 sein.")
    if gradient_accumulation_warmup_steps < 0:
        raise ValueError("gradient_accumulation_warmup_steps darf nicht negativ sein.")
    if completed_optimizer_steps < 0:
        raise ValueError("completed_optimizer_steps darf nicht negativ sein.")
    if dataset_tokens < 1:
        raise ValueError("dataset_tokens muss mindestens 1 sein.")
    if total_parameters < 1:
        raise ValueError("total_parameters muss mindestens 1 sein.")
    if active_parameters_per_token < 1:
        raise ValueError("active_parameters_per_token muss mindestens 1 sein.")

    tokens_per_micro_step = batch_size * context_length
    additional_micro_steps = max(0, target_step - start_step + 1)
    additional_tokens = additional_micro_steps * tokens_per_micro_step
    target_tokens = target_step * tokens_per_micro_step
    return TrainingTokenPlan(
        start_step=start_step,
        target_step=target_step,
        additional_micro_steps=additional_micro_steps,
        additional_optimizer_steps=estimate_optimizer_steps_for_micro_steps(
            micro_steps=additional_micro_steps,
            target_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=gradient_accumulation_warmup_steps,
            completed_optimizer_steps=completed_optimizer_steps,
        ),
        tokens_per_micro_step=tokens_per_micro_step,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_accumulation_warmup_steps=gradient_accumulation_warmup_steps,
        additional_tokens=additional_tokens,
        target_tokens=target_tokens,
        dataset_tokens=dataset_tokens,
        estimated_dataset_passes=additional_tokens / dataset_tokens,
        total_parameters=total_parameters,
        active_parameters_per_token=active_parameters_per_token,
        target_tokens_per_total_parameter=target_tokens / total_parameters,
        target_tokens_per_active_parameter=target_tokens / active_parameters_per_token,
    )


def build_training_scale_progress(
    plan: TrainingTokenPlan,
    *,
    completed_step: int,
) -> TrainingScaleProgress:
    """Report actual token exposure for this invocation without guessing prior runs."""

    completed_micro_steps = min(
        plan.additional_micro_steps,
        max(0, completed_step - plan.start_step + 1),
    )
    run_tokens_seen = completed_micro_steps * plan.tokens_per_micro_step
    run_token_progress = run_tokens_seen / plan.additional_tokens if plan.additional_tokens else 0.0
    return TrainingScaleProgress(
        completed_micro_steps=completed_micro_steps,
        planned_micro_steps=plan.additional_micro_steps,
        run_tokens_seen=run_tokens_seen,
        run_token_progress=run_token_progress,
        run_tokens_per_total_parameter=run_tokens_seen / plan.total_parameters,
        run_tokens_per_active_parameter=(run_tokens_seen / plan.active_parameters_per_token),
    )


def training_scale_progress_metrics(progress: TrainingScaleProgress) -> dict[str, float | int]:
    """Return scalar names shared by JSONL results and TensorBoard."""

    return {
        "run_tokens_seen": progress.run_tokens_seen,
        "run_token_progress": progress.run_token_progress,
        "run_tokens_per_total_parameter": progress.run_tokens_per_total_parameter,
        "run_tokens_per_active_parameter": progress.run_tokens_per_active_parameter,
    }


def format_training_token_plan(plan: TrainingTokenPlan) -> str:
    """Format a concise Chinchilla-inspired planning report for the training log."""

    return (
        "Trainings-Tokenplan: "
        f"run_tokens={plan.additional_tokens:,} target_tokens={plan.target_tokens:,} "
        f"tokens_micro_step={plan.tokens_per_micro_step:,} "
        f"micro_steps={plan.additional_micro_steps:,} "
        f"optimizer_steps~={plan.additional_optimizer_steps:,} "
        f"grad_accum={plan.gradient_accumulation_steps} "
        f"grad_accum_warmup={plan.gradient_accumulation_warmup_steps} "
        f"dataset_tokens={plan.dataset_tokens:,} "
        f"run_dataset_passes~={plan.estimated_dataset_passes:.2f} "
        f"tokens_per_param_total={plan.target_tokens_per_total_parameter:.2f} "
        f"tokens_per_param_active={plan.target_tokens_per_active_parameter:.2f}"
    )


def format_training_scale_progress(progress: TrainingScaleProgress) -> str:
    """Format current observed token exposure for concise training logs."""

    return (
        f"tokens_run={progress.run_tokens_seen:,} "
        f"run_progress={progress.run_token_progress:.1%} "
        f"tokens_per_param_total={progress.run_tokens_per_total_parameter:.2f} "
        f"tokens_per_param_active={progress.run_tokens_per_active_parameter:.2f}"
    )
