import json
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from aion.checkpoint import safetensors_path_for_checkpoint
from aion.config import ModelConfig, TrainConfig
from aion.data import resolve_data_stride
from aion.hardware import DevicePlacement
from aion.train import (
    align_optimizer_state_devices,
    all_training_results_path,
    append_training_metrics,
    best_checkpoint_path,
    build_data_generator,
    build_training_recipe,
    compute_learning_rate,
    configure_resource_limits,
    dataloader_pin_memory_enabled,
    disable_unsafe_activation_checkpointing,
    evaluate_loss,
    format_perplexity,
    format_step_timing,
    infer_recipe_training_stage,
    infer_training_workflow,
    json_safe_metrics,
    load_existing_best_eval_state,
    loss_to_perplexity,
    make_train_config,
    profiler_activities_for_device,
    resolve_amp_settings,
    save_training_metrics,
    save_training_recipe,
    tokens_per_second,
    torch_compile_skip_reason,
    train,
    training_metrics_history_path,
    training_profile_paths,
    training_recipe_path,
    training_results_path,
    validate_profiler_config,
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


def test_vram_fraction_validates_before_device_specific_limit() -> None:
    config = TrainConfig(vram_fraction=1.5)

    with pytest.raises(ValueError, match="vram-fraction"):
        configure_resource_limits(config, torch.device("cpu"))


def test_vram_fraction_is_transparent_on_non_cuda(capsys: pytest.CaptureFixture[str]) -> None:
    config = TrainConfig(vram_fraction=0.5)

    configure_resource_limits(config, torch.device("cpu"))

    assert "nur fuer CUDA" in capsys.readouterr().out


def test_vram_fraction_sets_cuda_memory_fraction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[float, str]] = []
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: calls.append((fraction, str(device))),
    )
    config = TrainConfig(vram_fraction=0.7)

    configure_resource_limits(config, torch.device("cuda:0"))

    assert calls == [(0.7, "cuda:0")]
    assert "CUDA VRAM-Limit" in capsys.readouterr().out


def test_training_profile_paths_are_stable() -> None:
    summary_path, trace_path = training_profile_paths(Path("profiles"), 7, 9)

    assert summary_path == Path("profiles/train_steps_000007_to_000009_summary.txt")
    assert trace_path == Path("profiles/train_steps_000007_to_000009_trace.json")


def test_training_recipe_path_is_stable() -> None:
    assert training_recipe_path(Path("runs/test")) == Path("runs/test/training_recipe.json")


def test_training_recipe_captures_effective_config(tmp_path: Path) -> None:
    config = TrainConfig(
        data=Path("data/train.txt"),
        checkpoint_dir=tmp_path,
        resume=Path("models/base/checkpoints/latest.pt"),
        model=ModelConfig(lora_rank=4),
    )

    recipe = build_training_recipe(config, data_stride_effective=128)
    path = save_training_recipe(tmp_path, recipe)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert path == tmp_path / "training_recipe.json"
    assert payload["format"] == "aion-training-recipe"
    assert payload["workflow"] == "lora-finetuning"
    assert Path(payload["train_config"]["data"]) == Path("data/train.txt")
    assert payload["train_config"]["model"]["lora_rank"] == 4
    assert payload["derived"]["data_stride_effective"] == 128
    assert payload["derived"]["training_stage"] == "custom"


def test_infer_training_workflow_distinguishes_resume_modes() -> None:
    assert infer_training_workflow(TrainConfig()) == "pretraining"
    assert infer_training_workflow(TrainConfig(resume=Path("latest.pt"))) == (
        "continued-pretraining"
    )
    assert (
        infer_training_workflow(
            TrainConfig(resume=Path("latest.pt"), model=ModelConfig(lora_rank=8))
        )
        == "lora-finetuning"
    )


def test_infer_recipe_training_stage_is_conservative() -> None:
    assert infer_recipe_training_stage("pretraining") == "pretraining"
    assert infer_recipe_training_stage("continued-pretraining") == "pretraining"
    assert infer_recipe_training_stage("lora-finetuning") == "custom"


def test_training_token_plan_accounts_for_resume_and_gradient_accumulation() -> None:
    plan = build_training_token_plan(
        start_step=3,
        target_step=10,
        batch_size=4,
        context_length=128,
        gradient_accumulation_steps=2,
        dataset_tokens=2_048,
        total_parameters=256,
        active_parameters_per_token=64,
    )

    assert plan.additional_micro_steps == 8
    assert plan.additional_optimizer_steps == 4
    assert plan.additional_tokens == 4_096
    assert plan.target_tokens == 5_120
    assert plan.estimated_dataset_passes == 2.0
    assert plan.target_tokens_per_total_parameter == 20.0
    assert plan.target_tokens_per_active_parameter == 80.0
    assert "tokens_per_param_active=80.00" in format_training_token_plan(plan)


def test_gradient_accumulation_warmup_ramps_effective_micro_batches() -> None:
    active_steps = [
        gradient_accumulation_steps_for_update(
            update_step=update_step,
            target_steps=4,
            warmup_steps=4,
        )
        for update_step in range(1, 6)
    ]

    assert active_steps == [1, 2, 3, 4, 4]


def test_training_token_plan_counts_accumulation_warmup_optimizer_steps() -> None:
    plan = build_training_token_plan(
        start_step=1,
        target_step=10,
        batch_size=2,
        context_length=16,
        gradient_accumulation_steps=4,
        gradient_accumulation_warmup_steps=4,
        dataset_tokens=1_000,
        total_parameters=100,
        active_parameters_per_token=50,
    )

    assert (
        estimate_optimizer_steps_for_micro_steps(
            micro_steps=10,
            target_accumulation_steps=4,
            warmup_steps=4,
        )
        == 4
    )
    assert plan.additional_optimizer_steps == 4
    assert "grad_accum=4" in format_training_token_plan(plan)
    assert "grad_accum_warmup=4" in format_training_token_plan(plan)


def test_training_token_plan_continues_accumulation_warmup_after_resume() -> None:
    plan = build_training_token_plan(
        start_step=11,
        target_step=14,
        batch_size=2,
        context_length=16,
        gradient_accumulation_steps=4,
        gradient_accumulation_warmup_steps=4,
        completed_optimizer_steps=4,
        dataset_tokens=1_000,
        total_parameters=100,
        active_parameters_per_token=50,
    )

    assert (
        estimate_optimizer_steps_for_micro_steps(
            micro_steps=4,
            target_accumulation_steps=4,
            warmup_steps=4,
            completed_optimizer_steps=4,
        )
        == 1
    )
    assert plan.additional_optimizer_steps == 1


def test_training_scale_progress_tracks_only_the_current_invocation() -> None:
    plan = build_training_token_plan(
        start_step=3,
        target_step=10,
        batch_size=4,
        context_length=128,
        gradient_accumulation_steps=2,
        dataset_tokens=2_048,
        total_parameters=256,
        active_parameters_per_token=64,
    )

    progress = build_training_scale_progress(plan, completed_step=5)

    assert progress.completed_micro_steps == 3
    assert progress.planned_micro_steps == 8
    assert progress.run_tokens_seen == 1_536
    assert progress.run_token_progress == 0.375
    assert progress.run_tokens_per_total_parameter == 6.0
    assert progress.run_tokens_per_active_parameter == 24.0
    assert training_scale_progress_metrics(progress)["run_tokens_seen"] == 1_536
    assert "run_progress=37.5%" in format_training_scale_progress(progress)


def test_training_scale_progress_clamps_to_the_planned_run() -> None:
    plan = build_training_token_plan(
        start_step=3,
        target_step=4,
        batch_size=2,
        context_length=10,
        gradient_accumulation_steps=1,
        dataset_tokens=100,
        total_parameters=20,
        active_parameters_per_token=10,
    )

    before_run = build_training_scale_progress(plan, completed_step=2)
    after_run = build_training_scale_progress(plan, completed_step=99)

    assert before_run.run_tokens_seen == 0
    assert after_run.completed_micro_steps == 2
    assert after_run.run_tokens_seen == 40
    assert after_run.run_token_progress == 1.0


def test_make_train_config_maps_runtime_options() -> None:
    config = make_train_config(
        data="data/sample.txt",
        tokenizer_path=None,
        data_start_char=0,
        data_max_chars=None,
        data_stride=1,
        device="cpu",
        steps=2,
        batch_size=1,
        context_length=32,
        checkpoint_dir="checkpoints",
        resume=None,
        save_every=100,
        log_every=10,
        cpu_threads=None,
        num_workers=0,
        ram_limit_gb=None,
        vram_fraction=None,
        cpu_offload_layers=0,
        step_sleep_seconds=0,
        max_steps_per_minute=None,
        control_dir="control",
        gradient_accumulation_steps=1,
        gradient_accumulation_warmup_steps=3,
        use_moe=True,
        num_experts=2,
        experts_per_token=1,
        num_shared_experts=0,
        moe_layer_frequency=1,
        moe_aux_loss_weight=0.01,
        moe_router_z_loss_weight=0.001,
        expert_hidden_multiplier=4.0,
        routed_expert_hidden_multiplier=1.0,
        shared_expert_hidden_multiplier=4.0,
        gradient_checkpointing=False,
        mtp_depth=1,
        mtp_loss_weight=0.0,
        learning_rate=3e-4,
        min_learning_rate=None,
        lr_warmup_steps=4,
        lr_schedule="transformer",
        weight_decay=0.1,
        grad_clip=1.0,
        tensorboard=True,
        tensorboard_log_dir="models/test/tensorboard",
    )

    assert config.tensorboard
    assert config.lr_schedule == "transformer"
    assert config.lr_warmup_steps == 4
    assert config.gradient_accumulation_warmup_steps == 3
    assert config.tensorboard_log_dir == Path("models/test/tensorboard")
    assert Path(str(config.as_dict()["tensorboard_log_dir"])) == Path("models/test/tensorboard")


def test_training_metrics_paths_are_stable() -> None:
    output_dir = Path("checkpoints")

    assert training_metrics_history_path(output_dir) == Path("checkpoints/trainer_metrics.jsonl")
    assert training_results_path(output_dir, "train") == Path("checkpoints/train_results.json")
    assert all_training_results_path(output_dir) == Path("checkpoints/all_results.json")


def test_build_data_generator_is_reproducible() -> None:
    first = build_data_generator(2026)
    second = build_data_generator(2026)

    assert first is not None
    assert second is not None
    assert torch.equal(torch.rand(4, generator=first), torch.rand(4, generator=second))
    assert build_data_generator(None) is None


def test_dataloader_pin_memory_only_activates_on_cuda() -> None:
    assert dataloader_pin_memory_enabled(
        TrainConfig(pin_memory=True),
        torch.device("cuda:0"),
    )
    assert not dataloader_pin_memory_enabled(
        TrainConfig(pin_memory=True),
        torch.device("cpu"),
    )
    assert not dataloader_pin_memory_enabled(
        TrainConfig(pin_memory=False),
        torch.device("cuda:0"),
    )


def test_json_safe_metrics_handles_non_finite_values() -> None:
    metrics = json_safe_metrics({"loss": 1.0, "eval_ppl": math.inf})

    assert metrics == {"loss": 1.0, "eval_ppl": "inf"}


def test_step_timing_reports_tokens_per_second() -> None:
    assert tokens_per_second(128, 0.5) == pytest.approx(256.0)
    assert math.isinf(tokens_per_second(128, 0.0))
    assert format_step_timing(0.5, 128) == "step_ms=500.0 tok_s=256.0"


def test_tokens_per_second_rejects_negative_tokens() -> None:
    with pytest.raises(ValueError, match="tokens"):
        tokens_per_second(-1, 1.0)


def test_append_training_metrics_writes_jsonl(tmp_path: Path) -> None:
    path = append_training_metrics(
        tmp_path,
        {"split": "train", "step": 1, "loss": 2.5},
    )

    assert path == tmp_path / "trainer_metrics.jsonl"
    assert path.read_text(encoding="utf-8").strip() == (
        '{"loss": 2.5, "split": "train", "step": 1}'
    )


def test_save_training_metrics_writes_split_and_combined_results(tmp_path: Path) -> None:
    split_path = save_training_metrics(
        tmp_path,
        "train",
        {"train_loss": 1.25, "train_steps": 3},
    )

    assert split_path == tmp_path / "train_results.json"
    assert '"train_loss": 1.25' in split_path.read_text(encoding="utf-8")
    combined = all_training_results_path(tmp_path).read_text(encoding="utf-8")
    assert '"train_steps": 3' in combined


def test_train_writes_best_checkpoint_when_eval_improves(tmp_path: Path) -> None:
    train_data = tmp_path / "train.txt"
    eval_data = tmp_path / "eval.txt"
    corpus = "Aion trainiert ein kleines Testmodell fuer Best-Checkpoint-Eval. " * 20
    train_data.write_text(corpus, encoding="utf-8")
    eval_data.write_text(corpus, encoding="utf-8")
    checkpoint_dir = tmp_path / "checkpoints"
    config = TrainConfig(
        data=train_data,
        eval_data=eval_data,
        eval_every=1,
        eval_batches=1,
        checkpoint_dir=checkpoint_dir,
        control_dir=tmp_path / "control",
        steps=1,
        batch_size=1,
        save_every=100,
        log_every=1,
        device="cpu",
        amp=False,
    )
    config.model = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )

    latest_checkpoint = train(config)

    best_checkpoint = best_checkpoint_path(checkpoint_dir)
    assert latest_checkpoint == checkpoint_dir / "latest.pt"
    assert best_checkpoint.exists()
    assert safetensors_path_for_checkpoint(best_checkpoint).exists()
    payload = torch.load(best_checkpoint, map_location="cpu")
    assert payload["step"] == 1
    train_results = json.loads(
        training_results_path(checkpoint_dir, "train").read_text(encoding="utf-8")
    )
    assert train_results["best_checkpoint"] == str(best_checkpoint)
    assert train_results["best_eval_step"] == 1
    dvc_payload = json.loads((checkpoint_dir / "dvc_run.json").read_text(encoding="utf-8"))
    assert dvc_payload["stage"]["deps"] == [train_data.as_posix()]
    assert (checkpoint_dir / "dvc_run.md").exists()


def test_train_preserves_existing_better_best_checkpoint(tmp_path: Path) -> None:
    train_data = tmp_path / "train.txt"
    eval_data = tmp_path / "eval.txt"
    corpus = "Aion trainiert ein kleines Testmodell fuer erhaltene Bestwerte. " * 20
    train_data.write_text(corpus, encoding="utf-8")
    eval_data.write_text(corpus, encoding="utf-8")
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    best_checkpoint = best_checkpoint_path(checkpoint_dir)
    best_checkpoint.write_text("existing best checkpoint", encoding="utf-8")
    best_checkpoint.with_suffix(".json").write_text(
        json.dumps({"loss": 0.0, "step": 7}),
        encoding="utf-8",
    )
    config = TrainConfig(
        data=train_data,
        eval_data=eval_data,
        eval_every=1,
        eval_batches=1,
        checkpoint_dir=checkpoint_dir,
        control_dir=tmp_path / "control",
        steps=1,
        batch_size=1,
        save_every=100,
        log_every=1,
        device="cpu",
        amp=False,
    )
    config.model = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )

    assert load_existing_best_eval_state(checkpoint_dir) == (0.0, 7, best_checkpoint)

    train(config)

    assert best_checkpoint.read_text(encoding="utf-8") == "existing best checkpoint"
    train_results = json.loads(
        training_results_path(checkpoint_dir, "train").read_text(encoding="utf-8")
    )
    assert train_results["best_eval_loss"] == 0.0
    assert train_results["best_eval_step"] == 7
    assert train_results["best_checkpoint"] == str(best_checkpoint)


def test_profiler_activities_always_include_cpu() -> None:
    activities = profiler_activities_for_device(torch.device("cpu"))

    assert activities == [torch.profiler.ProfilerActivity.CPU]


def test_profiler_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="profile_steps"):
        validate_profiler_config(TrainConfig(profile_steps=-1))
    with pytest.raises(ValueError, match="profile_warmup_steps"):
        validate_profiler_config(TrainConfig(profile_warmup_steps=-1))
    with pytest.raises(ValueError, match="profile_row_limit"):
        validate_profiler_config(TrainConfig(profile_row_limit=0))


def test_resolve_data_stride_uses_context_length_for_zero() -> None:
    assert resolve_data_stride(0, 128) == 128
    assert resolve_data_stride(7, 128) == 7
    with pytest.raises(ValueError, match="data_stride"):
        resolve_data_stride(-1, 128)


def test_sparse_moe_disables_unsafe_activation_checkpointing() -> None:
    config = TrainConfig()
    config.model.use_moe = True
    config.model.gradient_checkpointing = True

    changed = disable_unsafe_activation_checkpointing(config)

    assert changed
    assert not config.model.gradient_checkpointing


def test_dense_model_keeps_activation_checkpointing() -> None:
    config = TrainConfig()
    config.model.use_moe = False
    config.model.gradient_checkpointing = True

    changed = disable_unsafe_activation_checkpointing(config)

    assert not changed
    assert config.model.gradient_checkpointing


def test_sparse_moe_skips_torch_compile() -> None:
    config = TrainConfig(compile_model=True)
    config.model.use_moe = True
    placement = DevicePlacement(torch.device("cpu"), False, 0, "single:cpu")

    reason = torch_compile_skip_reason(config, torch.device("cpu"), placement)

    assert reason is not None
    assert "Sparse MoE" in reason


def test_cpu_offload_skips_torch_compile() -> None:
    config = TrainConfig(compile_model=True)
    config.model.use_moe = False
    placement = DevicePlacement(torch.device("cuda:0"), True, 1, "hybrid:cuda:0+cpu")

    reason = torch_compile_skip_reason(config, torch.device("cuda:0"), placement)

    assert reason is not None
    assert "+cpu-Offload" in reason


def test_xpu_skips_torch_compile_until_supported() -> None:
    config = TrainConfig(compile_model=True)
    config.model.use_moe = False
    placement = DevicePlacement(torch.device("xpu:0"), False, 0, "single:xpu:0")

    reason = torch_compile_skip_reason(config, torch.device("xpu:0"), placement)

    assert reason is not None
    assert "xpu" in reason


def test_align_optimizer_state_devices_keeps_state_with_parameter() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter])
    loss = parameter.sum()
    loss.backward()
    optimizer.step()

    align_optimizer_state_devices(optimizer)

    for value in optimizer.state[parameter].values():
        if torch.is_tensor(value):
            assert value.device == parameter.device


def test_resolve_amp_settings_disables_amp_on_cpu() -> None:
    settings = resolve_amp_settings(
        enabled=True,
        device=torch.device("cpu"),
        dtype_choice="auto",
    )

    assert not settings.enabled
    assert not settings.scaler_enabled
    assert "cpu" in settings.description


def test_resolve_amp_settings_uses_scaler_for_float16_accelerator() -> None:
    settings = resolve_amp_settings(
        enabled=True,
        device=torch.device("xpu"),
        dtype_choice="float16",
    )

    assert settings.enabled
    assert settings.dtype is torch.float16
    assert settings.scaler_enabled


def test_resolve_amp_settings_rejects_unknown_dtype() -> None:
    with pytest.raises(ValueError, match="amp_dtype"):
        resolve_amp_settings(
            enabled=True,
            device=torch.device("cuda"),
            dtype_choice="fp8",  # type: ignore[arg-type]
        )


def test_compute_learning_rate_warmup_and_cosine_decay() -> None:
    assert compute_learning_rate(
        step=1,
        total_steps=10,
        base_lr=1.0,
        min_lr=0.1,
        warmup_steps=2,
    ) == pytest.approx(0.5)
    assert compute_learning_rate(
        step=2,
        total_steps=10,
        base_lr=1.0,
        min_lr=0.1,
        warmup_steps=2,
    ) == pytest.approx(1.0)
    assert compute_learning_rate(
        step=10,
        total_steps=10,
        base_lr=1.0,
        min_lr=0.1,
        warmup_steps=2,
    ) == pytest.approx(0.1)


def test_compute_learning_rate_defaults_to_constant_lr() -> None:
    assert compute_learning_rate(
        step=10,
        total_steps=100,
        base_lr=0.001,
        min_lr=None,
        warmup_steps=0,
    ) == pytest.approx(0.001)


def test_compute_learning_rate_transformer_inverse_sqrt_schedule() -> None:
    assert compute_learning_rate(
        step=1,
        total_steps=100,
        base_lr=1.0,
        min_lr=None,
        schedule="transformer",
        warmup_steps=4,
        model_size=16,
    ) == pytest.approx(1.0 * (16**-0.5) * (1 * 4**-1.5))
    assert compute_learning_rate(
        step=4,
        total_steps=100,
        base_lr=1.0,
        min_lr=None,
        schedule="transformer",
        warmup_steps=4,
        model_size=16,
    ) == pytest.approx(1.0 * (16**-0.5) * (4**-0.5))
    assert compute_learning_rate(
        step=16,
        total_steps=100,
        base_lr=1.0,
        min_lr=None,
        schedule="transformer",
        warmup_steps=4,
        model_size=16,
    ) == pytest.approx(1.0 * (16**-0.5) * (16**-0.5))


def test_transformer_learning_rate_requires_warmup_and_model_size() -> None:
    with pytest.raises(ValueError, match="warmup"):
        compute_learning_rate(
            step=1,
            total_steps=10,
            base_lr=1.0,
            min_lr=None,
            schedule="transformer",
            warmup_steps=0,
            model_size=16,
        )
    with pytest.raises(ValueError, match="model_size"):
        compute_learning_rate(
            step=1,
            total_steps=10,
            base_lr=1.0,
            min_lr=None,
            schedule="transformer",
            warmup_steps=4,
            model_size=None,
        )
    with pytest.raises(ValueError, match="min_learning_rate"):
        compute_learning_rate(
            step=1,
            total_steps=10,
            base_lr=1.0,
            min_lr=0.1,
            schedule="transformer",
            warmup_steps=4,
            model_size=16,
        )


def test_loss_to_perplexity_converts_eval_loss() -> None:
    assert loss_to_perplexity(0.0) == pytest.approx(1.0)
    assert loss_to_perplexity(math.log(49.61)) == pytest.approx(49.61)


def test_format_perplexity_handles_overflow() -> None:
    assert format_perplexity(math.log(49.61)) == "49.61"
    assert format_perplexity(1000.0) == "inf"


class TinyEvalModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prediction = self.linear(x)
        return prediction, torch.nn.functional.mse_loss(prediction, y)


def test_evaluate_loss_uses_no_grad_and_restores_training_mode() -> None:
    model = TinyEvalModel()
    model.train()
    loader = DataLoader(
        TensorDataset(torch.ones(4, 1), torch.zeros(4, 1)),
        batch_size=2,
    )
    amp_settings = resolve_amp_settings(
        enabled=False,
        device=torch.device("cpu"),
        dtype_choice="auto",
    )

    loss = evaluate_loss(
        model,
        loader,
        device=torch.device("cpu"),
        amp_settings=amp_settings,
        max_batches=1,
    )

    assert loss >= 0
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluate_loss_keeps_eval_mode_when_model_was_eval() -> None:
    model = TinyEvalModel()
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)),
        batch_size=1,
    )
    amp_settings = resolve_amp_settings(
        enabled=False,
        device=torch.device("cpu"),
        dtype_choice="auto",
    )

    evaluate_loss(
        model,
        loader,
        device=torch.device("cpu"),
        amp_settings=amp_settings,
        max_batches=1,
    )

    assert not model.training


def test_make_train_config_validates_data_slice() -> None:
    with pytest.raises(ValueError, match="data_max_chars"):
        make_train_config(
            data="data/sample.txt",
            data_start_char=0,
            data_max_chars=0,
            data_stride=1,
            device="cpu",
            steps=1,
            batch_size=1,
            context_length=8,
            checkpoint_dir="checkpoints",
            resume=None,
            save_every=1,
            log_every=1,
            cpu_threads=None,
            num_workers=0,
            data_seed=None,
            pin_memory=False,
            ram_limit_gb=None,
            vram_fraction=None,
            cpu_offload_layers=0,
            step_sleep_seconds=0.0,
            max_steps_per_minute=None,
            control_dir="control",
            gradient_accumulation_steps=1,
            use_moe=True,
            num_experts=2,
            experts_per_token=1,
            num_shared_experts=1,
            moe_layer_frequency=1,
            moe_aux_loss_weight=0.01,
            moe_router_z_loss_weight=0.001,
            expert_hidden_multiplier=4.0,
            routed_expert_hidden_multiplier=1.0,
            shared_expert_hidden_multiplier=4.0,
            gradient_checkpointing=False,
            mtp_depth=1,
            mtp_loss_weight=0.0,
            learning_rate=0.001,
            min_learning_rate=None,
            lr_warmup_steps=0,
            weight_decay=0.1,
            grad_clip=1.0,
        )


def test_make_train_config_maps_lora_settings() -> None:
    config = make_train_config(
        data="data/sample.txt",
        data_start_char=0,
        data_max_chars=None,
        data_stride=1,
        device="cpu",
        steps=1,
        batch_size=1,
        context_length=8,
        checkpoint_dir="checkpoints",
        resume=None,
        save_every=1,
        log_every=1,
        cpu_threads=None,
        num_workers=0,
        data_seed=None,
        pin_memory=False,
        ram_limit_gb=None,
        vram_fraction=None,
        cpu_offload_layers=0,
        step_sleep_seconds=0.0,
        max_steps_per_minute=None,
        control_dir="control",
        gradient_accumulation_steps=1,
        use_moe=True,
        num_experts=2,
        experts_per_token=1,
        num_shared_experts=1,
        moe_layer_frequency=1,
        moe_aux_loss_weight=0.01,
        moe_router_z_loss_weight=0.001,
        expert_hidden_multiplier=4.0,
        routed_expert_hidden_multiplier=1.0,
        shared_expert_hidden_multiplier=4.0,
        lora_rank=8,
        lora_alpha=16.0,
        lora_dropout=0.05,
        lora_target_modules="attn.qkv,attn.proj",
        lora_use_rslora=True,
        lora_train_bias=True,
        gradient_checkpointing=False,
        mtp_depth=1,
        mtp_loss_weight=0.0,
        learning_rate=0.001,
        min_learning_rate=None,
        lr_warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
    )

    assert config.model.lora_rank == 8
    assert config.model.lora_dropout == 0.05
    assert config.model.lora_target_modules == ("attn.qkv", "attn.proj")
    assert config.model.lora_use_rslora
    assert config.model.lora_train_bias


def test_make_train_config_maps_optimizer_choice() -> None:
    config = make_train_config(
        data="data/sample.txt",
        data_start_char=0,
        data_max_chars=None,
        data_stride=1,
        device="cpu",
        steps=1,
        batch_size=1,
        context_length=8,
        checkpoint_dir="checkpoints",
        resume=None,
        save_every=1,
        log_every=1,
        cpu_threads=None,
        num_workers=0,
        data_seed=None,
        pin_memory=False,
        ram_limit_gb=None,
        vram_fraction=None,
        cpu_offload_layers=0,
        step_sleep_seconds=0.0,
        max_steps_per_minute=None,
        control_dir="control",
        gradient_accumulation_steps=1,
        use_moe=True,
        num_experts=2,
        experts_per_token=1,
        num_shared_experts=1,
        moe_layer_frequency=1,
        moe_aux_loss_weight=0.01,
        moe_router_z_loss_weight=0.001,
        expert_hidden_multiplier=4.0,
        routed_expert_hidden_multiplier=1.0,
        shared_expert_hidden_multiplier=4.0,
        gradient_checkpointing=False,
        mtp_depth=1,
        mtp_loss_weight=0.0,
        learning_rate=0.001,
        min_learning_rate=None,
        lr_warmup_steps=0,
        weight_decay=0.1,
        grad_clip=1.0,
        optimizer="adamw8bit",
    )

    assert config.optimizer == "adamw8bit"


def test_make_train_config_rejects_unknown_optimizer() -> None:
    with pytest.raises(ValueError, match="optimizer"):
        make_train_config(
            data="data/sample.txt",
            data_start_char=0,
            data_max_chars=None,
            data_stride=1,
            device="cpu",
            steps=1,
            batch_size=1,
            context_length=8,
            checkpoint_dir="checkpoints",
            resume=None,
            save_every=1,
            log_every=1,
            cpu_threads=None,
            num_workers=0,
            data_seed=None,
            pin_memory=False,
            ram_limit_gb=None,
            vram_fraction=None,
            cpu_offload_layers=0,
            step_sleep_seconds=0.0,
            max_steps_per_minute=None,
            control_dir="control",
            gradient_accumulation_steps=1,
            use_moe=True,
            num_experts=2,
            experts_per_token=1,
            num_shared_experts=1,
            moe_layer_frequency=1,
            moe_aux_loss_weight=0.01,
            moe_router_z_loss_weight=0.001,
            expert_hidden_multiplier=4.0,
            routed_expert_hidden_multiplier=1.0,
            shared_expert_hidden_multiplier=4.0,
            gradient_checkpointing=False,
            mtp_depth=1,
            mtp_loss_weight=0.0,
            learning_rate=0.001,
            min_learning_rate=None,
            lr_warmup_steps=0,
            weight_decay=0.1,
            grad_clip=1.0,
            optimizer="sgd",
        )
