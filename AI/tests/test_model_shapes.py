import math

import torch

from aion.config import ModelConfig
from aion.model import (
    AionGPT,
    LoRALinear,
    SparseMixtureOfExperts,
    apply_rotary_position_embedding,
    attention_kernel_summary,
    count_active_parameters_per_token,
    count_parameters,
    count_trainable_parameters,
    estimate_kv_cache_bytes,
    feed_forward_summary,
    format_attention_kernel_summary,
    format_bytes,
    format_feed_forward_summary,
    format_kv_cache_estimate,
    format_layer_norm_summary,
    format_moe_architecture_summary,
    format_moe_routing_stats,
    format_parameter_summary,
    layer_norm_summary,
    lora_adapter_summary,
    merge_lora_adapters,
    moe_architecture_summary,
    moe_routing_metrics,
    multi_token_prediction_loss,
    unmerge_lora_adapters,
)


def test_model_forward_shape() -> None:
    config = ModelConfig(vocab_size=64, context_length=16, embed_dim=32, num_layers=2, num_heads=4)
    model = AionGPT(config)
    x = torch.randint(0, config.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, config.vocab_size)
    assert loss is not None


def test_attention_does_not_keep_a_quadratic_causal_mask_buffer() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=64,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    model = AionGPT(config)

    assert not any(name.endswith("causal_mask") for name in model.state_dict())


def test_attention_summary_tracks_sdpa_contract_without_persistent_mask() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=64,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        use_moe=False,
        dropout=0.125,
    )
    model = AionGPT(config)

    summary = attention_kernel_summary(model)
    formatted = format_attention_kernel_summary(model)

    assert summary.modules == config.num_layers
    assert summary.uses_torch_sdpa
    assert summary.causal_attention
    assert summary.persistent_causal_mask_buffers == 0
    assert summary.dropout_probabilities == (config.dropout,)
    assert summary.num_heads == (config.num_heads,)
    assert summary.head_dims == (config.embed_dim // config.num_heads,)
    assert summary.qkv_projection_ratios == (3.0,)
    assert summary.score_scale_key_dims == (config.embed_dim // config.num_heads,)
    assert summary.score_scale_denominators == (math.sqrt(config.embed_dim // config.num_heads),)
    assert summary.softmax_normalized_attention
    assert summary.value_weighted_sum
    assert summary.context_length == config.context_length
    assert summary.fused_qkv_projection
    assert summary.matches_memory_efficient_contract
    assert summary.exposes_parallel_attention_geometry
    assert summary.matches_scaled_dot_product_contract
    assert "contract=ok" in formatted
    assert "torch_sdpa=ja" in formatted
    assert f"heads={config.num_heads}" in formatted
    assert f"head_dim={config.embed_dim // config.num_heads}" in formatted
    assert "qkv_fused=ja" in formatted
    assert "qkv_ratio=3" in formatted
    assert f"score_scale=1/sqrt({config.embed_dim // config.num_heads})" in formatted
    assert "softmax=ja" in formatted
    assert "value_sum=ja" in formatted
    assert "causal_mask_buffers=0" in formatted
    assert "flash_backend=PyTorch_runtime_dispatch" in formatted
    assert "work_partitioning=backend" in formatted


def test_rope_model_uses_rotary_positions_without_learned_table() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=16,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        use_moe=False,
        position_encoding="rope",
    )
    model = AionGPT(config)
    x = torch.randint(0, config.vocab_size, (2, 16))

    logits, loss = model(x, x)
    summary = attention_kernel_summary(model)
    formatted = format_attention_kernel_summary(model)

    assert logits.shape == (2, 16, config.vocab_size)
    assert loss is not None
    assert "position_embedding.weight" not in model.state_dict()
    assert summary.position_encoding == "rope"
    assert summary.uses_rotary_position_embedding
    assert not summary.learned_position_table
    assert "pos=rope" in formatted
    assert "learned_pos_table=nein" in formatted


def test_learned_position_encoding_keeps_position_table() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=16,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        position_encoding="learned",
    )
    model = AionGPT(config)
    summary = attention_kernel_summary(model)

    assert "position_embedding.weight" in model.state_dict()
    assert summary.position_encoding == "learned"
    assert summary.learned_position_table
    assert not summary.uses_rotary_position_embedding


def test_apply_rotary_position_embedding_preserves_shape_and_norms() -> None:
    torch.manual_seed(42)
    query = torch.randn(2, 3, 5, 8)
    key = torch.randn(2, 3, 5, 8)

    rotated_query, rotated_key = apply_rotary_position_embedding(
        query,
        key,
        theta=10_000.0,
    )

    assert rotated_query.shape == query.shape
    assert rotated_key.shape == key.shape
    assert torch.allclose(rotated_query.norm(dim=-1), query.norm(dim=-1), atol=1e-5)
    assert torch.allclose(rotated_key.norm(dim=-1), key.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(rotated_query[:, :, 1:, :], query[:, :, 1:, :])


def test_swiglu_feed_forward_variant_uses_gated_path_with_budgeted_hidden_dim() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=16,
        embed_dim=48,
        num_layers=2,
        num_heads=4,
        use_moe=False,
        feed_forward_variant="swiglu",
    )
    model = AionGPT(config)
    x = torch.randint(0, config.vocab_size, (2, 16))

    logits, loss = model(x, x)
    summary = feed_forward_summary(model)
    formatted = format_feed_forward_summary(model)

    assert logits.shape == (2, 16, config.vocab_size)
    assert loss is not None
    assert summary.variants == ("swiglu",)
    assert summary.gated_modules == config.num_layers
    assert summary.gelu_modules == 0
    assert summary.hidden_dims == (128,)
    assert summary.gate_activations == ("silu",)
    assert summary.matches_glu_contract
    assert "variant=swiglu" in formatted
    assert "gated_hidden_scale=0.666667" in formatted


def test_legacy_gelu_feed_forward_variant_keeps_sequential_weight_names() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=16,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        feed_forward_variant="gelu",
    )
    model = AionGPT(config)
    summary = feed_forward_summary(model)

    assert "blocks.0.ff.net.0.weight" in model.state_dict()
    assert "blocks.0.ff.net.2.weight" in model.state_dict()
    assert "blocks.0.ff.gate_projection.weight" not in model.state_dict()
    assert summary.variants == ("gelu",)
    assert summary.gelu_modules == 1
    assert summary.gated_modules == 0
    assert summary.gate_activations == ("-",)


def test_layer_norm_summary_matches_pre_ln_transformer_contract() -> None:
    config = ModelConfig(vocab_size=64, context_length=16, embed_dim=32, num_layers=3, num_heads=4)
    model = AionGPT(config)

    summary = layer_norm_summary(model)
    formatted = format_layer_norm_summary(model)

    assert summary.modules == 2 * config.num_layers + 1
    assert summary.expected_modules == 2 * config.num_layers + 1
    assert summary.pre_layer_norm_blocks == config.num_layers
    assert summary.final_layer_norm
    assert summary.matches_pre_layer_norm_contract
    assert summary.eps_values == (config.layer_norm_eps,)
    assert "contract=ok" in formatted
    assert "train_eval_stats=gleich" in formatted


def test_layer_norm_eps_is_configurable() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=16,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        layer_norm_eps=1e-4,
    )
    model = AionGPT(config)

    assert layer_norm_summary(model).eps_values == (1e-4,)


def test_model_generate_supports_beam_search() -> None:
    config = ModelConfig(
        vocab_size=32,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    model = AionGPT(config)
    input_ids = torch.randint(0, config.vocab_size, (1, 4))

    output = model.generate(
        input_ids,
        max_new_tokens=3,
        decoding_strategy="beam",
        num_beams=2,
    )

    assert output.shape == (1, 7)


def test_residual_projection_initialization_scales_with_depth_for_dense_and_moe() -> None:
    torch.manual_seed(7)
    config = ModelConfig(
        vocab_size=64,
        context_length=16,
        embed_dim=128,
        num_layers=4,
        num_heads=4,
        num_experts=3,
        experts_per_token=1,
        num_shared_experts=1,
        use_moe=True,
        moe_layer_frequency=1,
    )
    model = AionGPT(config)
    dense_model = AionGPT(
        ModelConfig(
            vocab_size=64,
            context_length=16,
            embed_dim=128,
            num_layers=4,
            num_heads=4,
            use_moe=False,
        )
    )
    expected_residual_std = 0.02 / math.sqrt(2 * config.num_layers)
    expected_base_std = 0.02
    moe = model.blocks[0].ff

    assert isinstance(moe, SparseMixtureOfExperts)
    assert math.isclose(
        float(model.blocks[0].attn.proj.weight.detach().std(unbiased=False)),
        expected_residual_std,
        rel_tol=0.1,
    )
    assert math.isclose(
        float(model.blocks[0].attn.qkv.weight.detach().std(unbiased=False)),
        expected_base_std,
        rel_tol=0.1,
    )
    assert math.isclose(
        float(dense_model.blocks[0].ff.residual_projection.weight.detach().std(unbiased=False)),
        expected_residual_std,
        rel_tol=0.1,
    )
    for expert in [*moe.experts, *moe.shared_experts]:
        assert math.isclose(
            float(expert.residual_projection.weight.detach().std(unbiased=False)),
            expected_residual_std,
            rel_tol=0.1,
        )


def test_sparse_moe_uses_configured_active_experts() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        num_experts=4,
        experts_per_token=2,
        num_shared_experts=1,
        routed_expert_hidden_multiplier=1.0,
        shared_expert_hidden_multiplier=2.0,
    )
    moe = SparseMixtureOfExperts(config)
    x = torch.randn(3, 5, config.embed_dim)

    output, balance_loss, z_loss = moe(x)

    assert output.shape == x.shape
    assert balance_loss.ndim == 0
    assert z_loss.ndim == 0
    assert moe.last_expert_counts.sum().item() == 3 * 5 * config.experts_per_token
    assert len(moe.shared_experts) == 1


def test_routed_experts_can_be_finer_than_shared_experts() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        num_experts=2,
        experts_per_token=1,
        num_shared_experts=1,
        routed_expert_hidden_multiplier=1.0,
        shared_expert_hidden_multiplier=4.0,
    )
    moe = SparseMixtureOfExperts(config)

    routed_hidden = moe.experts[0].hidden_dim
    shared_hidden = moe.shared_experts[0].hidden_dim

    assert routed_hidden == int((2.0 / 3.0) * config.embed_dim)
    assert shared_hidden == int((2.0 / 3.0) * 4 * config.embed_dim)


def test_moe_routing_summary_reports_utilization() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        num_experts=2,
        experts_per_token=1,
    )
    model = AionGPT(config)
    x = torch.randint(0, config.vocab_size, (1, 8))
    model(x, x)

    summary = format_moe_routing_stats(model)
    metrics = moe_routing_metrics(model)

    assert "moe_layers=1" in summary
    assert "moe_util=" in summary
    assert "moe_dead=" in summary
    assert "moe_entropy=" in summary
    assert "moe_top1=" in summary
    assert metrics["moe_layers"] == 1
    assert metrics["moe_routes"] > 0
    assert 0 <= metrics["moe_util"] <= 1


def test_moe_architecture_summary_reports_static_expert_parallel_plan() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=4,
        num_heads=4,
        use_moe=True,
        num_experts=4,
        experts_per_token=2,
        num_shared_experts=1,
        moe_layer_frequency=2,
    )

    summary = moe_architecture_summary(config)
    planned = moe_architecture_summary(config, expert_parallel_size=2)
    formatted = format_moe_architecture_summary(config)

    assert summary.moe_layers == 2
    assert summary.routed_experts_per_layer == 4
    assert summary.shared_experts_per_layer == 1
    assert summary.active_routed_experts_per_token == 2
    assert summary.active_routed_share == 0.5
    assert summary.total_routed_expert_slots == 8
    assert summary.total_shared_expert_slots == 2
    assert summary.expert_parallel_mode == "single_process"
    assert summary.experts_per_parallel_rank == 4
    assert planned.expert_parallel_mode == "plan_only"
    assert planned.experts_per_parallel_rank == 2
    assert planned.expert_parallel_even_split
    assert "MoE-Architektur:" in formatted
    assert "active_routed_share=0.50" in formatted
    assert "ep_mode=single_process" in formatted


def test_moe_architecture_summary_reports_dense_ffn() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=2,
        num_heads=4,
        use_moe=False,
    )

    summary = moe_architecture_summary(config)
    formatted = format_moe_architecture_summary(config)

    assert summary.moe_layers == 0
    assert summary.routed_experts_per_layer == 0
    assert summary.experts_per_parallel_rank == 0
    assert "dense_ffn" in formatted


def test_active_parameter_estimate_tracks_sparse_moe() -> None:
    dense_config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
    )
    moe_config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=True,
        num_experts=4,
        experts_per_token=1,
        num_shared_experts=0,
        routed_expert_hidden_multiplier=1.0,
    )
    dense_model = AionGPT(dense_config)
    moe_model = AionGPT(moe_config)

    assert count_active_parameters_per_token(dense_model) == count_parameters(dense_model)
    assert count_active_parameters_per_token(moe_model) < count_parameters(moe_model)
    assert "params_active_token=" in format_parameter_summary(moe_model)


def test_lora_wraps_target_linear_layers_and_freezes_base() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        lora_rank=2,
        lora_alpha=8.0,
        lora_target_modules=("attn.qkv", "attn.proj"),
    )
    model = AionGPT(config)

    assert model.lora_layers == 2
    assert isinstance(model.blocks[0].attn.qkv, LoRALinear)
    assert isinstance(model.blocks[0].attn.proj, LoRALinear)
    assert not model.blocks[0].attn.qkv.base.weight.requires_grad
    assert torch.count_nonzero(model.blocks[0].attn.qkv.lora_b.weight) == 0
    assert count_trainable_parameters(model) < count_parameters(model)


def test_lora_backward_trains_adapter_parameters_only() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        lora_rank=2,
        lora_target_modules=("attn.qkv",),
    )
    model = AionGPT(config)
    x = torch.randint(0, config.vocab_size, (1, 8))

    _logits, loss = model(x, x)

    assert loss is not None
    loss.backward()
    qkv = model.blocks[0].attn.qkv
    assert isinstance(qkv, LoRALinear)
    assert qkv.base.weight.grad is None
    assert qkv.lora_b.weight.grad is not None


def test_lora_merge_preserves_logits_and_can_unmerge() -> None:
    torch.manual_seed(11)
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        use_moe=False,
        lora_rank=2,
        lora_alpha=4.0,
        lora_target_modules=("attn.qkv", "attn.proj"),
    )
    model = AionGPT(config)
    model.eval()
    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_a.weight, mean=0.0, std=0.02)
            torch.nn.init.normal_(module.lora_b.weight, mean=0.0, std=0.02)
    x = torch.randint(0, config.vocab_size, (1, 8))

    before, _ = model(x)
    merged = merge_lora_adapters(model)
    after, _ = model(x)

    assert merged == 2
    assert torch.allclose(before, after, atol=1e-5)
    assert "merged=2/2" in lora_adapter_summary(model)

    unmerged = unmerge_lora_adapters(model)
    restored, _ = model(x)

    assert unmerged == 2
    assert torch.allclose(before, restored, atol=1e-5)
    assert "merged=0/2" in lora_adapter_summary(model)


def test_kv_cache_estimate_scales_with_context_and_batch() -> None:
    config = ModelConfig(vocab_size=64, context_length=8, embed_dim=16, num_layers=2, num_heads=4)

    base = estimate_kv_cache_bytes(config, batch_size=1, dtype_bytes=2)
    longer = estimate_kv_cache_bytes(config, batch_size=1, sequence_length=16, dtype_bytes=2)
    batched = estimate_kv_cache_bytes(config, batch_size=2, dtype_bytes=2)
    summary = format_kv_cache_estimate(config, batch_size=1)

    assert base == 2 * 1 * 8 * 2 * 16 * 2
    assert longer == base * 2
    assert batched == base * 2
    assert format_bytes(base) == "1.00KiB"
    assert "kv_cache_classic=1.00KiB" in summary
    assert "context=8" in summary


def test_model_backward_with_activation_checkpointing() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=2,
        num_heads=4,
        num_experts=2,
        experts_per_token=1,
        gradient_checkpointing=True,
    )
    model = AionGPT(config)
    model.train()
    x = torch.randint(0, config.vocab_size, (1, 8))

    _logits, loss = model(x, x)

    assert loss is not None
    loss.backward()
    assert model.token_embedding.weight.grad is not None


def test_multi_token_prediction_loss_uses_future_targets() -> None:
    logits = torch.randn(2, 5, 16)
    targets = torch.randint(0, 16, (2, 5))

    loss = multi_token_prediction_loss(logits, targets, depth=3)

    assert loss.ndim == 0
    assert loss.item() > 0


def test_model_forward_with_mtp_auxiliary_loss() -> None:
    config = ModelConfig(
        vocab_size=64,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=4,
        num_experts=2,
        experts_per_token=1,
        mtp_depth=3,
        mtp_loss_weight=0.2,
    )
    model = AionGPT(config)
    x = torch.randint(0, config.vocab_size, (1, 8))

    _logits, loss = model(x, x)

    assert loss is not None
    assert loss.item() > 0
