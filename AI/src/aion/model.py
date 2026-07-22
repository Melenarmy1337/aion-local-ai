from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from aion.config import FEED_FORWARD_VARIANT_CHOICES, ModelConfig, parse_lora_target_modules
from aion.generate_sampling import sample_next_token


def module_device(module: nn.Module) -> torch.device:
    """Return the device that currently owns a module's tensors."""

    for parameter in module.parameters(recurse=True):
        return parameter.device
    for buffer in module.buffers(recurse=True):
        return buffer.device
    return torch.device("cpu")


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen Linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
        use_rslora: bool,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank muss mindestens 1 sein.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / math.sqrt(rank) if use_rslora else alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.merged = False
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return cast(torch.Tensor, self.base(x))
        adapter = self.lora_b(self.lora_a(self.dropout(x))) * self.scaling
        base_output = cast(torch.Tensor, self.base(x))
        return cast(torch.Tensor, base_output + adapter)

    def _delta_weight(self) -> torch.Tensor:
        delta = self.lora_b.weight @ self.lora_a.weight
        return delta * self.scaling

    @torch.no_grad()
    def merge(self) -> bool:
        """Fold the LoRA delta into the frozen base weight for inference."""

        if self.merged:
            return False
        delta = self._delta_weight().to(
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        self.base.weight.add_(delta)
        self.merged = True
        return True

    @torch.no_grad()
    def unmerge(self) -> bool:
        """Undo a previous merge so adapter parameters can be trained again."""

        if not self.merged:
            return False
        delta = self._delta_weight().to(
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        self.base.weight.sub_(delta)
        self.merged = False
        return True


def lora_target_matches(module_name: str, targets: tuple[str, ...]) -> bool:
    return "all-linear" in targets or any(target in module_name for target in targets)


def apply_lora_adapters(model: nn.Module, config: ModelConfig) -> int:
    if config.lora_rank <= 0:
        return 0

    targets = parse_lora_target_modules(config.lora_target_modules)
    for parameter in model.parameters():
        parameter.requires_grad = False

    replacements = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and not isinstance(module, LoRALinear)
        and lora_target_matches(name, targets)
    ]
    for name, module in replacements:
        parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            LoRALinear(
                module,
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
                use_rslora=config.lora_use_rslora,
            ),
        )

    if config.lora_train_bias:
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.requires_grad = True
    return len(replacements)


def merge_lora_adapters(model: nn.Module) -> int:
    """Merge all LoRA modules into their base Linear weights for inference."""

    return sum(int(module.merge()) for module in model.modules() if isinstance(module, LoRALinear))


def unmerge_lora_adapters(model: nn.Module) -> int:
    """Undo LoRA merges, useful for tests or returning to adapter training."""

    return sum(
        int(module.unmerge()) for module in model.modules() if isinstance(module, LoRALinear)
    )


def lora_adapter_summary(model: nn.Module) -> str:
    modules = [module for module in model.modules() if isinstance(module, LoRALinear)]
    if not modules:
        return "LoRA: aus"
    merged = sum(int(module.merged) for module in modules)
    trainable = sum(
        parameter.numel()
        for module in modules
        for parameter in (*module.lora_a.parameters(), *module.lora_b.parameters())
        if parameter.requires_grad
    )
    ranks = ",".join(str(rank) for rank in sorted({module.rank for module in modules}))
    return (
        "LoRA: "
        f"layers={len(modules)} ranks={ranks} "
        f"merged={merged}/{len(modules)} "
        f"adapter_trainable={trainable:,}"
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate even/odd channels in the last dimension for RoPE."""

    even = x[..., 0::2]
    odd = x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(-2)


def apply_rotary_position_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embedding to query and key tensors.

    Query/key shape is expected to be (batch, heads, sequence, head_dim).
    RoPE keeps the attention kernel causal and mask-free while moving the
    positional signal into the Q/K geometry.
    """

    head_dim = query.size(-1)
    if head_dim % 2 != 0:
        raise ValueError("RoPE braucht eine gerade head_dim.")

    seq_len = query.size(-2)
    device = query.device
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(positions, inv_freq)
    cos = freqs.cos().repeat_interleave(2, dim=-1).to(dtype=query.dtype)
    sin = freqs.sin().repeat_interleave(2, dim=-1).to(dtype=query.dtype)
    cos = cos.view(1, 1, seq_len, head_dim)
    sin = sin.view(1, 1, seq_len, head_dim)
    return query * cos + rotate_half(query) * sin, key * cos + rotate_half(key) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.position_encoding = config.position_encoding
        self.rope_theta = config.rope_theta
        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=config.use_bias)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim, bias=config.use_bias)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x)
        query, key, value = qkv.split(channels, dim=2)
        query = query.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        if self.position_encoding == "rope":
            query, key = apply_rotary_position_embedding(
                query,
                key,
                theta=self.rope_theta,
            )

        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return cast(torch.Tensor, self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig, hidden_multiplier: float | None = None) -> None:
        super().__init__()
        multiplier = (
            hidden_multiplier if hidden_multiplier is not None else config.expert_hidden_multiplier
        )
        self.variant = config.feed_forward_variant
        if self.variant not in FEED_FORWARD_VARIANT_CHOICES:
            raise ValueError(f"Unbekannte Feed-Forward-Variante: {self.variant}")
        self.hidden_dim = self._effective_hidden_dim(config.embed_dim, multiplier, self.variant)
        self.gated_hidden_scale = self._gated_hidden_scale(self.variant)
        if self.variant == "gelu":
            self.net: nn.Sequential | None = nn.Sequential(
                nn.Linear(config.embed_dim, self.hidden_dim, bias=config.use_bias),
                nn.GELU(),
                nn.Linear(self.hidden_dim, config.embed_dim, bias=config.use_bias),
                nn.Dropout(config.dropout),
            )
            self.input_projection: nn.Linear | None = None
            self.gate_projection: nn.Linear | None = None
            self.output_projection: nn.Linear | None = None
            self.dropout: nn.Dropout | None = None
            return

        self.net = None
        self.input_projection = nn.Linear(config.embed_dim, self.hidden_dim, bias=config.use_bias)
        self.gate_projection = nn.Linear(config.embed_dim, self.hidden_dim, bias=config.use_bias)
        self.output_projection = nn.Linear(self.hidden_dim, config.embed_dim, bias=config.use_bias)
        self.dropout = nn.Dropout(config.dropout)

    @staticmethod
    def _gated_hidden_scale(variant: str) -> float:
        return 2.0 / 3.0 if variant != "gelu" else 1.0

    @classmethod
    def _effective_hidden_dim(
        cls,
        embed_dim: int,
        multiplier: float,
        variant: str,
    ) -> int:
        return max(1, int(multiplier * embed_dim * cls._gated_hidden_scale(variant)))

    @property
    def residual_projection(self) -> nn.Linear:
        if self.net is not None:
            return cast(nn.Linear, self.net[2])
        assert self.output_projection is not None
        return self.output_projection

    def _activate_gate(self, gate: torch.Tensor) -> torch.Tensor:
        if self.variant == "swiglu":
            return F.silu(gate)
        if self.variant == "geglu":
            return F.gelu(gate)
        if self.variant == "glu":
            return torch.sigmoid(gate)
        if self.variant == "bilinear":
            return gate
        raise RuntimeError(f"Feed-Forward-Variante hat keinen Gate-Pfad: {self.variant}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net is not None:
            return cast(torch.Tensor, self.net(x))
        assert self.input_projection is not None
        assert self.gate_projection is not None
        assert self.output_projection is not None
        assert self.dropout is not None
        value = self.input_projection(x)
        gate = self._activate_gate(self.gate_projection(x))
        return cast(torch.Tensor, self.dropout(self.output_projection(value * gate)))


class SparseMixtureOfExperts(nn.Module):
    """Token-wise sparse feed-forward layer with top-k expert routing."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.experts_per_token = config.experts_per_token
        self.num_shared_experts = config.num_shared_experts
        self.router = nn.Linear(config.embed_dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                FeedForward(config, config.routed_expert_hidden_multiplier)
                for _ in range(config.num_experts)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                FeedForward(config, config.shared_expert_hidden_multiplier)
                for _ in range(config.num_shared_experts)
            ]
        )
        self.last_expert_counts: torch.Tensor = torch.zeros(config.num_experts, dtype=torch.long)
        self.last_router_balance_loss: torch.Tensor = torch.tensor(0.0)
        self.last_router_z_loss: torch.Tensor = torch.tensor(0.0)
        self.last_router_entropy: torch.Tensor = torch.tensor(0.0)
        self.last_router_top1_confidence: torch.Tensor = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, channels = x.shape
        flat = x.reshape(batch * seq_len, channels)

        router_logits = self.router(flat)
        route_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = torch.topk(route_probs, self.experts_per_token, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        router_entropy = -torch.sum(route_probs * route_probs.clamp_min(1e-9).log(), dim=-1)
        if self.num_experts > 1:
            router_entropy = router_entropy / math.log(self.num_experts)
        else:
            router_entropy = router_entropy * 0.0
        top1_confidence = route_probs.max(dim=-1).values.mean()

        output = flat.new_zeros(flat.shape)
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).to(route_probs.dtype)
        self.last_expert_counts = expert_mask.sum(dim=(0, 1)).detach().cpu().to(torch.long)

        for expert_index, expert in enumerate(self.experts):
            token_rank = (topk_indices == expert_index).nonzero(as_tuple=False)
            if token_rank.numel() == 0:
                continue
            token_indices = token_rank[:, 0]
            rank_indices = token_rank[:, 1]
            expert_input = flat.index_select(0, token_indices)
            expert_output = expert(expert_input)
            weights = topk_probs[token_indices, rank_indices].unsqueeze(-1)
            output.index_add_(0, token_indices, expert_output * weights)

        if self.shared_experts:
            shared_output = flat.new_zeros(flat.shape)
            for shared_expert in self.shared_experts:
                shared_output = shared_output + shared_expert(flat)
            output = output + shared_output / self.num_shared_experts

        expert_load = expert_mask.sum(dim=1).mean(dim=0) / self.experts_per_token
        expert_importance = route_probs.mean(dim=0)
        balance_loss = self.num_experts * torch.sum(expert_importance * expert_load)
        z_loss = torch.logsumexp(router_logits, dim=-1).square().mean()
        self.last_router_balance_loss = balance_loss.detach().cpu()
        self.last_router_z_loss = z_loss.detach().cpu()
        self.last_router_entropy = router_entropy.mean().detach().cpu()
        self.last_router_top1_confidence = top1_confidence.detach().cpu()

        return output.view(batch, seq_len, channels), balance_loss, z_loss


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(
            config.embed_dim,
            eps=config.layer_norm_eps,
            bias=config.use_bias,
        )
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(
            config.embed_dim,
            eps=config.layer_norm_eps,
            bias=config.use_bias,
        )
        use_moe_layer = config.use_moe and (layer_index + 1) % config.moe_layer_frequency == 0
        self.ff: FeedForward | SparseMixtureOfExperts
        self.ff = SparseMixtureOfExperts(config) if use_moe_layer else FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        x = x + self.attn(self.norm1(x))
        ff_input = self.norm2(x)
        if isinstance(self.ff, SparseMixtureOfExperts):
            ff_output, balance_loss, z_loss = self.ff(ff_input)
            return x + ff_output, balance_loss, z_loss
        return x + self.ff(ff_input), None, None


def multi_token_prediction_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    depth: int,
) -> torch.Tensor:
    """Auxiliary next-n-token objective inspired by DeepSeek-V3 MTP."""

    if depth <= 1:
        return logits.new_tensor(0.0)

    vocab_size = logits.size(-1)
    seq_len = targets.size(1)
    losses: list[torch.Tensor] = []
    for offset in range(1, depth):
        if offset >= seq_len:
            break
        shifted_logits = logits[:, :-offset, :].contiguous()
        shifted_targets = targets[:, offset:].contiguous()
        losses.append(
            F.cross_entropy(
                shifted_logits.view(-1, vocab_size),
                shifted_targets.view(-1),
            )
        )
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


class AionGPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = (
            nn.Embedding(config.context_length, config.embed_dim)
            if config.position_encoding == "learned"
            else None
        )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_index) for layer_index in range(config.num_layers)]
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps, bias=config.use_bias)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        if config.residual_init_scaling:
            self._scale_residual_projections()
        self.lora_layers = apply_lora_adapters(self, config)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        """Apply GPT-2 depth scaling to every residual-branch output projection."""

        residual_std = 0.02 / math.sqrt(max(1, 2 * self.config.num_layers))
        for block_index in range(len(self.blocks)):
            block = cast(TransformerBlock, self.blocks[block_index])
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            feed_forwards: list[FeedForward]
            if isinstance(block.ff, SparseMixtureOfExperts):
                feed_forwards = [
                    *(cast(FeedForward, expert) for expert in block.ff.experts),
                    *(cast(FeedForward, expert) for expert in block.ff.shared_experts),
                ]
            else:
                feed_forwards = [block.ff]
            for feed_forward in feed_forwards:
                nn.init.normal_(
                    feed_forward.residual_projection.weight,
                    mean=0.0,
                    std=residual_std,
                )

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(f"Sequenzlaenge {seq_len} > Kontext {self.config.context_length}.")
        embedding_device = module_device(self.token_embedding)
        input_ids = input_ids.to(embedding_device)
        x = self.token_embedding(input_ids)
        position_embedding = self.position_embedding
        if position_embedding is not None:
            positions = torch.arange(0, seq_len, device=embedding_device).unsqueeze(0)
            x = x + position_embedding(positions)
        x = self.dropout(x)
        router_balance_losses: list[torch.Tensor] = []
        router_z_losses: list[torch.Tensor] = []
        for block in self.blocks:
            block_device = module_device(block)
            if x.device != block_device:
                x = x.to(block_device)
            if self.config.gradient_checkpointing and self.training:
                block_output = checkpoint(block, x, use_reentrant=False)
                x, balance_loss, z_loss = cast(
                    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
                    block_output,
                )
            else:
                x, balance_loss, z_loss = block(x)
            if balance_loss is not None:
                router_balance_losses.append(balance_loss)
            if z_loss is not None:
                router_z_losses.append(z_loss)
        norm_device = module_device(self.norm)
        if x.device != norm_device:
            x = x.to(norm_device)
        x = self.norm(x)
        head_device = module_device(self.lm_head)
        if x.device != head_device:
            x = x.to(head_device)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            targets = targets.to(logits.device)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if self.config.mtp_depth > 1 and self.config.mtp_loss_weight > 0:
                mtp_loss = multi_token_prediction_loss(logits, targets, self.config.mtp_depth)
                loss = loss + self.config.mtp_loss_weight * mtp_loss
            if router_balance_losses:
                balance_losses = [item.to(logits.device) for item in router_balance_losses]
                loss = loss + self.config.moe_aux_loss_weight * torch.stack(balance_losses).mean()
            if router_z_losses:
                z_losses = [item.to(logits.device) for item in router_z_losses]
                loss = loss + self.config.moe_router_z_loss_weight * torch.stack(z_losses).mean()
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = None,
        decoding_strategy: str = "sample",
        num_beams: int = 1,
    ) -> torch.Tensor:
        if decoding_strategy == "beam":
            return self._generate_beam_search(
                input_ids,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.context_length :]
            logits, _ = self(context)
            logits = logits[:, -1, :]
            next_id = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                greedy=decoding_strategy == "greedy",
            )
            next_id = next_id.to(input_ids.device)
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids

    def _generate_beam_search(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        num_beams: int,
    ) -> torch.Tensor:
        if input_ids.size(0) != 1:
            raise ValueError("Beam Search unterstuetzt aktuell nur Batch Size 1.")
        if num_beams < 2:
            raise ValueError("num_beams muss fuer Beam Search mindestens 2 sein.")

        beams: list[tuple[torch.Tensor, float]] = [(input_ids, 0.0)]
        for _ in range(max_new_tokens):
            candidates: list[tuple[torch.Tensor, float]] = []
            for sequence, score in beams:
                context = sequence[:, -self.config.context_length :]
                logits, _ = self(context)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                top_scores, top_ids = torch.topk(
                    log_probs,
                    min(num_beams, log_probs.size(-1)),
                    dim=-1,
                )
                for beam_index in range(top_ids.size(-1)):
                    token = top_ids[:, beam_index : beam_index + 1].to(sequence.device)
                    next_sequence = torch.cat([sequence, token], dim=1)
                    next_score = score + float(top_scores[0, beam_index].detach().cpu())
                    candidates.append((next_sequence, next_score))
            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[:num_beams]
        return beams[0][0]


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _count_direct_parameters(module: nn.Module, seen: set[int]) -> int:
    total = 0
    for parameter in module.parameters(recurse=False):
        parameter_id = id(parameter)
        if parameter_id in seen:
            continue
        seen.add(parameter_id)
        total += parameter.numel()
    return total


def _count_module_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _count_active_parameters(module: nn.Module, seen: set[int]) -> int:
    if isinstance(module, SparseMixtureOfExperts):
        total = _count_module_parameters(module.router)
        expert_counts = [_count_module_parameters(expert) for expert in module.experts]
        if expert_counts:
            average_expert = sum(expert_counts) / len(expert_counts)
            active_experts = min(module.experts_per_token, len(expert_counts))
            total += round(average_expert * active_experts)
        total += sum(_count_module_parameters(expert) for expert in module.shared_experts)
        return total

    total = _count_direct_parameters(module, seen)
    for child in module.children():
        total += _count_active_parameters(child, seen)
    return total


def count_active_parameters_per_token(model: nn.Module) -> int:
    """Estimate parameters used for one token after sparse MoE routing.

    The estimate mirrors the reporting style used by large MoE model releases:
    dense layers, routers and shared experts are counted fully, while routed MoE
    experts count only the configured top-k experts per token.
    """

    base_model = cast(nn.Module, getattr(model, "_orig_mod", model))
    return _count_active_parameters(base_model, set())


@dataclass(frozen=True, slots=True)
class MoeArchitectureSummary:
    moe_layers: int
    routed_experts_per_layer: int
    shared_experts_per_layer: int
    active_routed_experts_per_token: int
    active_routed_share: float
    total_routed_expert_slots: int
    total_shared_expert_slots: int
    expert_parallel_size: int
    experts_per_parallel_rank: int
    expert_parallel_even_split: bool
    expert_parallel_mode: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def moe_architecture_summary(
    config: ModelConfig,
    *,
    expert_parallel_size: int = 1,
) -> MoeArchitectureSummary:
    """Summarize the static sparse-MoE shape before any routing statistics exist."""

    if expert_parallel_size < 1:
        raise ValueError("expert_parallel_size muss mindestens 1 sein.")

    moe_layers = sum(
        int(config.use_moe and (layer_index + 1) % config.moe_layer_frequency == 0)
        for layer_index in range(config.num_layers)
    )
    routed_experts = config.num_experts if moe_layers else 0
    shared_experts = config.num_shared_experts if moe_layers else 0
    active_routed = min(config.experts_per_token, routed_experts) if routed_experts else 0
    active_share = active_routed / routed_experts if routed_experts else 0.0
    even_split = bool(routed_experts and routed_experts % expert_parallel_size == 0)
    if not routed_experts:
        experts_per_rank = 0
    elif even_split:
        experts_per_rank = routed_experts // expert_parallel_size
    else:
        experts_per_rank = math.ceil(routed_experts / expert_parallel_size)
    mode = "single_process" if expert_parallel_size == 1 else "plan_only"
    return MoeArchitectureSummary(
        moe_layers=moe_layers,
        routed_experts_per_layer=routed_experts,
        shared_experts_per_layer=shared_experts,
        active_routed_experts_per_token=active_routed,
        active_routed_share=active_share,
        total_routed_expert_slots=moe_layers * routed_experts,
        total_shared_expert_slots=moe_layers * shared_experts,
        expert_parallel_size=expert_parallel_size,
        experts_per_parallel_rank=experts_per_rank,
        expert_parallel_even_split=even_split,
        expert_parallel_mode=mode,
    )


def format_moe_architecture_summary(
    config: ModelConfig,
    *,
    expert_parallel_size: int = 1,
) -> str:
    summary = moe_architecture_summary(
        config,
        expert_parallel_size=expert_parallel_size,
    )
    if summary.moe_layers == 0:
        return (
            "MoE-Architektur: dense_ffn "
            f"ep_mode={summary.expert_parallel_mode} ep_size={expert_parallel_size}"
        )
    even_split = "ja" if summary.expert_parallel_even_split else "nein"
    return (
        "MoE-Architektur: "
        f"moe_layers={summary.moe_layers} "
        f"routed_per_layer={summary.routed_experts_per_layer} "
        f"shared_per_layer={summary.shared_experts_per_layer} "
        f"active_routed_per_token={summary.active_routed_experts_per_token} "
        f"active_routed_share={summary.active_routed_share:.2f} "
        f"routed_slots={summary.total_routed_expert_slots} "
        f"shared_slots={summary.total_shared_expert_slots} "
        f"ep_mode={summary.expert_parallel_mode} "
        f"ep_size={summary.expert_parallel_size} "
        f"experts_per_ep_rank={summary.experts_per_parallel_rank} "
        f"ep_even_split={even_split}"
    )


def format_parameter_summary(model: nn.Module) -> str:
    total = count_parameters(model)
    trainable = count_trainable_parameters(model)
    active = count_active_parameters_per_token(model)
    share = active / total if total else 0.0
    return (
        f"params_total={total:,} params_trainable={trainable:,} "
        f"params_active_token={active:,} params_active_share={share:.2f}"
    )


@dataclass(frozen=True, slots=True)
class FeedForwardSummary:
    modules: int
    variants: tuple[str, ...]
    gated_modules: int
    gelu_modules: int
    hidden_dims: tuple[int, ...]
    gated_hidden_scales: tuple[float, ...]
    gate_activations: tuple[str, ...]

    @property
    def matches_glu_contract(self) -> bool:
        return self.modules > 0 and self.gated_modules + self.gelu_modules == self.modules

    def as_dict(self) -> dict[str, object]:
        return asdict(self) | {
            "matches_glu_contract": self.matches_glu_contract,
            "parameter_budget_note": "gated_variants_use_2_3_hidden_scale",
        }


def _feed_forward_gate_activation_name(variant: str) -> str:
    return {
        "swiglu": "silu",
        "geglu": "gelu",
        "glu": "sigmoid",
        "bilinear": "linear",
        "gelu": "-",
    }.get(variant, "unknown")


def feed_forward_summary(model: nn.Module) -> FeedForwardSummary:
    base_model = cast(nn.Module, getattr(model, "_orig_mod", model))
    modules = [module for module in base_model.modules() if isinstance(module, FeedForward)]
    variants = tuple(sorted({module.variant for module in modules}))
    gated_modules = sum(int(module.gate_projection is not None) for module in modules)
    gelu_modules = sum(int(module.net is not None) for module in modules)
    hidden_dims = tuple(sorted({int(module.hidden_dim) for module in modules}))
    gated_hidden_scales = tuple(sorted({float(module.gated_hidden_scale) for module in modules}))
    gate_activations = tuple(
        sorted({_feed_forward_gate_activation_name(module.variant) for module in modules})
    )
    return FeedForwardSummary(
        modules=len(modules),
        variants=variants,
        gated_modules=gated_modules,
        gelu_modules=gelu_modules,
        hidden_dims=hidden_dims,
        gated_hidden_scales=gated_hidden_scales,
        gate_activations=gate_activations,
    )


def format_feed_forward_summary(model: nn.Module) -> str:
    summary = feed_forward_summary(model)
    variants = ",".join(summary.variants) or "-"
    hidden_dims = ",".join(str(value) for value in summary.hidden_dims) or "-"
    scales = ",".join(f"{value:g}" for value in summary.gated_hidden_scales) or "-"
    activations = ",".join(summary.gate_activations) or "-"
    contract = "ok" if summary.matches_glu_contract else "abweichend"
    return (
        "FeedForward: "
        f"contract={contract} "
        f"modules={summary.modules} "
        f"variant={variants} "
        f"gated={summary.gated_modules} "
        f"gelu_legacy={summary.gelu_modules} "
        f"hidden={hidden_dims} "
        f"gate={activations} "
        f"gated_hidden_scale={scales}"
    )


@dataclass(frozen=True, slots=True)
class AttentionKernelSummary:
    modules: int
    uses_torch_sdpa: bool
    causal_attention: bool
    persistent_causal_mask_buffers: int
    dropout_probabilities: tuple[float, ...]
    num_heads: tuple[int, ...]
    head_dims: tuple[int, ...]
    qkv_projection_ratios: tuple[float, ...]
    score_scale_key_dims: tuple[int, ...]
    softmax_normalized_attention: bool
    value_weighted_sum: bool
    context_length: int | None
    position_encoding: str
    rope_theta: float | None
    learned_position_table: bool
    fused_qkv_projection: bool
    backend_selection: str

    @property
    def matches_memory_efficient_contract(self) -> bool:
        return (
            self.modules > 0
            and self.uses_torch_sdpa
            and self.causal_attention
            and self.persistent_causal_mask_buffers == 0
        )

    @property
    def uses_rotary_position_embedding(self) -> bool:
        return self.position_encoding == "rope" and not self.learned_position_table

    @property
    def exposes_parallel_attention_geometry(self) -> bool:
        return (
            self.modules > 0
            and bool(self.num_heads)
            and bool(self.head_dims)
            and all(heads > 0 for heads in self.num_heads)
            and all(dim > 0 for dim in self.head_dims)
            and self.fused_qkv_projection
        )

    @property
    def score_scale_denominators(self) -> tuple[float, ...]:
        return tuple(math.sqrt(float(value)) for value in self.score_scale_key_dims)

    @property
    def matches_scaled_dot_product_contract(self) -> bool:
        return (
            self.modules > 0
            and self.uses_torch_sdpa
            and bool(self.qkv_projection_ratios)
            and all(math.isclose(value, 3.0) for value in self.qkv_projection_ratios)
            and bool(self.score_scale_key_dims)
            and all(value > 0 for value in self.score_scale_key_dims)
            and self.softmax_normalized_attention
            and self.value_weighted_sum
        )

    def as_dict(self) -> dict[str, object]:
        return asdict(self) | {
            "matches_memory_efficient_contract": self.matches_memory_efficient_contract,
            "exposes_parallel_attention_geometry": self.exposes_parallel_attention_geometry,
            "uses_rotary_position_embedding": self.uses_rotary_position_embedding,
            "score_scale_denominators": self.score_scale_denominators,
            "matches_scaled_dot_product_contract": self.matches_scaled_dot_product_contract,
            "attention_mask": "none_with_is_causal_true",
        }


def attention_kernel_summary(model: nn.Module) -> AttentionKernelSummary:
    base_model = cast(nn.Module, getattr(model, "_orig_mod", model))
    attention_modules = [
        module for module in base_model.modules() if isinstance(module, CausalSelfAttention)
    ]
    causal_mask_buffers = sum(int(name.endswith("causal_mask")) for name in base_model.state_dict())
    dropouts = tuple(sorted({float(module.dropout) for module in attention_modules}))
    num_heads = tuple(sorted({int(module.num_heads) for module in attention_modules}))
    head_dims = tuple(sorted({int(module.head_dim) for module in attention_modules}))
    qkv_projection_ratios = tuple(
        sorted(
            {
                float(module.qkv.out_features / module.qkv.in_features)
                for module in attention_modules
            },
        )
    )
    score_scale_key_dims = tuple(sorted({int(module.head_dim) for module in attention_modules}))
    config = getattr(base_model, "config", None)
    context_length = getattr(config, "context_length", None)
    position_encoding = getattr(config, "position_encoding", "learned")
    rope_theta = getattr(config, "rope_theta", None)
    learned_position_table = isinstance(
        getattr(base_model, "position_embedding", None),
        nn.Embedding,
    )
    fused_qkv_projection = all(
        module.qkv.in_features == module.proj.in_features
        and module.qkv.out_features == 3 * module.proj.out_features
        and module.proj.in_features == module.proj.out_features
        for module in attention_modules
    )
    return AttentionKernelSummary(
        modules=len(attention_modules),
        uses_torch_sdpa=bool(attention_modules),
        causal_attention=bool(attention_modules),
        persistent_causal_mask_buffers=causal_mask_buffers,
        dropout_probabilities=dropouts,
        num_heads=num_heads,
        head_dims=head_dims,
        qkv_projection_ratios=qkv_projection_ratios,
        score_scale_key_dims=score_scale_key_dims,
        softmax_normalized_attention=bool(attention_modules),
        value_weighted_sum=bool(attention_modules),
        context_length=context_length if isinstance(context_length, int) else None,
        position_encoding=position_encoding if isinstance(position_encoding, str) else "unknown",
        rope_theta=rope_theta if isinstance(rope_theta, float) else None,
        learned_position_table=learned_position_table,
        fused_qkv_projection=fused_qkv_projection,
        backend_selection="torch_scaled_dot_product_attention_runtime_dispatch",
    )


def format_attention_kernel_summary(model: nn.Module) -> str:
    summary = attention_kernel_summary(model)
    dropout = ",".join(f"{value:g}" for value in summary.dropout_probabilities) or "-"
    heads = ",".join(str(value) for value in summary.num_heads) or "-"
    head_dims = ",".join(str(value) for value in summary.head_dims) or "-"
    qkv_ratios = ",".join(f"{value:g}" for value in summary.qkv_projection_ratios) or "-"
    score_scales = ",".join(f"1/sqrt({value})" for value in summary.score_scale_key_dims) or "-"
    context = str(summary.context_length) if summary.context_length is not None else "-"
    rope_theta = f"{summary.rope_theta:g}" if summary.rope_theta is not None else "-"
    contract = "ok" if summary.matches_memory_efficient_contract else "abweichend"
    return (
        "Attention: "
        f"contract={contract} "
        f"torch_sdpa={'ja' if summary.uses_torch_sdpa else 'nein'} "
        f"causal={'ja' if summary.causal_attention else 'nein'} "
        f"modules={summary.modules} "
        f"heads={heads} "
        f"head_dim={head_dims} "
        f"context={context} "
        f"pos={summary.position_encoding} "
        f"rope_theta={rope_theta} "
        f"learned_pos_table={'ja' if summary.learned_position_table else 'nein'} "
        f"qkv_fused={'ja' if summary.fused_qkv_projection else 'nein'} "
        f"qkv_ratio={qkv_ratios} "
        f"score_scale={score_scales} "
        f"softmax={'ja' if summary.softmax_normalized_attention else 'nein'} "
        f"value_sum={'ja' if summary.value_weighted_sum else 'nein'} "
        f"causal_mask_buffers={summary.persistent_causal_mask_buffers} "
        f"dropout={dropout} "
        "flash_backend=PyTorch_runtime_dispatch "
        "work_partitioning=backend"
    )


@dataclass(frozen=True, slots=True)
class LayerNormSummary:
    modules: int
    expected_modules: int
    transformer_blocks: int
    pre_layer_norm_blocks: int
    final_layer_norm: bool
    eps_values: tuple[float, ...]
    affine_parameters: int

    @property
    def matches_pre_layer_norm_contract(self) -> bool:
        return (
            self.modules == self.expected_modules
            and self.pre_layer_norm_blocks == self.transformer_blocks
            and self.final_layer_norm
        )

    def as_dict(self) -> dict[str, object]:
        return asdict(self) | {
            "matches_pre_layer_norm_contract": self.matches_pre_layer_norm_contract,
            "train_eval_statistics": "same_input_statistics",
        }


def layer_norm_summary(model: nn.Module) -> LayerNormSummary:
    base_model = cast(nn.Module, getattr(model, "_orig_mod", model))
    layer_norm_modules = [
        module for module in base_model.modules() if isinstance(module, nn.LayerNorm)
    ]
    transformer_blocks = [
        module for module in base_model.modules() if isinstance(module, TransformerBlock)
    ]
    pre_layer_norm_blocks = sum(
        int(isinstance(block.norm1, nn.LayerNorm) and isinstance(block.norm2, nn.LayerNorm))
        for block in transformer_blocks
    )
    final_layer_norm = isinstance(getattr(base_model, "norm", None), nn.LayerNorm)
    expected_modules = (
        2 * len(transformer_blocks) + 1 if transformer_blocks else len(layer_norm_modules)
    )
    affine_parameters = sum(
        parameter.numel()
        for module in layer_norm_modules
        for parameter in module.parameters(recurse=False)
    )
    eps_values = tuple(sorted({float(module.eps) for module in layer_norm_modules}))
    return LayerNormSummary(
        modules=len(layer_norm_modules),
        expected_modules=expected_modules,
        transformer_blocks=len(transformer_blocks),
        pre_layer_norm_blocks=pre_layer_norm_blocks,
        final_layer_norm=final_layer_norm,
        eps_values=eps_values,
        affine_parameters=affine_parameters,
    )


def format_layer_norm_summary(model: nn.Module) -> str:
    summary = layer_norm_summary(model)
    eps = ",".join(f"{value:g}" for value in summary.eps_values) or "-"
    contract = "ok" if summary.matches_pre_layer_norm_contract else "abweichend"
    return (
        "LayerNorm: "
        f"contract={contract} "
        f"pre_ln_blocks={summary.pre_layer_norm_blocks}/{summary.transformer_blocks} "
        f"final_ln={'ja' if summary.final_layer_norm else 'nein'} "
        f"modules={summary.modules}/{summary.expected_modules} "
        f"eps={eps} "
        f"affine_params={summary.affine_parameters:,} "
        "train_eval_stats=gleich"
    )


def estimate_kv_cache_bytes(
    config: ModelConfig,
    *,
    batch_size: int = 1,
    sequence_length: int | None = None,
    dtype_bytes: int = 2,
) -> int:
    """Estimate classic Transformer KV-cache memory for inference planning.

    The current attention layer recomputes keys and values during generation.
    This estimate still matters for long-context planning because any future
    cached inference path has to budget one key and one value vector per layer,
    token and batch item.
    """

    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein.")
    if dtype_bytes < 1:
        raise ValueError("dtype_bytes muss mindestens 1 sein.")

    resolved_sequence_length = config.context_length if sequence_length is None else sequence_length
    if resolved_sequence_length < 1:
        raise ValueError("sequence_length muss mindestens 1 sein.")

    return (
        2
        * batch_size
        * resolved_sequence_length
        * config.num_layers
        * config.embed_dim
        * dtype_bytes
    )


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 0:
        raise ValueError("num_bytes darf nicht negativ sein.")

    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)}B"
            return f"{value:.2f}{unit}"
        value /= 1024
    return f"{value:.2f}TiB"


def format_kv_cache_estimate(
    config: ModelConfig,
    *,
    batch_size: int,
    sequence_length: int | None = None,
    dtype_bytes: int = 2,
) -> str:
    sequence = config.context_length if sequence_length is None else sequence_length
    size = estimate_kv_cache_bytes(
        config,
        batch_size=batch_size,
        sequence_length=sequence,
        dtype_bytes=dtype_bytes,
    )
    return (
        f"kv_cache_classic={format_bytes(size)} context={sequence:,} "
        f"batch={batch_size} dtype_bytes={dtype_bytes}"
    )


def moe_routing_metrics(model: nn.Module) -> dict[str, int | float]:
    moe_layers = [
        module for module in model.modules() if isinstance(module, SparseMixtureOfExperts)
    ]
    if not moe_layers:
        return {}

    counts = torch.stack([layer.last_expert_counts for layer in moe_layers]).sum(dim=0)
    total_routes = int(counts.sum().item())
    if total_routes == 0:
        return {"moe_layers": len(moe_layers), "moe_routes": 0}

    utilization = float((counts > 0).to(torch.float32).mean().item())
    dead_experts = int((counts == 0).sum().item())
    max_share = float((counts.max().to(torch.float32) / total_routes).item())
    balance_loss = sum(float(layer.last_router_balance_loss) for layer in moe_layers) / len(
        moe_layers
    )
    z_loss = sum(float(layer.last_router_z_loss) for layer in moe_layers) / len(moe_layers)
    entropy = sum(float(layer.last_router_entropy) for layer in moe_layers) / len(moe_layers)
    top1 = sum(float(layer.last_router_top1_confidence) for layer in moe_layers) / len(moe_layers)
    return {
        "moe_layers": len(moe_layers),
        "moe_routes": total_routes,
        "moe_util": utilization,
        "moe_dead": dead_experts,
        "moe_max_share": max_share,
        "moe_entropy": entropy,
        "moe_top1": top1,
        "moe_balance": balance_loss,
        "moe_z": z_loss,
    }


def format_moe_routing_stats(model: nn.Module) -> str:
    metrics = moe_routing_metrics(model)
    if not metrics:
        return ""
    if metrics.get("moe_routes") == 0:
        return f"moe_layers={int(metrics['moe_layers'])} moe_routes=0"
    return (
        f"moe_layers={int(metrics['moe_layers'])} moe_util={float(metrics['moe_util']):.2f} "
        f"moe_dead={int(metrics['moe_dead'])} "
        f"moe_max_share={float(metrics['moe_max_share']):.2f} "
        f"moe_entropy={float(metrics['moe_entropy']):.2f} "
        f"moe_top1={float(metrics['moe_top1']):.2f} "
        f"moe_balance={float(metrics['moe_balance']):.3f} "
        f"moe_z={float(metrics['moe_z']):.3f}"
    )
