from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FlowDeltaConfig
from .reverse import reverse_body


_ROPE_CACHE: dict[tuple[str, int, str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


_FUSED_INFERENCE = False


def set_fused_inference(enabled: bool) -> None:
    """Enable the Triton inference kernels (CUDA, BF16 autocast, no padding mask)."""

    global _FUSED_INFERENCE
    _FUSED_INFERENCE = bool(enabled)


def _fla_chunk_with_gate():
    """The fused path needs FLA >= 0.5 (``use_gate_in_kernel``); older releases drop it silently."""

    import inspect

    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    if "use_gate_in_kernel" not in inspect.signature(chunk_gated_delta_rule).parameters:
        raise RuntimeError(
            "set_fused_inference(True) requires flash-linear-attention==0.5.1 "
            "(chunk_gated_delta_rule must accept use_gate_in_kernel)"
        )
    return chunk_gated_delta_rule


def _fused_inference_enabled(x: torch.Tensor) -> bool:
    return (
        _FUSED_INFERENCE
        and x.is_cuda
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled()
        and torch.get_autocast_gpu_dtype() == torch.bfloat16
    )


def _init_xavier_linear(module: nn.Linear) -> None:
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def _init_xavier_conv1d(module: nn.Conv1d) -> None:
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def _valid_lengths(attention_mask: torch.Tensor | None, seq_len: int, batch: int, device: torch.device) -> torch.Tensor:
    if attention_mask is None:
        return torch.full((batch,), seq_len, dtype=torch.long, device=device)
    return attention_mask.to(device=device, dtype=torch.long).sum(dim=1)


def _reverse_body_sequence(
    x: torch.Tensor,
    prefix_len: int,
    attention_mask: torch.Tensor | None = None,
    valid_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    lengths = valid_lengths
    if lengths is None:
        lengths = _valid_lengths(attention_mask, x.shape[1], x.shape[0], x.device)
    return reverse_body(x, prefix_len, valid_lengths=lengths)


def _apply_body_rope(
    x: torch.Tensor,
    *,
    prefix_len: int,
    seq_dim: int,
    head_dim: int,
) -> torch.Tensor:
    """Apply RoPE to body tokens while leaving all conditioning tokens fixed."""

    body_len = x.shape[seq_dim] - prefix_len
    if body_len <= 0:
        return x
    if head_dim % 2:
        raise ValueError("RoPE requires an even head dimension")
    prefix = x.narrow(seq_dim, 0, prefix_len)
    body = x.narrow(seq_dim, prefix_len, body_len)
    device_index = x.device.index if x.device.index is not None else -1
    cache_key = (x.device.type, device_index, str(body.dtype), body_len, head_dim)
    cached = _ROPE_CACHE.get(cache_key)
    if cached is None:
        dims = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
        inv_freq = torch.exp(-math.log(10000.0) * dims / head_dim)
        positions = torch.arange(body_len, device=x.device, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]
        cached = (angles.cos().to(body.dtype), angles.sin().to(body.dtype))
        _ROPE_CACHE[cache_key] = cached
    view_shape = [1] * body.ndim
    view_shape[seq_dim] = body_len
    view_shape[-1] = head_dim // 2
    cos = cached[0].reshape(view_shape)
    sin = cached[1].reshape(view_shape)
    even, odd = body[..., 0::2], body[..., 1::2]
    rotated = torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)
    return torch.cat((prefix, rotated), dim=seq_dim) if prefix_len else rotated


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y.to(x.dtype) * self.weight).to(x.dtype)


class GatedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype) * F.silu(gate)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        original_shape = t.shape
        angles = t.float().reshape(-1, 1) * freqs[None]
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
        dtype = next(self.parameters()).dtype
        return self.mlp(embedding.to(dtype)).reshape(*original_shape, -1)


class BottleneckTextProj(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, bottleneck_dim: int):
        super().__init__()
        self.proj1 = nn.Linear(in_dim, bottleneck_dim, bias=False)
        self.proj2 = nn.Linear(bottleneck_dim, hidden_size)
        _init_xavier_linear(self.proj1)
        _init_xavier_linear(self.proj2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj2(self.proj1(x))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        _init_xavier_linear(self.w12)
        _init_xavier_linear(self.w3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(value) * gate))


class CausalDepthwiseShortConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=dim,
            bias=False,
        )
        _init_xavier_conv1d(self.conv)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if attention_mask is not None:
            x = x * attention_mask[:, :, None].to(x.dtype)
        seq_len = x.shape[1]
        y = self.conv(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        y = F.silu(y)
        if attention_mask is not None:
            y = y * attention_mask[:, :, None].to(y.dtype)
        return y


def _gdn_reference_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Explicit paper recurrence used by CPU tests and numerical inspection."""

    q32 = F.normalize(q.float(), dim=-1)
    k32 = F.normalize(k.float(), dim=-1)
    v32 = v.float()
    beta32 = beta.float()
    batch, seq_len, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    state = torch.zeros(batch, heads, key_dim, value_dim, device=q.device)
    outputs: list[torch.Tensor] = []
    scale = key_dim**-0.5
    for index in range(seq_len):
        retain = log_decay[:, index].float().exp()[..., None, None]
        state_bar = state * retain
        key = k32[:, index]
        value = v32[:, index]
        read_at_key = torch.einsum("bhd,bhdv->bhv", key, state_bar)
        residual = beta32[:, index, :, None] * (value - read_at_key)
        state = state_bar + key[..., None] * residual[..., None, :]
        outputs.append(scale * torch.einsum("bhd,bhdv->bhv", q32[:, index], state))
    return torch.stack(outputs, dim=1).to(q.dtype)


def _gdn_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    if not q.is_cuda:
        return _gdn_reference_scan(q, k, v, log_decay, beta)
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError as exc:
        raise RuntimeError(
            "CUDA DeltaFlow requires flash-linear-attention==0.5.1; "
            "install requirements.txt."
        ) from exc
    output, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=log_decay,
        beta=beta,
        scale=q.shape[-1] ** -0.5,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
        use_qk_l2norm_in_kernel=True,
    )
    return output


class DeltaFlowGDNMixer(nn.Module):
    """The two paper GDN realizations with one shared parameter set."""

    def __init__(self, config: FlowDeltaConfig, *, gdn_ordinal: int):
        super().__init__()
        self.scan_mode = config.scan_mode
        self.reverse_only = self.scan_mode == "alternating" and gdn_ordinal % 2 == 0
        self.hidden_size = config.hidden_size
        self.num_heads = config.gdn_num_heads or config.num_heads
        self.head_dim = config.gdn_head_dim or config.hidden_size // self.num_heads
        self.head_v_dim = int(self.head_dim * config.gdn_expand_v)
        if self.num_heads * self.head_dim != config.hidden_size:
            raise ValueError("paper GDN requires num_heads * head_dim == hidden_size")
        if self.num_heads * self.head_v_dim != config.hidden_size:
            raise ValueError("paper GDN requires value width == hidden_size")
        self.key_dim = self.num_heads * self.head_dim
        self.value_dim = self.num_heads * self.head_v_dim

        split_sizes = (
            self.key_dim,
            self.key_dim,
            self.value_dim,
            self.value_dim,
            self.num_heads,
            self.num_heads,
        )
        self._split_sizes = split_sizes
        self.core_proj = nn.Linear(config.hidden_size, sum(split_sizes), bias=False)
        _init_xavier_linear(self.core_proj)

        self.q_conv = CausalDepthwiseShortConv(self.key_dim, config.gdn_conv_size)
        self.k_conv = CausalDepthwiseShortConv(self.key_dim, config.gdn_conv_size)
        self.v_conv = CausalDepthwiseShortConv(self.value_dim, config.gdn_conv_size)

        initial_a = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(initial_a.log())
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(self.num_heads) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        self.t_decay_proj = nn.Linear(config.hidden_size, self.num_heads)
        self.t_beta_proj = nn.Linear(config.hidden_size, self.num_heads)
        nn.init.zeros_(self.t_decay_proj.weight)
        nn.init.zeros_(self.t_decay_proj.bias)
        nn.init.zeros_(self.t_beta_proj.weight)
        nn.init.zeros_(self.t_beta_proj.bias)

        self.o_norm = GatedRMSNorm(self.head_v_dim)
        self.o_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)
        _init_xavier_linear(self.o_proj)

    def _fused_forward(
        self, x: torch.Tensor, *, prefix_len: int, t_emb: torch.Tensor
    ) -> torch.Tensor:
        """Inference-only path: two Triton kernels around the same FLA chunk scan.

        Covers padding-free BF16 inference; gives the same outputs as the reference
        path below (checked on H100 and L40S; other GPUs can differ by rounding).
        """
        from .kernels.fused_infer import lion_merge_norm, lion_prep

        chunk_gated_delta_rule = _fla_chunk_with_gate()

        cp = self.core_proj(x).contiguous()
        conv_w = torch.cat(
            [
                self.q_conv.conv.weight[:, 0, :],
                self.k_conv.conv.weight[:, 0, :],
                self.v_conv.conv.weight[:, 0, :],
            ],
            dim=0,
        ).contiguous()
        parallel = self.scan_mode == "parallel"
        gate_off = 2 * self.key_dim + self.value_dim
        q, k, v, g, beta = lion_prep(
            cp,
            conv_w,
            self.t_decay_proj(t_emb),
            self.t_beta_proj(t_emb),
            prefix_len=max(0, min(int(prefix_len), x.shape[1])),
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            decay_off=gate_off + self.value_dim,
            beta_off=gate_off + self.value_dim + self.num_heads,
            ndir=2 if parallel else 1,
            reverse=self.reverse_only,
        )
        y, _ = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=1.0 / math.sqrt(self.head_dim),
            initial_state=None,
            output_final_state=False,
            cu_seqlens=None,
            use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        o = lion_merge_norm(
            y.contiguous(),
            cp,
            self.o_norm.weight,
            prefix_len=max(0, min(int(prefix_len), x.shape[1])),
            gate_off=gate_off,
            eps=self.o_norm.eps,
            merge=parallel,
            reverse=self.reverse_only,
        )
        return self.o_proj(o)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.core_proj(x).split(self._split_sizes, dim=-1)

    def _directional_scan(
        self,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        decay_raw: torch.Tensor,
        beta_raw: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq_len, _ = q_raw.shape
        q = self.q_conv(q_raw, attention_mask).reshape(
            batch, seq_len, self.num_heads, self.head_dim
        )
        k = self.k_conv(k_raw, attention_mask).reshape(
            batch, seq_len, self.num_heads, self.head_dim
        )
        v = self.v_conv(v_raw, attention_mask).reshape(
            batch, seq_len, self.num_heads, self.head_v_dim
        )
        beta = beta_raw.sigmoid()
        log_decay = -torch.exp(self.A_log.float())[None, None, :] * F.softplus(
            decay_raw.float() + self.dt_bias.float()[None, None, :]
        )
        if attention_mask is not None:
            valid = attention_mask[:, :, None].bool()
            q = q * valid[..., None].to(q.dtype)
            k = k * valid[..., None].to(k.dtype)
            v = v * valid[..., None].to(v.dtype)
            beta = beta * valid.to(beta.dtype)
            log_decay = torch.where(valid, log_decay, torch.zeros_like(log_decay))
        return _gdn_scan(q, k, v, log_decay, beta)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        prefix_len: int,
        t_emb: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None and not self.training and _fused_inference_enabled(x) and self.head_dim == 64:
            return self._fused_forward(x, prefix_len=prefix_len, t_emb=t_emb)
        if valid_lengths is None:
            valid_lengths = _valid_lengths(
                attention_mask, x.shape[1], x.shape[0], x.device
            )
        q, k, v, gate, decay, beta = self._project(x)
        decay_shift = self.t_decay_proj(t_emb)[:, None, :]
        beta_shift = self.t_beta_proj(t_emb)[:, None, :]
        decay = decay + decay_shift
        beta = beta + beta_shift

        if self.scan_mode == "parallel":
            packed_mask = (
                None
                if attention_mask is None
                else torch.cat((attention_mask, attention_mask), dim=0)
            )
            packed_output = self._directional_scan(
                torch.cat(
                    (
                        q,
                        _reverse_body_sequence(
                            q, prefix_len, attention_mask, valid_lengths
                        ),
                    ),
                    dim=0,
                ),
                torch.cat(
                    (
                        k,
                        _reverse_body_sequence(
                            k, prefix_len, attention_mask, valid_lengths
                        ),
                    ),
                    dim=0,
                ),
                torch.cat(
                    (
                        v,
                        _reverse_body_sequence(
                            v, prefix_len, attention_mask, valid_lengths
                        ),
                    ),
                    dim=0,
                ),
                torch.cat(
                    (
                        decay,
                        _reverse_body_sequence(
                            decay, prefix_len, attention_mask, valid_lengths
                        ),
                    ),
                    dim=0,
                ),
                torch.cat(
                    (
                        beta,
                        _reverse_body_sequence(
                            beta, prefix_len, attention_mask, valid_lengths
                        ),
                    ),
                    dim=0,
                ),
                packed_mask,
            )
            forward, backward = packed_output.chunk(2, dim=0)
            backward = _reverse_body_sequence(
                backward, prefix_len, attention_mask, valid_lengths
            )
            scan_output = 0.5 * (forward + backward)
        else:
            if self.reverse_only:
                scan_output = self._directional_scan(
                    _reverse_body_sequence(q, prefix_len, attention_mask, valid_lengths),
                    _reverse_body_sequence(k, prefix_len, attention_mask, valid_lengths),
                    _reverse_body_sequence(v, prefix_len, attention_mask, valid_lengths),
                    _reverse_body_sequence(decay, prefix_len, attention_mask, valid_lengths),
                    _reverse_body_sequence(beta, prefix_len, attention_mask, valid_lengths),
                    attention_mask,
                )
                scan_output = _reverse_body_sequence(
                    scan_output, prefix_len, attention_mask, valid_lengths
                )
            else:
                scan_output = self._directional_scan(q, k, v, decay, beta, attention_mask)

        batch, seq_len = x.shape[:2]
        scan_output = scan_output.reshape(
            batch, seq_len, self.num_heads, self.head_v_dim
        )
        gate = gate.reshape(batch, seq_len, self.num_heads, self.head_v_dim)
        output = self.o_norm(scan_output, gate).reshape(batch, seq_len, self.value_dim)
        output = self.o_proj(output)
        if attention_mask is not None:
            output = output * attention_mask[:, :, None].to(output.dtype)
        return output


class NonCausalAttentionMixer(nn.Module):
    """ELF full attention: packed QKV, Q/K RMSNorm, body RoPE, no causal mask."""

    def __init__(self, config: FlowDeltaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        _init_xavier_linear(self.qkv)
        _init_xavier_linear(self.proj)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        prefix_len: int,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(
            batch, seq_len, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)
        q = _apply_body_rope(
            self.q_norm(q), prefix_len=prefix_len, seq_dim=2, head_dim=self.head_dim
        )
        k = _apply_body_rope(
            self.k_norm(k), prefix_len=prefix_len, seq_dim=2, head_dim=self.head_dim
        )
        sdpa_mask = None
        if attention_mask is not None:
            sdpa_mask = attention_mask[:, None, None, :].bool()
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
        )
        output = output.transpose(1, 2).reshape(batch, seq_len, self.hidden_size)
        output = self.proj(output.to(x.dtype))
        if attention_mask is not None:
            output = output * attention_mask[:, :, None].to(output.dtype)
        return output


class FlowDeltaBlock(nn.Module):
    def __init__(self, config: FlowDeltaConfig, *, layer_idx: int, gdn_ordinal: int | None):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size)
        if gdn_ordinal is None:
            self.mixer: nn.Module = NonCausalAttentionMixer(config)
        else:
            self.mixer = DeltaFlowGDNMixer(config, gdn_ordinal=gdn_ordinal)
        self.norm2 = RMSNorm(config.hidden_size)
        self.mlp = SwiGLUFFN(
            config.hidden_size,
            int(config.hidden_size * config.mlp_ratio),
            config.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        prefix_len: int,
        t_emb: torch.Tensor,
        valid_lengths: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm1(x)
        if isinstance(self.mixer, DeltaFlowGDNMixer):
            mixed = self.mixer(
                normalized,
                attention_mask=attention_mask,
                prefix_len=prefix_len,
                t_emb=t_emb,
                valid_lengths=valid_lengths,
            )
        else:
            mixed = self.mixer(
                normalized,
                attention_mask=attention_mask,
                prefix_len=prefix_len,
            )
        x = x + mixed
        return x + self.mlp(self.norm2(x))


class FlowDeltaModel(nn.Module):
    """DeltaFlow-A / DeltaFlow-P denoiser (ELF interface: prefix tokens + text body)."""

    def __init__(self, config: FlowDeltaConfig):
        super().__init__()
        self.config = config
        self.self_cond_proj = nn.Linear(2 * config.text_encoder_dim, config.text_encoder_dim)
        _init_xavier_linear(self.self_cond_proj)
        self.text_proj = BottleneckTextProj(
            config.text_encoder_dim, config.hidden_size, config.bottleneck_dim
        )
        self.t_embedder = TimestepEmbedder(config.hidden_size)
        self.t_emb_tokens = nn.Parameter(
            torch.randn(1, config.num_time_tokens, config.hidden_size) * 0.02
        )
        self.self_cond_cfg_embedder = TimestepEmbedder(config.hidden_size)
        self.self_cond_cfg_tokens = nn.Parameter(
            torch.randn(1, config.num_self_cond_cfg_tokens, config.hidden_size) * 0.02
        )
        self.mode_tokens = nn.Parameter(
            torch.randn(1, config.num_model_mode_tokens, config.hidden_size) * 0.02
        )

        blocks: list[FlowDeltaBlock] = []
        gdn_ordinal = 0
        for layer_idx in range(config.depth):
            is_attention = (layer_idx + 1) % config.attention_every == 0
            if is_attention:
                ordinal = None
            else:
                gdn_ordinal += 1
                ordinal = gdn_ordinal
            blocks.append(
                FlowDeltaBlock(config, layer_idx=layer_idx, gdn_ordinal=ordinal)
            )
        self.blocks = nn.ModuleList(blocks)

        self.final_norm = RMSNorm(config.hidden_size)
        self.final = nn.Linear(config.hidden_size, config.text_encoder_dim)
        if config.final_layer_zero_init:
            nn.init.zeros_(self.final.weight)
        else:
            nn.init.xavier_uniform_(self.final.weight)
        nn.init.zeros_(self.final.bias)

        self.decoder_proj = nn.Linear(config.hidden_size, config.text_encoder_dim)
        self.decoder_unembed = nn.Linear(config.text_encoder_dim, config.vocab_size)
        _init_xavier_linear(self.decoder_proj)
        _init_xavier_linear(self.decoder_unembed)

    def _prefix(
        self,
        t: torch.Tensor,
        self_cond_cfg_scale: torch.Tensor | None,
        decoder_step_active: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = t.shape[0]
        t_emb = self.t_embedder(t)
        time_tokens = self.t_emb_tokens.expand(batch, -1, -1) + t_emb[:, None, :]
        if self_cond_cfg_scale is None:
            self_cond_cfg_scale = torch.ones(batch, device=t.device, dtype=t.dtype)
        cfg_emb = self.self_cond_cfg_embedder(self_cond_cfg_scale)
        cfg_tokens = self.self_cond_cfg_tokens.expand(batch, -1, -1) + cfg_emb[:, None, :]
        mode_gate = 1.0 if decoder_step_active else 0.0
        mode_tokens = self.mode_tokens.expand(batch, -1, -1) * mode_gate
        # This is the order used by the released A/P experiments.
        return torch.cat((mode_tokens, time_tokens, cfg_tokens), dim=1), t_emb

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        x_self_cond: torch.Tensor | None = None,
        self_cond_cfg_scale: torch.Tensor | None = None,
        decoder_step_active: bool = False,
        return_state_repr: bool = False,
        state_repr_layer: int | None = None,
        return_decoder_logits: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]] | tuple[
        torch.Tensor, Optional[torch.Tensor], torch.Tensor
    ]:
        if x.ndim != 3 or x.shape[-1] != self.config.text_encoder_dim:
            raise ValueError("x must have shape [batch, sequence, text_encoder_dim]")
        if attention_mask is not None and attention_mask.shape != x.shape[:2]:
            raise ValueError("attention_mask must have shape [batch, sequence]")
        if self.config.self_conditioning:
            if x_self_cond is None:
                x_self_cond = torch.zeros_like(x)
            x = self.self_cond_proj(torch.cat((x, x_self_cond), dim=-1))
        x = self.text_proj(x)
        prefix, t_emb = self._prefix(t, self_cond_cfg_scale, decoder_step_active)

        prefix_len = prefix.shape[1]
        x = torch.cat((prefix, x), dim=1)
        full_mask = None
        if attention_mask is not None:
            control_mask = torch.ones(
                x.shape[0], prefix_len, device=x.device, dtype=attention_mask.dtype
            )
            full_mask = torch.cat((control_mask, attention_mask), dim=1)
        if attention_mask is None:
            valid_body = torch.full(
                (x.shape[0],),
                x.shape[1] - prefix_len,
                device=x.device,
                dtype=torch.long,
            )
        else:
            valid_body = attention_mask.to(device=x.device, dtype=torch.long).sum(dim=1)
        valid_lengths = valid_body + prefix_len

        state_repr = None
        selected_layer = self.config.tsc_layer if state_repr_layer is None else state_repr_layer
        selected_layer = max(1, min(self.config.depth, int(selected_layer)))
        for layer_idx, block in enumerate(self.blocks, start=1):
            x = block(
                x,
                attention_mask=full_mask,
                prefix_len=prefix_len,
                t_emb=t_emb,
                valid_lengths=valid_lengths,
            )
            if return_state_repr and layer_idx == selected_layer:
                state_repr = self.final_norm(x[:, prefix_len:])

        body = x[:, prefix_len:]
        hidden = self.final_norm(body)
        x_pred = self.final(hidden)
        decoder_logits = None
        if decoder_step_active or return_decoder_logits:
            decoder_logits = self.decoder_unembed(F.gelu(self.decoder_proj(hidden)))
        if return_state_repr:
            assert state_repr is not None
            return x_pred, decoder_logits, state_repr
        return x_pred, decoder_logits
