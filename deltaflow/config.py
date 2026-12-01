from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FlowDeltaConfig:
    """Paper-facing DeltaFlow configuration.

    Defaults instantiate DeltaFlow-P exactly: a 12-layer 3D1A stack, parallel
    prefix-preserving GDN scans, noise-adaptive decay/write control, no learned
    positional table, and scheduled Temporal State Consistency (TSC).
    """

    text_encoder_dim: int = 512
    vocab_size: int = 32100  # len(T5 tokenizer); the released checkpoints use 32100 rows
    max_length: int = 1024

    hidden_size: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    bottleneck_dim: int = 128
    dropout: float = 0.0

    num_time_tokens: int = 4
    num_self_cond_cfg_tokens: int = 4
    num_model_mode_tokens: int = 4
    self_conditioning: bool = True

    model_variant: str = "deltaflow-p"
    scan_mode: str = "parallel"  # "parallel" (P) or "alternating" (A)
    attention_every: int = 4
    gdn_num_heads: int | None = None
    gdn_head_dim: int | None = None
    gdn_expand_v: float = 1.0
    gdn_conv_size: int = 4
    denoiser_force_fp32: bool = True

    tsc_loss_weight: float = 0.05
    tsc_layer: int = 6
    tsc_target_clean_mix: float = 0.5
    tsc_decay_start_frac: float = 0.5
    tsc_decay_end_frac: float = 0.9

    denoiser_p_mean: float = -1.5
    denoiser_p_std: float = 0.8
    denoiser_noise_scale: float = 2.0
    t_eps: float = 0.05

    decoder_prob: float = 0.2
    decoder_noise_scale: float = 5.0
    decoder_p_mean: float = 0.8
    decoder_p_std: float = 0.8
    self_cond_prob: float = 0.5
    self_cond_cfg_min: float = 0.5
    self_cond_cfg_max: float = 5.0
    self_cond_cfg_guided_target: bool = True
    final_layer_zero_init: bool = True

    def __post_init__(self) -> None:
        if self.scan_mode not in {"parallel", "alternating"}:
            raise ValueError("scan_mode must be 'parallel' or 'alternating'")
        if self.depth <= 0 or self.attention_every <= 0:
            raise ValueError("depth and attention_every must be positive")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not 0.0 <= self.tsc_decay_start_frac < self.tsc_decay_end_frac <= 1.0:
            raise ValueError("TSC decay must satisfy 0 <= start < end <= 1")
        if not 0.0 <= self.tsc_target_clean_mix <= 1.0:
            raise ValueError("tsc_target_clean_mix must be in [0, 1]")
