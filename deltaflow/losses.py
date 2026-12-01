"""DeltaFlow training objective (ELF objective + scheduled TSC).

Each micro-batch takes one branch, chosen with probability 0.8 / 0.2:
  * denoiser: x-prediction converted to velocity, MSE to the (self-conditioning
    CFG-guided) velocity target, plus Temporal State Consistency (TSC);
  * decoder: token cross-entropy of the shared-weight decoder head at t = 1.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .config import FlowDeltaConfig


def sample_timesteps(config: FlowDeltaConfig, batch: int, device) -> torch.Tensor:
    return (torch.randn(batch, device=device) * config.denoiser_p_std + config.denoiser_p_mean).sigmoid()


def sample_cfg_scale(config: FlowDeltaConfig, batch: int, device) -> torch.Tensor:
    # ELF: log-uniform on [1 + min, 1 + max], shifted back by one.
    u = torch.rand(batch, device=device)
    low, high = 1.0 + config.self_cond_cfg_min, 1.0 + config.self_cond_cfg_max
    return low * torch.exp(u * math.log(high / low)) - 1.0


def add_noise(x0, noise, t, config: FlowDeltaConfig):
    t = t[:, None, None]
    return t * x0 + (1.0 - t) * noise * config.denoiser_noise_scale


def to_velocity(x_pred, z, t, t_eps: float):
    return (x_pred - z) / torch.clamp(1.0 - t[:, None, None], min=t_eps)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def tsc_weight(config: FlowDeltaConfig, progress: float | None) -> float:
    """TSC weight: constant until ``tsc_decay_start_frac``, cosine to 0 at ``tsc_decay_end_frac``."""

    if config.tsc_loss_weight <= 0.0:
        return 0.0
    if progress is None:
        raise ValueError("train_progress is required when TSC is enabled")
    start, end = config.tsc_decay_start_frac, config.tsc_decay_end_frac
    if progress <= start:
        return config.tsc_loss_weight
    if progress >= end:
        return 0.0
    return config.tsc_loss_weight * 0.5 * (1.0 + math.cos(math.pi * (progress - start) / (end - start)))


def _decoder_branch(config: FlowDeltaConfig, device) -> bool:
    # One draw on rank 0, broadcast, so every rank takes the same branch.
    if not (dist.is_available() and dist.is_initialized()):
        return bool(torch.rand((), device=device) < config.decoder_prob)
    flag = torch.zeros((), device=device, dtype=torch.int64)
    if dist.get_rank() == 0:
        flag.fill_(int(torch.rand((), device=device) < config.decoder_prob))
    dist.broadcast(flag, src=0)
    return bool(flag.item())


def _fp32(config: FlowDeltaConfig, device):
    # The paper trains the denoiser in FP32 even if the caller enables autocast.
    if config.denoiser_force_fp32:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def deltaflow_loss(
    model,
    x0: torch.Tensor,
    target_ids: torch.Tensor,
    config: FlowDeltaConfig,
    attention_mask: Optional[torch.Tensor] = None,
    train_progress: Optional[float] = None,
    force_branch: Optional[str] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Loss for one micro-batch of encoder latents ``x0`` [B, L, 512] and their token ids."""

    batch, seq_len, _ = x0.shape
    device = x0.device
    loss_mask = (
        torch.ones(batch, seq_len, device=device, dtype=x0.dtype)
        if attention_mask is None
        else attention_mask.to(x0.dtype)
    )
    w_tsc = tsc_weight(config, train_progress)
    cfg_scale = sample_cfg_scale(config, batch, device)
    decoder = _decoder_branch(config, device) if force_branch is None else force_branch == "decoder"
    zero = torch.zeros((), device=device)

    if decoder:
        mix = (torch.randn(batch, seq_len, 1, device=device) * config.decoder_p_std + config.decoder_p_mean).sigmoid()
        z = mix * x0 + (1.0 - mix) * torch.randn_like(x0) * config.decoder_noise_scale
        x_pred, logits = model(
            z, torch.ones(batch, device=device), attention_mask=attention_mask,
            x_self_cond=torch.zeros_like(z), self_cond_cfg_scale=cfg_scale, decoder_step_active=True,
        )
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target_ids.reshape(-1), reduction="none")
        loss = masked_mean(ce.reshape(batch, seq_len), loss_mask) + x_pred.float().sum() * 0.0
        return loss, {"loss": loss.detach(), "ce_loss": loss.detach(), "decoder_active": torch.ones((), device=device)}

    t = sample_timesteps(config, batch, device)
    noise = torch.randn_like(x0)
    z = add_noise(x0, noise, t, config)
    v_target = to_velocity(x0, z, t, config.t_eps)

    # Self-conditioning (prob 0.5) with ELF's CFG-guided velocity target.
    selected = (torch.rand(batch, 1, 1, device=device) < config.self_cond_prob).to(x0.dtype)
    with torch.no_grad(), _fp32(config, device):
        x_uncond, _ = model(z, t, attention_mask=attention_mask,
                            x_self_cond=torch.zeros_like(x0), self_cond_cfg_scale=cfg_scale)
        x_uncond = x_uncond.detach()
        x_self_cond = selected * x_uncond
        if config.self_cond_cfg_guided_target:
            x_cond, _ = model(z, t, attention_mask=attention_mask,
                              x_self_cond=x_uncond, self_cond_cfg_scale=cfg_scale)
            scale = cfg_scale[:, None, None].to(v_target.dtype)
            guidance = (1.0 - scale.reciprocal()) * (
                to_velocity(x_cond, z, t, config.t_eps) - to_velocity(x_uncond, z, t, config.t_eps)
            )
            v_target = (v_target + selected * guidance).detach()

    with _fp32(config, device):
        out = model(z, t, attention_mask=attention_mask, x_self_cond=x_self_cond,
                    self_cond_cfg_scale=cfg_scale, return_state_repr=w_tsc > 0.0,
                    state_repr_layer=config.tsc_layer)
    x_pred = out[0]
    l2 = masked_mean((to_velocity(x_pred, z, t, config.t_eps) - v_target).square().mean(dim=-1), loss_mask)

    tsc = zero
    if w_tsc > 0.0:
        # Same noise and conditioning, cleaner time t+ = t + 0.5 (1 - t); no-grad target.
        t_plus = t + (1.0 - t) * config.tsc_target_clean_mix
        with torch.no_grad(), _fp32(config, device):
            _, _, target = model(add_noise(x0, noise, t_plus, config), t_plus, attention_mask=attention_mask,
                                 x_self_cond=x_self_cond.detach(), self_cond_cfg_scale=cfg_scale,
                                 return_state_repr=True, state_repr_layer=config.tsc_layer)
        online = F.normalize(out[2].float(), dim=-1)
        target = F.normalize(target.float(), dim=-1)
        tsc = masked_mean((online - target).square().mean(dim=-1), loss_mask)  # mean over hidden dims, as trained

    loss = l2 + w_tsc * tsc
    return loss, {"loss": loss.detach(), "l2_loss": l2.detach(), "tsc_loss": tsc.detach(),
                  "tsc_weight": torch.as_tensor(w_tsc, device=device), "decoder_active": zero}
