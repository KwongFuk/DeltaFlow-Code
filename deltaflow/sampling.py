"""ELF-style SDE / ODE sampler used for every DeltaFlow result in the paper.

The default setting is the paper's: 32 denoiser steps (31 stochastic SDE steps with
gamma 1.5 followed by one ODE step), logit-normal time grid, in-context
self-conditioning CFG scale 3, and a final shared-weight decoder call whose argmax
gives the T5 token ids.
"""

from __future__ import annotations

import torch

from .config import FlowDeltaConfig


def sampling_times(
    steps: int,
    schedule: str,
    p_mean: float,
    p_std: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if schedule == "uniform":
        return torch.linspace(0.0, 1.0, steps + 1, device=device)
    if schedule == "logit_normal":
        inner = torch.sigmoid(
            torch.randn(steps - 1, device=device, generator=generator) * p_std + p_mean
        ).sort().values
        return torch.cat([torch.zeros(1, device=device), inner, torch.ones(1, device=device)])
    raise ValueError(f"unknown time schedule: {schedule}")


def _velocity(model, z, t, x_prev, cfg: FlowDeltaConfig, cfg_scale: float):
    batch = z.shape[0]
    t_batch = t.to(device=z.device, dtype=z.dtype).reshape(1).expand(batch)
    scale = torch.full((batch,), cfg_scale, device=z.device)
    x_self_cond = torch.zeros_like(z) if x_prev is None else x_prev
    x_pred, _ = model(z, t_batch, x_self_cond=x_self_cond, self_cond_cfg_scale=scale)
    v = (x_pred - z) / torch.clamp(1.0 - t_batch.reshape(-1, 1, 1), min=cfg.t_eps)
    return v, x_pred


@torch.no_grad()
def sample_ids(
    model,
    num_samples: int,
    *,
    length: int | None = None,
    steps: int = 32,
    method: str = "sde",
    gamma: float = 1.5,
    cfg_scale: float = 3.0,
    schedule: str = "logit_normal",
    bf16: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate ``[num_samples, length]`` T5 token ids (one batch)."""

    if method not in {"sde", "ode"}:
        raise ValueError("method must be 'sde' or 'ode'")
    cfg: FlowDeltaConfig = model.config
    device = next(model.parameters()).device
    length = int(length or cfg.max_length)
    model.eval()
    z = torch.randn(
        num_samples, length, cfg.text_encoder_dim, device=device, generator=generator
    ) * cfg.denoiser_noise_scale
    times = sampling_times(
        steps, schedule, cfg.denoiser_p_mean, cfg.denoiser_p_std, device, generator
    )
    x_pred = None
    autocast = torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"
    )
    with autocast:
        for t, t_next in zip(times[:-2], times[1:-1]):
            if method == "sde":
                alpha = torch.clamp(1.0 - gamma * (t_next - t), 0.0, 1.0)
                t_back = alpha * t
                eps = torch.randn(
                    z.shape, dtype=z.dtype, device=z.device, generator=generator
                ) * cfg.denoiser_noise_scale
                z_back = alpha * z + (1.0 - alpha) * eps
                v, x_pred = _velocity(model, z_back, t_back, x_pred, cfg, cfg_scale)
                z = z_back + (t_next - t_back) * v
            else:
                v, x_pred = _velocity(model, z, t, x_pred, cfg, cfg_scale)
                z = z + (t_next - t) * v
        v, x_pred = _velocity(model, z, times[-2], x_pred, cfg, cfg_scale)
        z = z + (times[-1] - times[-2]) * v
        t_final = times[-1].to(z.dtype).reshape(1).expand(num_samples)
        _, logits = model(
            z,
            t_final,
            x_self_cond=torch.zeros_like(z),
            self_cond_cfg_scale=torch.full((num_samples,), cfg_scale, device=device),
            decoder_step_active=True,
        )
    return torch.argmax(logits.float(), dim=-1)


def decode(ids: torch.Tensor, tokenizer) -> list[str]:
    """Cut each row at the first EOS and decode to text."""

    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = ids.clone().cpu()
    if eos is not None:
        hit = ids == eos
        after = hit.long().cumsum(dim=1) > 0
        ids[after] = pad
    return tokenizer.batch_decode(ids.tolist(), skip_special_tokens=True)
