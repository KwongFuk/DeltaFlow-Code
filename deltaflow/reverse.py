from __future__ import annotations

import torch


def reverse_body(
    x: torch.Tensor,
    prefix_len: int,
    *,
    valid_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reverse only valid body tokens and leave prefix/padding fixed.

    ``valid_lengths`` contains each row's exclusive valid endpoint in the full
    prefix-plus-body sequence, including ``prefix_len``. The gather is fully
    differentiable and implements main-paper Eq. (9) exactly.
    """

    if x.ndim < 2:
        raise ValueError("reverse_body expects [batch, sequence, ...]")
    prefix_len = max(0, min(int(prefix_len), x.shape[1]))
    if valid_lengths is None:
        valid_lengths = torch.full(
            (x.shape[0],),
            x.shape[1],
            dtype=torch.long,
            device=x.device,
        )
    if valid_lengths.ndim != 1 or valid_lengths.shape[0] != x.shape[0]:
        raise ValueError("valid_lengths must have shape [batch]")
    lengths = valid_lengths.to(device=x.device, dtype=torch.long).clamp(
        min=prefix_len,
        max=x.shape[1],
    )
    positions = torch.arange(x.shape[1], device=x.device)[None, :]
    positions = positions.expand(x.shape[0], -1)
    reversed_positions = prefix_len + lengths[:, None] - 1 - positions
    source = torch.where(
        (positions >= prefix_len) & (positions < lengths[:, None]),
        reversed_positions,
        positions,
    )
    gather_index = source
    for _ in range(x.ndim - 2):
        gather_index = gather_index.unsqueeze(-1)
    return torch.gather(x, 1, gather_index.expand_as(x))
