"""Fused inference kernels for the DeltaFlow GDN mixer (DeltaFlow-P: bidirectional
mean merge; DeltaFlow-A: one scan in forward or reversed-body order).

Enabled with ``deltaflow.set_fused_inference(True)``. Only the glue around the FLA
chunk scan is fused; the scan itself is the same ``chunk_gated_delta_rule`` call.

``lion_prep`` replaces body reversal, packing, causal short conv + SiLU, q/k L2
normalization, decay/beta noise-adaptive shifts and beta sigmoid. It reads the
fused ``core_proj`` output once and writes the packed ``[2B, T, H, D]`` scan
inputs (first B rows forward order, last B rows reversed-body order).

``lion_merge_norm`` replaces reversal of the backward output, the mean merge and
the gated RMSNorm, and writes ``[B, T, H*D]`` for ``o_proj``.

With ``ndir=1`` (single-scan layers, e.g. DeltaFlow-A's alternating SREM scan)
``lion_prep`` writes ``[B, T, H, D]`` in forward or reversed-body order
(``reverse``) and ``lion_merge_norm`` only reverses back before the norm.

Each step keeps the rounding points of the reference path (conv output, merged
output and all scan inputs are rounded to the activation dtype exactly where the
reference rounds them).
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional CUDA path
    triton = None
    tl = None


def use_lion_fast_infer() -> bool:
    mode = os.environ.get("FLOWDELTA_LION_FAST_INFER", "0").strip().lower()
    if mode in {"1", "true", "yes", "on"}:
        return True
    if mode in {"0", "false", "no", "off", "none"}:
        return False
    raise ValueError(f"Unsupported FLOWDELTA_LION_FAST_INFER={mode!r}")


if triton is not None:

    @triton.jit
    def _src_pos(t, d, P: tl.constexpr, T: tl.constexpr):
        # Direction 1 reads the reversed body; prefix tokens stay in place.
        rev = tl.where(t < P, t, P + T - 1 - t)
        return tl.where(d == 1, rev, t)

    @triton.jit
    def _mul_rn(a, b):
        # Explicitly rounded product, so it is never contracted into an FMA.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _torch_order_sumsq64(lo, hi, BT: tl.constexpr):
        # Same association as torch's x.pow(2).sum(-1) over a contiguous last dim
        # of 64 (Reduce.cuh: lane i adds s[i] + s[i + 32], then an adjacent-pair
        # warp-shuffle tree), so the L2 norm matches the reference bitwise.
        # ``lo``/``hi`` hold head dims [0, 32) and [32, 64).
        t = _mul_rn(lo, lo) + _mul_rn(hi, hi)
        t = tl.reshape(t, (BT, 16, 2))
        l, r = tl.split(t)
        t = tl.reshape(l + r, (BT, 8, 2))
        l, r = tl.split(t)
        t = tl.reshape(l + r, (BT, 4, 2))
        l, r = tl.split(t)
        t = tl.reshape(l + r, (BT, 2, 2))
        l, r = tl.split(t)
        t = tl.reshape(l + r, (BT, 1, 2))
        l, r = tl.split(t)
        return tl.reshape(l + r, (BT,))

    @triton.jit
    def _lion_prep_kernel(
        cp,
        conv_w,
        decay_shift,
        beta_shift,
        q_out,
        k_out,
        v_out,
        g_out,
        beta_out,
        B,
        T: tl.constexpr,
        P: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        C: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        DECAY_OFF: tl.constexpr,
        BETA_OFF: tl.constexpr,
        W: tl.constexpr,
        BT: tl.constexpr,
        EPS: tl.constexpr,
        NDIR: tl.constexpr,
        REV: tl.constexpr,
    ):
        i_t = tl.program_id(0)
        i_bh = tl.program_id(1)
        i_h = i_bh % H
        i_pb = i_bh // H
        if NDIR == 2:
            d = i_pb // B
            i_b = i_pb % B
        else:
            d = REV
            i_b = i_pb

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        o_h = tl.arange(0, D // 2)
        row_base = cp + i_b.to(tl.int64) * T * C

        # Causal depthwise conv over this direction's scan order, accumulated
        # tap by tap in fp32 exactly like fla's causal_conv1d_fwd_kernel. Each
        # head is handled as two halves of D // 2 channels (see the L2 below).
        c_q = i_h * D + o_h
        c_k = KD + i_h * D + o_h
        c_v = 2 * KD + i_h * D + o_h
        HD: tl.constexpr = D // 2
        q_lo = tl.zeros((BT, HD), dtype=tl.float32)
        q_hi = tl.zeros((BT, HD), dtype=tl.float32)
        k_lo = tl.zeros((BT, HD), dtype=tl.float32)
        k_hi = tl.zeros((BT, HD), dtype=tl.float32)
        v_lo = tl.zeros((BT, HD), dtype=tl.float32)
        v_hi = tl.zeros((BT, HD), dtype=tl.float32)
        for j in tl.static_range(W):
            tt = o_t - (W - 1) + j
            valid = ((tt >= 0) & m_t)[:, None]
            src = _src_pos(tl.maximum(tt, 0), d, P, T)
            ptr = row_base + src[:, None].to(tl.int64) * C
            x = tl.load(ptr + c_q[None, :], mask=valid, other=0.0).to(tl.float32)
            x *= tl.load(conv_w + c_q * W + j).to(tl.float32)[None, :]
            q_lo += x
            x = tl.load(ptr + (c_q + HD)[None, :], mask=valid, other=0.0).to(tl.float32)
            x *= tl.load(conv_w + (c_q + HD) * W + j).to(tl.float32)[None, :]
            q_hi += x
            x = tl.load(ptr + c_k[None, :], mask=valid, other=0.0).to(tl.float32)
            x *= tl.load(conv_w + c_k * W + j).to(tl.float32)[None, :]
            k_lo += x
            x = tl.load(ptr + (c_k + HD)[None, :], mask=valid, other=0.0).to(tl.float32)
            x *= tl.load(conv_w + (c_k + HD) * W + j).to(tl.float32)[None, :]
            k_hi += x
            x = tl.load(ptr + c_v[None, :], mask=valid, other=0.0).to(tl.float32)
            x *= tl.load(conv_w + c_v * W + j).to(tl.float32)[None, :]
            v_lo += x
            x = tl.load(ptr + (c_v + HD)[None, :], mask=valid, other=0.0).to(tl.float32)
            x *= tl.load(conv_w + (c_v + HD) * W + j).to(tl.float32)[None, :]
            v_hi += x
        # SiLU, then round to the activation dtype like the reference conv output.
        dt = q_out.dtype.element_ty
        q_lo = (q_lo * tl.sigmoid(q_lo)).to(dt).to(tl.float32)
        q_hi = (q_hi * tl.sigmoid(q_hi)).to(dt).to(tl.float32)
        k_lo = (k_lo * tl.sigmoid(k_lo)).to(dt).to(tl.float32)
        k_hi = (k_hi * tl.sigmoid(k_hi)).to(dt).to(tl.float32)
        v_lo = v_lo * tl.sigmoid(v_lo)
        v_hi = v_hi * tl.sigmoid(v_hi)
        q_rs = tl.math.rsqrt(tl.maximum(_torch_order_sumsq64(q_lo, q_hi, BT), EPS))[:, None]
        k_rs = tl.math.rsqrt(tl.maximum(_torch_order_sumsq64(k_lo, k_hi, BT), EPS))[:, None]

        out_row = (i_pb.to(tl.int64) * T + o_t.to(tl.int64)) * H + i_h
        p_out = out_row[:, None] * D + o_h[None, :]
        m2 = m_t[:, None]
        tl.store(q_out + p_out, (q_lo * q_rs).to(dt), mask=m2)
        tl.store(q_out + p_out + HD, (q_hi * q_rs).to(dt), mask=m2)
        tl.store(k_out + p_out, (k_lo * k_rs).to(dt), mask=m2)
        tl.store(k_out + p_out + HD, (k_hi * k_rs).to(dt), mask=m2)
        tl.store(v_out + p_out, v_lo.to(dt), mask=m2)
        tl.store(v_out + p_out + HD, v_hi.to(dt), mask=m2)

        src_t = _src_pos(o_t, d, P, T)
        p_row = row_base + src_t.to(tl.int64) * C
        dec = tl.load(p_row + DECAY_OFF + i_h, mask=m_t, other=0.0).to(tl.float32)
        bet = tl.load(p_row + BETA_OFF + i_h, mask=m_t, other=0.0).to(tl.float32)
        dec = dec + tl.load(decay_shift + i_b * H + i_h).to(tl.float32)
        bet = bet + tl.load(beta_shift + i_b * H + i_h).to(tl.float32)
        bet = bet.to(beta_out.dtype.element_ty).to(tl.float32)
        bet = tl.sigmoid(bet)
        tl.store(g_out + out_row, dec.to(g_out.dtype.element_ty), mask=m_t)
        tl.store(beta_out + out_row, bet.to(beta_out.dtype.element_ty), mask=m_t)

    @triton.jit
    def _lion_merge_norm_kernel(
        y,
        cp,
        weight,
        out,
        B,
        T: tl.constexpr,
        P: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        C: tl.constexpr,
        GATE_OFF: tl.constexpr,
        BT: tl.constexpr,
        EPS: tl.constexpr,
        MERGE: tl.constexpr,
        REV: tl.constexpr,
    ):
        i_t = tl.program_id(0)
        i_bh = tl.program_id(1)
        i_h = i_bh % H
        i_b = i_bh // H
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        o_d = tl.arange(0, D)

        src_t = tl.where(o_t < P, o_t, P + T - 1 - o_t)
        if MERGE:
            row_f = (i_b.to(tl.int64) * T + o_t.to(tl.int64)) * H + i_h
            row_b = ((i_b + B).to(tl.int64) * T + src_t.to(tl.int64)) * H + i_h
            y_f = tl.load(y + row_f[:, None] * D + o_d[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
            y_b = tl.load(y + row_b[:, None] * D + o_d[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
            m = ((y_f + y_b) * 0.5).to(out.dtype.element_ty).to(tl.float32)
        else:
            # Single scan: undo the reversed-body order (if any); no merge.
            if REV:
                s_t = src_t
            else:
                s_t = o_t
            row = (i_b.to(tl.int64) * T + s_t.to(tl.int64)) * H + i_h
            m = tl.load(y + row[:, None] * D + o_d[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)

        var = tl.sum(m * m, axis=1) / D
        rstd = 1 / tl.sqrt(var + EPS)
        w = tl.load(weight + o_d).to(tl.float32)
        o = m * rstd[:, None] * w[None, :]
        p_g = cp + (i_b.to(tl.int64) * T + o_t.to(tl.int64))[:, None] * C + GATE_OFF + i_h * D + o_d[None, :]
        g = tl.load(p_g, mask=m_t[:, None], other=0.0).to(tl.float32)
        o = o * g * tl.sigmoid(g)
        p_o = out + (i_b.to(tl.int64) * T + o_t.to(tl.int64))[:, None] * (H * D) + i_h * D + o_d[None, :]
        tl.store(p_o, o.to(out.dtype.element_ty), mask=m_t[:, None])


def lion_prep(
    cp: torch.Tensor,
    conv_w: torch.Tensor,
    decay_shift: torch.Tensor,
    beta_shift: torch.Tensor,
    *,
    prefix_len: int,
    num_heads: int,
    head_dim: int,
    decay_off: int,
    beta_off: int,
    block_t: int = 32,
    eps: float = 1e-6,
    ndir: int = 2,
    reverse: bool = False,
):
    B, T, C = cp.shape
    H, D = num_heads, head_dim
    KD = H * D
    W = conv_w.shape[1]
    assert cp.is_contiguous() and conv_w.is_contiguous()
    assert conv_w.shape[0] == 3 * KD
    assert D == 64, "the bitwise L2 reduction order is implemented for head_dim 64"
    assert ndir in (1, 2) and not (ndir == 2 and reverse)
    q = cp.new_empty(ndir * B, T, H, D)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    g = cp.new_empty(ndir * B, T, H)
    beta = torch.empty_like(g)
    grid = (triton.cdiv(T, block_t), ndir * B * H)
    _lion_prep_kernel[grid](
        cp, conv_w, decay_shift.contiguous(), beta_shift.contiguous(),
        q, k, v, g, beta,
        B, T=T, P=int(prefix_len), H=H, D=D, C=C, KD=KD, VD=KD,
        DECAY_OFF=decay_off, BETA_OFF=beta_off, W=W, BT=block_t, EPS=eps,
        NDIR=ndir, REV=int(bool(reverse)), num_warps=4,
    )
    return q, k, v, g, beta


def lion_merge_norm(
    y: torch.Tensor,
    cp: torch.Tensor,
    weight: torch.Tensor,
    *,
    prefix_len: int,
    gate_off: int,
    eps: float,
    block_t: int = 32,
    merge: bool = True,
    reverse: bool = False,
) -> torch.Tensor:
    B2, T, H, D = y.shape
    assert not (merge and reverse)
    B = B2 // 2 if merge else B2
    C = cp.shape[-1]
    assert y.is_contiguous() and cp.is_contiguous()
    out = cp.new_empty(B, T, H * D)
    grid = (triton.cdiv(T, block_t), B * H)
    _lion_merge_norm_kernel[grid](
        y, cp, weight, out,
        B, T=T, P=int(prefix_len), H=H, D=D, C=C, GATE_OFF=gate_off,
        BT=block_t, EPS=eps, MERGE=bool(merge), REV=int(bool(reverse)), num_warps=4,
    )
    return out
