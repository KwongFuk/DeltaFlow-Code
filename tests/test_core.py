from __future__ import annotations

import torch

from deltaflow import FlowDeltaModel, paper_config
from deltaflow.losses import deltaflow_loss, tsc_weight
from deltaflow.model import DeltaFlowGDNMixer, _reverse_body_sequence

VARIANTS = ("deltaflow-a", "deltaflow-p")


def tiny(name: str):
    return paper_config(name, text_encoder_dim=16, vocab_size=32, max_length=8, hidden_size=32, depth=4,
                        num_heads=4, bottleneck_dim=8, num_time_tokens=1, num_self_cond_cfg_tokens=1,
                        num_model_mode_tokens=1, gdn_num_heads=4, gdn_head_dim=8, tsc_layer=2)


def test_paper_parameter_count():
    # Main-paper Table 3: 110.3M for both variants (T5 vocabulary of 32,100).
    for name in VARIANTS:
        n = sum(p.numel() for p in FlowDeltaModel(paper_config(name)).parameters())
        assert round(n / 1e6, 1) == 110.3, (name, n)


def test_body_reversal_keeps_prefix_and_padding():
    seq = torch.arange(18).reshape(1, 6, 3)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
    once = _reverse_body_sequence(seq, 2, mask)
    torch.testing.assert_close(once[:, :2], seq[:, :2])
    torch.testing.assert_close(once[:, 2:4], seq[:, 2:4].flip(1))
    torch.testing.assert_close(once[:, 4:], seq[:, 4:])
    torch.testing.assert_close(_reverse_body_sequence(once, 2, mask), seq)


def test_valid_outputs_are_padding_invariant():
    for name, ordinal in (("deltaflow-a", 2), ("deltaflow-p", 1)):
        torch.manual_seed(19)
        cfg = tiny(name)
        mixer = DeltaFlowGDNMixer(cfg, gdn_ordinal=ordinal).eval()
        x, t_emb, mask = torch.randn(1, 5, cfg.hidden_size), torch.randn(1, cfg.hidden_size), torch.ones(1, 5)
        short = mixer(x, attention_mask=mask, prefix_len=2, t_emb=t_emb)
        padded = mixer(torch.cat((x, torch.randn(1, 3, cfg.hidden_size)), 1),
                       attention_mask=torch.cat((mask, torch.zeros(1, 3)), 1), prefix_len=2, t_emb=t_emb)
        torch.testing.assert_close(padded[:, :5], short, rtol=1e-5, atol=1e-6)


def test_tsc_schedule():
    cfg = paper_config("deltaflow-p")
    assert tsc_weight(cfg, 0.2) == 0.05 and tsc_weight(cfg, 0.95) == 0.0
    assert abs(tsc_weight(cfg, 0.7) - 0.025) < 1e-12
    assert tsc_weight(paper_config("deltaflow-a"), 0.2) == 0.0  # released A: no TSC


def test_loss_both_branches_backward():
    for name in VARIANTS:
        torch.manual_seed(0)
        cfg = tiny(name)
        model = FlowDeltaModel(cfg)
        x0, ids = torch.randn(2, 8, 16), torch.randint(0, 32, (2, 8))
        for branch in ("denoiser", "decoder"):
            model.zero_grad()
            loss, metrics = deltaflow_loss(model, x0, ids, cfg, train_progress=0.1, force_branch=branch)
            loss.backward()
            assert torch.isfinite(loss)
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_tsc_loss_is_mean_over_hidden_dims():
    # TSC = mean over tokens of mean over hidden dims of ||normalize(a) - normalize(b)||^2 terms.
    import torch.nn.functional as F
    a, b = torch.randn(2, 5, 32), torch.randn(2, 5, 32)
    ref = (F.normalize(a, dim=-1) - F.normalize(b, dim=-1)).square().mean(dim=-1).mean()
    from deltaflow.losses import masked_mean
    got = masked_mean((F.normalize(a, dim=-1) - F.normalize(b, dim=-1)).square().mean(dim=-1), torch.ones(2, 5))
    torch.testing.assert_close(got, ref)
