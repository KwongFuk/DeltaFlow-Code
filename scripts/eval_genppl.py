#!/usr/bin/env python
"""Unconditional evaluation used in the paper: Gen.PPL under GPT-2 Large and unigram entropy.

  python scripts/eval_genppl.py --model deltaflow-p --num-samples 1000
Gen.PPL: corpus-level perplexity of GPT-2 Large over the decoded, non-empty samples, each
truncated to ``--length`` GPT-2 tokens and scored in 1,024-token windows. Entropy: mean over samples of the unigram entropy of the
GPT-2 token ids of each sample.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltaflow import set_fused_inference  # noqa: E402
from deltaflow.hub import from_pretrained  # noqa: E402
from deltaflow.sampling import decode, sample_ids  # noqa: E402


@torch.no_grad()
def gen_ppl_and_entropy(texts, device, max_length: int, model_name="gpt2-large", batch_size=16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.pad_token or tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
    ctx = lm.config.n_positions
    nll, count, entropies = 0.0, 0.0, []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        for a in range(0, ids.shape[1], ctx):
            b = min(a + ctx, ids.shape[1])
            if b - a < 2:
                continue
            logits = lm(input_ids=ids[:, a:b], attention_mask=mask[:, a:b]).logits[:, :-1].float()
            lp = F.log_softmax(logits, -1).gather(-1, ids[:, a + 1:b, None]).squeeze(-1)
            valid = mask[:, a + 1:b].float()
            nll += float(-(lp * valid).sum()); count += float(valid.sum())
        for row, m in zip(ids.cpu().numpy(), mask.cpu().numpy()):
            _, c = np.unique(row[m.astype(bool)], return_counts=True)
            q = c / c.sum(); entropies.append(float(-(q * np.log(q + 1e-10)).sum()))
    return math.exp(nll / max(count, 1.0)), float(np.mean(entropies))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="deltaflow-p")
    p.add_argument("--num-samples", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--method", choices=["sde", "ode"], default="sde")
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--bf16", action="store_true", help="BF16 + fused kernels instead of the FP32 protocol")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    from transformers import AutoTokenizer

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = a.bf16
    torch.backends.cudnn.allow_tf32 = a.bf16
    set_fused_inference(a.bf16)
    model = from_pretrained(a.model, device=device, max_length=a.length)
    t5 = AutoTokenizer.from_pretrained("google-t5/t5-small")
    gen = torch.Generator(device=device).manual_seed(a.seed)
    texts = []
    for s in range(0, a.num_samples, a.batch_size):
        ids = sample_ids(model, min(a.batch_size, a.num_samples - s), length=a.length, steps=a.steps,
                         method=a.method, cfg_scale=a.cfg, bf16=a.bf16, generator=gen)
        texts += decode(ids, t5)
    del model; torch.cuda.empty_cache()
    nonempty = [t for t in texts if t.strip()]
    ppl, ent = gen_ppl_and_entropy(nonempty, device, max_length=a.length)
    result = {"model": a.model, "num_samples": len(texts), "num_nonempty": len(nonempty), "length": a.length, "steps": a.steps,
              "method": a.method, "cfg": a.cfg, "seed": a.seed, "gen_ppl": ppl, "entropy": ent}
    print(json.dumps(result, indent=1))
    if a.out:
        a.out.write_text(json.dumps({**result, "texts": texts}, indent=1))


if __name__ == "__main__":
    main()
