#!/usr/bin/env python
"""Generate text with a released DeltaFlow model (SDE32, self-conditioning CFG 3).

  python scripts/sample.py --model deltaflow-p --num-samples 8 --length 1024
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltaflow import set_fused_inference  # noqa: E402
from deltaflow.hub import from_pretrained  # noqa: E402
from deltaflow.sampling import decode, sample_ids  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="deltaflow-p", help="deltaflow-a | deltaflow-p | HF repo | local dir")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--method", choices=["sde", "ode"], default="sde")
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-fused", action="store_true", help="use the reference PyTorch path")
    p.add_argument("--out", type=Path, default=None, help="write a JSON list of texts")
    a = p.parse_args()
    from transformers import AutoTokenizer

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    set_fused_inference(not a.no_fused)
    model = from_pretrained(a.model, device=device, max_length=a.length)
    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-small")
    gen = torch.Generator(device=device).manual_seed(a.seed)
    texts = []
    for start in range(0, a.num_samples, a.batch_size):
        n = min(a.batch_size, a.num_samples - start)
        ids = sample_ids(model, n, length=a.length, steps=a.steps, method=a.method, cfg_scale=a.cfg, generator=gen)
        texts += decode(ids, tokenizer)
    if a.out:
        a.out.write_text(json.dumps(texts, indent=1))
    else:
        for i, t in enumerate(texts):
            print(f"=== sample {i} ===\n{t}\n")


if __name__ == "__main__":
    main()
