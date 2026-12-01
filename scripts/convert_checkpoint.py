#!/usr/bin/env python
"""Convert a training checkpoint into a release directory (model.safetensors + config.json).

  python scripts/convert_checkpoint.py --variant deltaflow-p --checkpoint runs/p/ema-076068.pt --out release/p
Accepts this repository's ``ema-*.pt`` / ``latest.pt`` files (EMA weights are exported)
or any ``{"model": state_dict}`` file.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltaflow import FlowDeltaModel, paper_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["deltaflow-a", "deltaflow-p"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--note", default="", help="free text stored in config.json under 'release'")
    a = p.parse_args()
    from safetensors.torch import save_file

    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if a.weights == "ema":
        if "ema" not in payload:
            raise SystemExit(f"{a.checkpoint} has no 'ema' entry; pass an ema-*.pt / latest.pt file "
                             "or an EMA-only file saved as {{'model': state_dict}} with --weights raw")
        state = payload["ema"]
    else:
        state = payload["model"]
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v.float().contiguous() for k, v in state.items()}
    config = paper_config(a.variant, vocab_size=int(state["decoder_unembed.weight"].shape[0]))
    model = FlowDeltaModel(config)
    model.load_state_dict(state, strict=True)  # refuses anything that is not exactly this model
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(a.out / "model.safetensors"))
    meta = {**asdict(config), "release": {"note": a.note, "weights": a.weights,
            "parameters": sum(t.numel() for t in model.parameters())}}
    (a.out / "config.json").write_text(json.dumps(meta, indent=1))
    digest = hashlib.sha256((a.out / "model.safetensors").read_bytes()).hexdigest()
    print(json.dumps({"out": str(a.out), "sha256": digest, **meta["release"]}, indent=1))


if __name__ == "__main__":
    main()
