"""Load released DeltaFlow checkpoints (safetensors + config.json)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import FlowDeltaConfig
from .model import FlowDeltaModel

# Hugging Face repositories of the released checkpoints.
HF_REPOS: dict[str, str] = {
    "deltaflow-a": "guo925658/DeltaFlow-A",
    "deltaflow-p": "guo925658/DeltaFlow-P",
}


def from_pretrained(name_or_path: str, device="cpu", max_length: int | None = None) -> FlowDeltaModel:
    """``name_or_path``: a local directory, a Hugging Face repo id, or 'deltaflow-a' / 'deltaflow-p'."""

    from safetensors.torch import load_file

    path = Path(name_or_path)
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        if name_or_path in ("deltaflow-a", "deltaflow-p") and name_or_path not in HF_REPOS:
            raise ValueError(f"{name_or_path}: weights not published yet; pass a local directory")
        path = Path(snapshot_download(HF_REPOS.get(name_or_path, name_or_path)))
    values = json.loads((path / "config.json").read_text())
    variant = values.get("model_variant")
    if variant not in ("deltaflow-a", "deltaflow-p"):
        raise ValueError(f"{path}/config.json must name model_variant deltaflow-a or deltaflow-p")
    expected = "alternating" if variant == "deltaflow-a" else "parallel"
    if values.get("scan_mode") != expected:
        raise ValueError(f"{path}/config.json: {variant} needs scan_mode={expected!r}")
    known = FlowDeltaConfig.__dataclass_fields__
    config = FlowDeltaConfig(**{k: v for k, v in values.items() if k in known})
    if max_length is not None:
        config.max_length = int(max_length)  # no learned positions: any length works
    model = FlowDeltaModel(config)
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return model.to(device).eval().requires_grad_(False)
