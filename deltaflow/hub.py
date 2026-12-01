"""Load released DeltaFlow checkpoints (safetensors + config.json)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import FlowDeltaConfig
from .model import FlowDeltaModel

HF_REPOS = {
    "deltaflow-a": "KwongFuk/DeltaFlow-A-OWT",
    "deltaflow-p": "KwongFuk/DeltaFlow-P-OWT",
}


def from_pretrained(name_or_path: str, device="cpu", max_length: int | None = None) -> FlowDeltaModel:
    """``name_or_path``: a local directory, a Hugging Face repo id, or 'deltaflow-a' / 'deltaflow-p'."""

    from safetensors.torch import load_file

    path = Path(name_or_path)
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(HF_REPOS.get(name_or_path, name_or_path)))
    values = json.loads((path / "config.json").read_text())
    known = FlowDeltaConfig.__dataclass_fields__
    config = FlowDeltaConfig(**{k: v for k, v in values.items() if k in known})
    if max_length is not None:
        config.max_length = int(max_length)  # no learned positions: any length works
    model = FlowDeltaModel(config)
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return model.to(device).eval().requires_grad_(False)
