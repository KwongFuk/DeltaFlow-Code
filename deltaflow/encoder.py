from __future__ import annotations

import os
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

OFFICIAL_T5_ENCODER_CHECKPOINT = (
    "embedded-language-flows/t5_small_encoder_jax/t5_small_encoder_jax.pkl"
)


def _split_hf_path(path: str) -> tuple[str, str] | None:
    if "://" in path or path.startswith(("/", ".", "~")):
        return None
    if os.path.exists(os.path.expanduser(path)):
        return None
    parts = path.split("/")
    if len(parts) < 3:
        return None
    return "/".join(parts[:2]), "/".join(parts[2:])


def resolve_encoder_checkpoint_path(path: str) -> str:
    hf_path = _split_hf_path(path)
    if hf_path is None:
        return str(Path(path).expanduser().resolve())
    repo_id, filename = hf_path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model")


def _fake_jax_reconstruct_array(func, args, state, kwargs):
    del kwargs
    array = func(*args)
    array.__setstate__(state)
    return array


def _load_pickle_without_jax(path: str) -> Any:
    previous = {name: sys.modules.get(name) for name in ("jax", "jax._src", "jax._src.array")}
    jax_module = types.ModuleType("jax")
    src_module = types.ModuleType("jax._src")
    array_module = types.ModuleType("jax._src.array")
    array_module._reconstruct_array = _fake_jax_reconstruct_array
    sys.modules["jax"] = jax_module
    sys.modules["jax._src"] = src_module
    sys.modules["jax._src.array"] = array_module
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_jax_encoder_params(path: str) -> dict[str, Any]:
    resolved = resolve_encoder_checkpoint_path(path)
    try:
        with open(resolved, "rb") as f:
            loaded = pickle.load(f)
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise
        loaded = _load_pickle_without_jax(resolved)
    if isinstance(loaded, dict) and "params" in loaded:
        loaded = loaded["params"]
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected dict encoder params in {resolved}, got {type(loaded)!r}")
    return loaded


def _tensor(x: Any, transpose: bool = False) -> torch.Tensor:
    array = np.asarray(x)
    if transpose:
        array = array.T
    return torch.from_numpy(np.array(array, copy=True))


def jax_t5_encoder_state_dict(params: dict[str, Any]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {
        "shared.weight": _tensor(params["shared"]["embedding"]),
        "encoder.embed_tokens.weight": _tensor(params["shared"]["embedding"]),
        "encoder.final_layer_norm.weight": _tensor(params["encoder"]["final_layer_norm"]["weight"]),
    }
    blocks = sorted(
        (key for key in params["encoder"] if key.startswith("block_")),
        key=lambda name: int(name.split("_", 1)[1]),
    )
    for block_name in blocks:
        idx = int(block_name.split("_", 1)[1])
        block = params["encoder"][block_name]
        attn_layer = block["layer_0"]
        ffn_layer = block["layer_1"]
        attn = attn_layer["SelfAttention"]
        prefix = f"encoder.block.{idx}"
        state[f"{prefix}.layer.0.layer_norm.weight"] = _tensor(attn_layer["layer_norm"]["weight"])
        state[f"{prefix}.layer.0.SelfAttention.q.weight"] = _tensor(attn["q"]["kernel"], transpose=True)
        state[f"{prefix}.layer.0.SelfAttention.k.weight"] = _tensor(attn["k"]["kernel"], transpose=True)
        state[f"{prefix}.layer.0.SelfAttention.v.weight"] = _tensor(attn["v"]["kernel"], transpose=True)
        state[f"{prefix}.layer.0.SelfAttention.o.weight"] = _tensor(attn["o"]["kernel"], transpose=True)
        if "relative_attention_bias" in attn:
            state[
                f"{prefix}.layer.0.SelfAttention.relative_attention_bias.weight"
            ] = _tensor(attn["relative_attention_bias"]["rel_embedding"])
        state[f"{prefix}.layer.1.layer_norm.weight"] = _tensor(ffn_layer["layer_norm"]["weight"])
        ffn = ffn_layer["DenseReluDense"]
        state[f"{prefix}.layer.1.DenseReluDense.wi.weight"] = _tensor(
            ffn["wi"]["kernel"], transpose=True
        )
        state[f"{prefix}.layer.1.DenseReluDense.wo.weight"] = _tensor(
            ffn["wo"]["kernel"], transpose=True
        )
    return state


def load_official_jax_t5_encoder(model: torch.nn.Module, checkpoint_path: str) -> str:
    params = load_jax_encoder_params(checkpoint_path)
    converted = jax_t5_encoder_state_dict(params)
    model_state = model.state_dict()
    loadable = {name: value for name, value in converted.items() if name in model_state}
    missing = sorted(set(converted) - set(loadable))
    if missing:
        raise KeyError(f"Converted encoder params not found in PyTorch model: {missing[:8]}")
    mismatched = [
        (name, tuple(value.shape), tuple(model_state[name].shape))
        for name, value in loadable.items()
        if tuple(value.shape) != tuple(model_state[name].shape)
    ]
    if mismatched:
        raise ValueError(f"Encoder checkpoint shape mismatch: {mismatched[:8]}")
    model_state.update(loadable)
    model.load_state_dict(model_state, strict=False)
    return resolve_encoder_checkpoint_path(checkpoint_path)

