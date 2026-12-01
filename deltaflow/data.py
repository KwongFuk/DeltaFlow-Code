"""OpenWebText (T5-tokenized, as released by ELF) and the frozen ELF T5 encoder."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, DistributedSampler

from .encoder import load_official_jax_t5_encoder

ELF_OWT_DATASET = "embedded-language-flows/openwebtext-t5"
ELF_T5_ENCODER = "embedded-language-flows/t5_small_encoder_jax/t5_small_encoder_jax.pkl"
LATENT_STD = 0.2  # ELF latent normalisation: x0 = encoder(ids) / 0.2


def load_owt(path: str = ELF_OWT_DATASET):
    from datasets import load_dataset, load_from_disk

    def first_split(ds):
        if hasattr(ds, "keys"):
            ds = ds["train"] if "train" in ds else ds[next(iter(ds.keys()))]
        return ds

    try:
        ds = first_split(load_dataset(path))
    except Exception:
        ds = first_split(load_from_disk(path))
    # ELF uploaded this dataset with save_to_disk: load_dataset then returns a one-row
    # table of file metadata. Download the snapshot and read it with load_from_disk.
    if len(ds) == 1 and any(col.startswith("_") for col in ds.column_names):
        from huggingface_hub import snapshot_download

        ds = first_split(load_from_disk(snapshot_download(path, repo_type="dataset")))
    if "input_ids" not in ds.column_names or len(ds) < 2:
        raise ValueError(f"{path}: expected a tokenized dataset with an input_ids column, got {ds}")
    return ds


def collate(items, max_length: int, pad_id: int):
    ids = torch.full((len(items), max_length), pad_id, dtype=torch.long)
    mask = torch.zeros(len(items), max_length)
    for row, item in enumerate(items):
        seq = torch.as_tensor(item["input_ids"][:max_length], dtype=torch.long)
        ids[row, : seq.numel()] = seq
        mask[row, : seq.numel()] = 1.0
    return ids, mask


def make_loader(dataset, batch_size: int, max_length: int, pad_id: int, seed: int,
                rank: int = 0, world_size: int = 1, num_workers: int = 4):
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True,
                                 drop_last=True, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                        collate_fn=lambda items: collate(items, max_length, pad_id),
                        pin_memory=True, drop_last=True, persistent_workers=num_workers > 0)
    return loader, sampler


def load_encoder(device, name: str = "google-t5/t5-small", checkpoint: str = ELF_T5_ENCODER):
    """T5-small encoder with ELF's released (frozen) encoder weights."""

    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(name)
    load_official_jax_t5_encoder(encoder, checkpoint)
    encoder = encoder.to(device).eval().requires_grad_(False)
    return encoder


@torch.no_grad()
def encode(encoder, input_ids, attention_mask, latent_std: float = LATENT_STD):
    hidden = encoder.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    return hidden / latent_std
