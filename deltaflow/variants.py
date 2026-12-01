from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .config import FlowDeltaConfig


DEFAULT_MODEL_VARIANT = "deltaflow-p"

MODEL_VARIANTS: dict[str, dict[str, Any]] = {
    "deltaflow-a": {
        "scan_mode": "alternating",
        # The released DeltaFlow-A (main-paper Table 1) was trained without TSC.
        "tsc_loss_weight": 0.0,
        "per_gpu_batch": 16,
        "gradient_accumulation": 8,
    },
    "deltaflow-p": {
        "scan_mode": "parallel",
        "per_gpu_batch": 32,
        "gradient_accumulation": 4,
    },
}

# Shared OpenWebText recipe stated in the paper and supplementary material.
OPENWEBTEXT_TRAINING_RECIPE: dict[str, Any] = {
    "dataset": "embedded-language-flows/openwebtext-t5",
    "encoder": "google-t5/t5-small (released frozen ELF checkpoint)",
    "sequence_length": 1024,
    "epochs": 4,  # released checkpoints: end of epoch 4 (update 76,068)
    "schedule_max_updates": 95_085,  # TSC progress = update / 95,085 (5-epoch budget)
    "nominal_training_tokens": 36_000_000_000,
    "optimizer_updates_per_epoch": 19_017,
    "checkpoint_interval_updates": 3_815,
    "retained_checkpoints": "epoch boundaries",
    "global_batch": 512,
    "num_h100": 4,
    "base_learning_rate": 0.001,
    "resolved_learning_rate": 0.002,
    "warmup_data_epochs": 0.5,
    "weight_decay": 0.0,
    "ema_decay": 0.9999,
    "hidden_matrix_optimizer": "Muon",
    "other_parameter_optimizer": "AdamW",
    "denoising_branch_probability": 0.8,
    "decoder_branch_probability": 0.2,
    "precision": "fp32 denoiser",
}


def variant_choices() -> list[str]:
    return sorted(MODEL_VARIANTS)


def paper_config(name: str = DEFAULT_MODEL_VARIANT, **overrides: Any) -> FlowDeltaConfig:
    """Construct one of the two complete paper variants.

    The ordinary ``FlowDeltaConfig()`` constructor already equals
    ``paper_config('deltaflow-p')``. This helper exists for the A variant and
    for explicit, auditable overrides in smoke tests or benchmarks.
    """

    if name not in MODEL_VARIANTS:
        available = ", ".join(variant_choices())
        raise ValueError(f"Unknown model variant {name!r}; choose from {available}")
    values = asdict(FlowDeltaConfig())
    values.update(model_variant=name, scan_mode=str(MODEL_VARIANTS[name]["scan_mode"]))
    if "tsc_loss_weight" in MODEL_VARIANTS[name]:
        values["tsc_loss_weight"] = float(MODEL_VARIANTS[name]["tsc_loss_weight"])
    values.update(overrides)
    return FlowDeltaConfig(**values)


def variant_training_recipe(name: str) -> dict[str, Any]:
    if name not in MODEL_VARIANTS:
        available = ", ".join(variant_choices())
        raise ValueError(f"Unknown model variant {name!r}; choose from {available}")
    return {**OPENWEBTEXT_TRAINING_RECIPE, **MODEL_VARIANTS[name]}
