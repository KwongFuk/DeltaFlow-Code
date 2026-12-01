# DeltaFlow

Official code for **DeltaFlow: Noise-Adaptive Bidirectional Gated Delta Networks for Embedded Language Flows** (AAAI 2027).

[Project page](https://kwongfuk.github.io/DeltaFlow-Code/) · [Paper (arXiv)](https://arxiv.org/abs/2608.01240) · [Models](https://huggingface.co/KwongFuk)

DeltaFlow replaces nine of the twelve full-attention layers of an [Embedded Language Flows](https://github.com/lillian039/ELF) (ELF) denoiser with bidirectional Gated Delta Network (GDN) layers:

- **prefix-preserving bidirectional scans**: only the target-token body is reversed; ELF's time / mode / self-conditioning tokens keep their positions;
- **DeltaFlow-A** (alternating scan across layers) and **DeltaFlow-P** (forward and reverse-body scans in every layer, merged by a mean);
- **noise-adaptive memory control**: the GDN decay and write rates are shifted by the diffusion-time embedding;
- **scheduled Temporal State Consistency (TSC)**, a training-only regularizer between neighbouring noise levels.

## Install

```bash
pip install -r requirements.txt   # PyTorch 2.6, Triton 3.2, flash-linear-attention 0.4.1
```

## Released models

| Model | Data | Params | Weights | PPL / entropy (paper, SDE32 CFG 3) |
|---|---|---|---|---|
| DeltaFlow-A | OpenWebText, 36B tokens (4 epochs) | 110.3M | `KwongFuk/DeltaFlow-A-OWT` | 24.724 / 5.149 |
| DeltaFlow-P | OpenWebText, 36B tokens (4 epochs) | 110.3M | `KwongFuk/DeltaFlow-P-OWT` | 21.228 / 5.084 |

Both are the EMA weights at update 76,068 (end of epoch 4). The released DeltaFlow-A was trained without TSC; DeltaFlow-P with TSC (weight 0.05, cosine decay between 50% and 90% of a 95,085-update schedule).

## Generate and evaluate

```bash
python scripts/sample.py --model deltaflow-p --num-samples 4 --length 1024
python scripts/eval_genppl.py --model deltaflow-p --num-samples 1000 --seed 1001
```

```python
import torch
from transformers import AutoTokenizer
from deltaflow import set_fused_inference
from deltaflow.hub import from_pretrained
from deltaflow.sampling import decode, sample_ids

set_fused_inference(True)                      # Triton inference kernels (optional)
model = from_pretrained("deltaflow-p", device="cuda")
ids = sample_ids(model, 4, length=1024)        # SDE32, self-conditioning CFG 3
print(decode(ids, AutoTokenizer.from_pretrained("google-t5/t5-small"))[0])
```

The sampler is ELF's: 31 stochastic steps (gamma 1.5) and one ODE step on a logit-normal time grid, then the shared-weight decoder. `eval_genppl.py` reports generated perplexity under GPT-2 Large and the mean unigram entropy. Models have no learned positions, so `--length` can exceed the 1,024-token training length.

## Train

The paper recipe on 4 GPUs (global batch 512 × 1,024 tokens, Muon + AdamW, lr 2e-3, 0.5-epoch warm-up, EMA 0.9999, FP32 denoiser):

```bash
torchrun --nproc_per_node 4 scripts/train.py --variant deltaflow-p --output-dir runs/p
torchrun --nproc_per_node 4 scripts/train.py --variant deltaflow-a --output-dir runs/a
python scripts/convert_checkpoint.py --variant deltaflow-p --checkpoint runs/p/ema-076068.pt --out release/p
```

Data are ELF's T5-tokenized OpenWebText (`embedded-language-flows/openwebtext-t5`) encoded by ELF's frozen T5-small encoder; both are downloaded from the Hugging Face Hub. Training resumes from `runs/<name>/latest.pt`.

## Code

```
deltaflow/
  model.py        hybrid 3D1A denoiser, bidirectional GDN mixer (A / P), full-attention layer
  reverse.py      prefix-preserving, padding-safe body reversal
  kernels/        fused Triton inference kernels (around the flash-linear-attention chunk scan)
  losses.py       ELF denoising / decoder objective + scheduled TSC
  sampling.py     SDE / ODE sampler with self-conditioning CFG
  muon.py         Muon optimizer (from KellerJordan/Muon) and parameter split
  data.py, encoder.py, hub.py
scripts/          train.py, sample.py, eval_genppl.py, convert_checkpoint.py
tests/            CPU tests (parameter count, reversal, padding invariance, TSC schedule, loss)
```

The fused inference path (`set_fused_inference(True)`) applies to BF16 inference without padding. It replaces the body reversal, short convolutions, normalization, noise-adaptive shifts and the direction merge with two Triton kernels; the GDN scan itself is the flash-linear-attention `chunk_gated_delta_rule`.

## Citation

```bibtex
@inproceedings{guo2027deltaflow,
  title     = {DeltaFlow: Noise-Adaptive Bidirectional Gated Delta Networks for Embedded Language Flows},
  author    = {Guo, Guangfu and Lu, Xiaoqian and Pang, Linsey and Yao, Weiran and Chen, Haolin and Liu, Kunpeng and Cheng, Long},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [ELF](https://github.com/lillian039/ELF) and [Gated DeltaNet](https://github.com/NVlabs/GatedDeltaNet) for releasing their code and models; DeltaFlow is built on both. We also use [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and [Muon](https://github.com/KellerJordan/Muon) (MIT). Released under the MIT license.
