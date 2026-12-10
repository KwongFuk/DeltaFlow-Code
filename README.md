<div align="center">

<img src="docs/static/logo.svg" height="72" alt="DeltaFlow logo">

# DeltaFlow: Noise-Adaptive Bidirectional Gated Delta Networks for Embedded Language Flows

Guangfu Guo<sup>1,2</sup>, Xiaoqian Lu<sup>3</sup>, Linsey Pang<sup>4</sup>, Weiran Yao<sup>5</sup>, Haolin Chen<sup>5</sup>, Kunpeng Liu<sup>1,2</sup>, Long Cheng<sup>1</sup>

<sup>1</sup>Clemson University &nbsp; <sup>2</sup>CLAIM Lab &nbsp; <sup>3</sup>University of Ottawa &nbsp; <sup>4</sup>PayPal &nbsp; <sup>5</sup>actAVA AI

**AAAI 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2608.01240-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.01240)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-5b78ff.svg)](https://arxiv.org/abs/2608.01240)
[![Project page](https://img.shields.io/badge/Project-page-d9407f.svg)](https://kwongfuk.github.io/DeltaFlow-Code/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-Hugging%20Face-f2a93b.svg)](https://huggingface.co/guo925658/DeltaFlow-P)
[![License: MIT](https://img.shields.io/badge/License-MIT-11875d.svg)](LICENSE)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

<p align="center">
  <img src="docs/static/fig2_architecture.png" width="100%" alt="DeltaFlow architecture">
</p>

[Embedded Language Flows](https://github.com/lillian039/ELF) (ELF) generate text by denoising continuous
token latents with a full-attention Transformer, paying quadratic sequence-mixing cost at every sampling
step. **DeltaFlow** replaces nine of its twelve attention layers with bidirectional
[Gated DeltaNet](https://github.com/NVlabs/GatedDeltaNet) (GDN) layers and keeps the rest of ELF unchanged:

- **Prefix-preserving bidirectional scans.** Only the text body is reversed; ELF's mode, time and
  self-conditioning tokens keep their positions, so both scan directions read them first.
- **Two realizations.** **DeltaFlow-A** alternates the scan direction across layers; **DeltaFlow-P** runs
  a forward and a reverse-body scan in every layer with shared parameters and averages them.
- **Noise-adaptive memory control.** The GDN decay and write rates receive learned shifts from the
  diffusion-time embedding.
- **Temporal State Consistency (TSC)**, a training-only loss that aligns layer-6 states at two nearby
  noise levels on the same noise draw.
- **Fused Triton inference kernels** around the flash-linear-attention GDN scan, used for the generation
  speed numbers.

## Results

**OpenWebText, SDE32 / CFG 3** (generated PPL under GPT-2 Large and unigram entropy, with 95% bootstrap
confidence intervals over generated samples from a single trained checkpoint)

| Model | Train tokens | PPL &darr; | Entropy &uarr; |
|---|---|---|---|
| ELF-full | 45B | 24.218 [23.676, 24.647] | 5.069 [5.055, 5.083] |
| LION-S | 45B | 24.715 [24.136, 25.306] | 4.967 [4.945, 4.989] |
| DeltaFlow-A | 36B | 24.724 [24.205, 25.275] | 5.149 [5.138, 5.161] |
| **DeltaFlow-P** | 36B | **21.228** [20.737, 21.721] | 5.084 [5.067, 5.099] |

**Denoiser-only throughput on one H100** (16,384 tokens per step), speed-up over ELF-full

| Length &times; batch | DeltaFlow-A | DeltaFlow-P |
|---|---|---|
| 1k &times; 16 | 1.56&times; | 1.16&times; |
| 2k &times; 8 | 1.83&times; | 1.41&times; |
| 4k &times; 4 | 2.21&times; | 1.78&times; |
| 8k &times; 2 | 2.64&times; | 2.25&times; |
| 16k &times; 1 | 3.04&times; | 2.72&times; |

**Complete SDE32 generation on one H100** (32 denoiser calls plus decoding, BF16, 16,384 tokens per batch;
DeltaFlow with the fused kernels, ELF-B with FlashAttention), median seconds per batch

| Length &times; batch | ELF-B | DeltaFlow-A | DeltaFlow-P |
|---|---|---|---|
| 1k &times; 16 | 1.041 s | 0.818 s (1.27&times;) | 0.850 s (1.22&times;) |
| 2k &times; 8 | 1.106 s | 0.759 s (1.46&times;) | 0.855 s (1.29&times;) |
| 4k &times; 4 | 1.222 s | 0.801 s (1.52&times;) | 0.898 s (1.36&times;) |

## Model Zoo

EMA weights after 4 epochs (36B tokens) on OpenWebText, 110.3M parameters each.

| Model | Scan | PPL / entropy | Download |
|---|---|---|---|
| DeltaFlow-A | alternating | 24.724 / 5.149 | [guo925658/DeltaFlow-A](https://huggingface.co/guo925658/DeltaFlow-A) |
| DeltaFlow-P | parallel | 21.228 / 5.084 | [guo925658/DeltaFlow-P](https://huggingface.co/guo925658/DeltaFlow-P) |

## Installation

```bash
pip install -r requirements.txt   # PyTorch 2.6, Triton 3.2, flash-linear-attention 0.5.1
```

## Generate and evaluate

```bash
python scripts/sample.py --model deltaflow-p --num-samples 4 --length 1024
python scripts/eval_genppl.py --model deltaflow-p --num-samples 1000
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

The sampler is ELF's SDE32 (gamma 1.5, self-conditioning CFG 3) followed by the shared-weight decoder. `eval_genppl.py` follows the paper protocol (1,000 samples of length 1024, FP32, batch 8, seed 1234) and reports generated perplexity under GPT-2 Large and the mean unigram entropy.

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
