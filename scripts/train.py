#!/usr/bin/env python
"""Train DeltaFlow-A / DeltaFlow-P on OpenWebText with the paper recipe.

Paper setting (4x H100, global batch 512 sequences of 1,024 tokens):
  torchrun --nproc_per_node 4 scripts/train.py --variant deltaflow-p --output-dir runs/p
  torchrun --nproc_per_node 4 scripts/train.py --variant deltaflow-a --output-dir runs/a
Muon (hidden matrices) + AdamW (rest), lr 2e-3, 0.5-epoch linear warm-up then constant,
no weight decay, grad-clip 1.0, EMA 0.9999, FP32 denoiser. The schedule is defined over
95,085 updates (5 epochs); the released checkpoints are the EMA weights at the end of
epoch 4 (update 76,068). Resumes automatically from ``<output-dir>/latest.pt``.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deltaflow import FlowDeltaModel, paper_config  # noqa: E402
from deltaflow.data import ELF_OWT_DATASET, encode, load_encoder, load_owt, make_loader  # noqa: E402
from deltaflow.losses import deltaflow_loss  # noqa: E402
from deltaflow.muon import build_optimizer  # noqa: E402
from deltaflow.variants import MODEL_VARIANTS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=sorted(MODEL_VARIANTS), default="deltaflow-p")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data", default=ELF_OWT_DATASET)
    p.add_argument("--global-batch", type=int, default=512)
    p.add_argument("--micro-batch", type=int, default=None, help="per GPU; default from the variant")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup-epochs", type=float, default=0.5)
    p.add_argument("--max-updates", type=int, default=95_085, help="schedule length (TSC progress)")
    p.add_argument("--stop-updates", type=int, default=76_068, help="stop here (end of epoch 4)")
    p.add_argument("--save-updates", type=int, nargs="*", default=[19_017, 38_034, 57_051, 76_068],
                   help="updates whose EMA weights are kept (epoch boundaries)")
    p.add_argument("--latest-every", type=int, default=1000, help="rolling resume checkpoint")
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--tsc-weight", type=float, default=None, help="override; P uses 0.05, released A uses 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if distributed:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    overrides = {} if args.tsc_weight is None else {"tsc_loss_weight": args.tsc_weight}
    config = paper_config(args.variant, max_length=args.max_length, **overrides)
    micro = args.micro_batch or MODEL_VARIANTS[args.variant]["per_gpu_batch"]
    accum = args.global_batch // (micro * world)
    assert micro * world * accum == args.global_batch, "global batch must be divisible by micro x GPUs"

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-small")
    assert len(tokenizer) == config.vocab_size
    encoder = load_encoder(device)
    loader, sampler = make_loader(load_owt(args.data), micro, args.max_length, tokenizer.pad_token_id,
                                  args.seed, rank, world, args.num_workers)
    assert len(loader) > 0, "empty data loader"
    warmup = max(1, int(args.warmup_epochs * len(loader)) // accum)

    model = FlowDeltaModel(config).to(device)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer = build_optimizer(model, args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
    step, epoch, skip = 0, 0, 0
    latest = args.output_dir / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(torch.load(args.output_dir / f"latest-optim-rank{rank}.pt",
                                             map_location="cpu", weights_only=False))
        scheduler.load_state_dict(state["scheduler"])
        ema = {k: v.to(device) for k, v in state["ema"].items()}
        step, epoch, skip = state["step"], state["epoch"], state["batch_in_epoch"]
        torch.cuda.set_rng_state(state["cuda_rng"][rank].cpu() if isinstance(state["cuda_rng"], list) else state["cuda_rng"])
    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if distributed else model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (args.output_dir / "config.json").write_text(json.dumps(
            {**vars(config), "train": {k: str(v) for k, v in vars(args).items()},
             "micro_batch": micro, "grad_accum": accum, "warmup_updates": warmup}, indent=1))
        print(f"{args.variant}: {sum(p.numel() for p in model.parameters()):,} params, "
              f"micro {micro} x {world} GPUs x accum {accum}, warm-up {warmup} updates", flush=True)

    def save(path, full):
        payload = {"ema": {k: v.cpu() for k, v in ema.items()}, "step": step, "config": vars(config)}
        if full:
            rng = torch.cuda.get_rng_state()
            if distributed:
                gathered = [torch.empty_like(rng.cuda()) for _ in range(world)]
                dist.all_gather(gathered, rng.cuda())
                rng = [g.cpu() for g in gathered]
            # Muon keeps each matrix's momentum on the rank that owns it: save every rank.
            opt_tmp = args.output_dir / f"latest-optim-rank{rank}.tmp"
            torch.save(optimizer.state_dict(), opt_tmp)
            opt_tmp.replace(args.output_dir / f"latest-optim-rank{rank}.pt")
            payload.update(model=model.state_dict(),
                           scheduler=scheduler.state_dict(), epoch=epoch, batch_in_epoch=batch_idx + 1,
                           cuda_rng=rng)
        if rank == 0:
            tmp = path.with_suffix(".tmp"); torch.save(payload, tmp); tmp.replace(path)

    ddp.train()
    accum_i, t0, log = 0, time.time(), {"loss": 0.0, "n": 0}
    while step < args.stop_updates:
        sampler.set_epoch(epoch)
        for batch_idx, (ids, mask) in enumerate(loader):
            if batch_idx < skip:
                continue
            ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            x0 = encode(encoder, ids, mask)
            sync = accum_i + 1 == accum
            ctx = ddp.no_sync() if distributed and not sync else torch.enable_grad()
            with ctx:
                loss, metrics = deltaflow_loss(ddp, x0, ids, config, attention_mask=mask,
                                               train_progress=min(1.0, step / args.max_updates))
                (loss / accum).backward()
            log["loss"] += float(metrics["loss"]); log["n"] += 1
            accum_i += 1
            if accum_i < accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if torch.is_floating_point(v):
                        ema[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)
                    else:
                        ema[k].copy_(v)
            scheduler.step(); optimizer.zero_grad(set_to_none=True)
            step += 1; accum_i = 0
            if rank == 0 and step % args.log_every == 0:
                print(f"update {step} epoch {epoch} loss {log['loss'] / log['n']:.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} {(time.time() - t0) / args.log_every:.2f}s/update",
                      flush=True)
                log, t0 = {"loss": 0.0, "n": 0}, time.time()
            if step % args.latest_every == 0 or step == args.stop_updates:
                save(latest, full=True)
            if step in args.save_updates:
                save(args.output_dir / f"ema-{step:06d}.pt", full=False)
            if step >= args.stop_updates:
                break
        skip = 0
        if step < args.stop_updates:
            epoch += 1
    if distributed:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
