"""SFT the Persian student model into a poem interpreter (classic arch, works on MPS).

Loads models/student_phase3.pt, fine-tunes on the packed verse->summary chat data
(data/fa/poem_sft/{train,dev}.h5) with the prompt-masked SFT loss, and saves
models/student_phase3_sft.pt.

This is a compact single-device trainer that reuses the repo's SFT loss +
chat utilities but drives plain nn training loops so it runs on the laptop
(MPS) without DDP.

Run:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python3 scripts/train_poem_sft.py \
        --base models/student_phase3.pt --steps 3000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.checkpoint import atomic_save, load_checkpoint, model_config_from_checkpoint
from src.models.factory import build_model
from src.post_training.sft import sft_loss
from src.post_training.chat_template import encode_chat, encode_prompt
from src.device import resolve_device
from src.tokenizer import tokenizer_from_spec

DATA = Path("data/fa/poem_sft")


def load_batches(path: Path, batch_size: int, device: str, shuffle: bool = True):
    """Yield (tokens, mask) batches of packed rows, one pass."""
    with h5py.File(path, "r") as f:
        tokens = f["tokens"]
        masks = f["loss_mask"]
        n = tokens.shape[0]
        idx = np.arange(n)
        if shuffle:
            rng = np.random.default_rng(1234)
            rng.shuffle(idx)
        for start in range(0, n, batch_size):
            sel = np.sort(idx[start : start + batch_size])  # h5py needs increasing order
            t = torch.from_numpy(np.asarray(tokens[sel])).long().to(device)
            m = torch.from_numpy(np.asarray(masks[sel])).long().to(device)
            yield t, m


@torch.no_grad()
def eval_dev(model, path: Path, device: str, batch_size: int, max_batches: int = 40) -> float:
    model.eval()
    total, count = 0.0, 0
    for i, (t, m) in enumerate(load_batches(path, batch_size, device, shuffle=False)):
        logits, _ = model(t)
        loss = sft_loss(logits, t, m)
        n_tok = int(m.sum().item())
        if n_tok:
            total += loss.item() * n_tok
            count += n_tok
        if i + 1 >= max_batches:
            break
    model.train()
    return total / max(count, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/student_phase3.pt")
    ap.add_argument("--train", default=str(DATA / "train.h5"))
    ap.add_argument("--dev", default=str(DATA / "dev.h5"))
    ap.add_argument("--out", default="models/student_phase3_sft.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device("auto")
    print(f"device: {device}")

    ckpt = load_checkpoint(args.base)
    cfg = model_config_from_checkpoint(ckpt)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {args.base}: {n_params:,} params, context {cfg['context_length']}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))

    # cosine schedule with warmup
    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))

    step = 0
    t0 = time.time()
    losses = []
    best_dev = float("inf")
    while step < args.steps:
        for t, m in load_batches(Path(args.train), args.batch_size, device, shuffle=True):
            if step >= args.steps:
                break
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            logits, _ = model(t)
            loss = sft_loss(logits, t, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                mean = sum(losses) / len(losses)
                print(f"step {step:5d}/{args.steps} | sft loss {mean:.4f} | lr {lr:.2e} | {time.time()-t0:.0f}s", flush=True)
                losses = []
            if step % args.eval_every == 0:
                dev = eval_dev(model, Path(args.dev), device, args.batch_size)
                if dev < best_dev:
                    best_dev = dev
                print(f"  dev loss {dev:.4f} (best {best_dev:.4f})", flush=True)

    dev = eval_dev(model, Path(args.dev), device, args.batch_size)
    print(f"final dev loss {dev:.4f}")

    save = {
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "sft": {
            "base": args.base,
            "steps": args.steps,
            "lr": args.lr,
            "final_train_loss": float(sum(losses) / max(len(losses), 1)) if losses else None,
            "final_dev_loss": dev,
            "data": {"train": args.train, "dev": args.dev},
        },
    }
    atomic_save(save, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
