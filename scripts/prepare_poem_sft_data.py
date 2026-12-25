"""Build the poem-interpreter SFT dataset from scraped Ganjoor couplet summaries.

Each (verse, summary) pair becomes a chat example:
    user:      این بیت را به فارسی ساده تفسیر کن:
               {verse}
    assistant: {summary}

Encoded with the checkpoint's own BPE tokenizer via encode_chat (prompt-masked),
packed to fixed rows, and written as packed HDF5 (tokens + loss_mask) with a
held-out dev split.

Run:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python3 scripts/prepare_poem_sft_data.py \
        --base models/student_phase3.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.checkpoint import load_checkpoint, model_config_from_checkpoint
from src.post_training.chat_template import encode_chat
from src.tokenizer import tokenizer_from_spec

SRC = Path("data/raw/fa/poem_sft/couplet_summaries.jsonl")
OUT_DIR = Path("data/fa/poem_sft")

INSTRUCTIONS = [
    "این بیت را به فارسی ساده تفسیر کن:",
    "معنای این بیت چیست؟",
    "این بیت را به زبان ساده توضیح بده:",
    "این ابیات را به فارسی امروزی بازگو کن:",
    "تفسیر این بیت:",
]

AI_PREFIX = "هوش مصنوعی: "


def build_examples(tok, context_length: int, max_examples: int | None, seed: int = 42):
    rng = random.Random(seed)
    examples = []
    n_kept = n_skip_long = n_skip_empty = 0
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            if max_examples and n_kept >= max_examples:
                break
            try:
                row = json.loads(line)
            except Exception:
                continue
            verse = (row.get("verse") or "").strip()
            summary = (row.get("summary") or "").strip()
            if not verse or not summary:
                n_skip_empty += 1
                continue
            if summary.startswith(AI_PREFIX):
                summary = summary[len(AI_PREFIX):].strip()
            if not summary:
                n_skip_empty += 1
                continue
            user = f"{rng.choice(INSTRUCTIONS)}\n{verse}"
            messages = [
                {"role": "user", "content": user},
                {"role": "assistant", "content": summary},
            ]
            ids, mask = encode_chat(messages, tokenizer=tok)
            if len(ids) > context_length:
                n_skip_long += 1
                continue
            if sum(mask) == 0:
                continue
            examples.append((ids, mask))
            n_kept += 1
    print(f"kept {n_kept} examples "
          f"(skipped {n_skip_long} too-long, {n_skip_empty} empty)")
    return examples


def write_packed(rows, context_length: int, out_path: Path) -> int:
    """Pad each (ids, mask) row to context_length and write HDF5."""
    tokens = np.full((len(rows), context_length), 0, dtype=np.int32)
    masks = np.full((len(rows), context_length), 0, dtype=np.int32)
    for i, (ids, mask) in enumerate(rows):
        tokens[i, : len(ids)] = ids
        masks[i, : len(mask)] = mask
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("tokens", data=tokens)
        f.create_dataset("loss_mask", data=masks)
    print(f"  wrote {tokens.shape[0]} rows x {context_length} -> {out_path}")
    return tokens.shape[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/student_phase3.pt",
                    help="base checkpoint whose tokenizer + context we reuse")
    ap.add_argument("--context-length", type=int, default=None,
                    help="override context length (default: the checkpoint's)")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="cap the number of examples (default: all)")
    ap.add_argument("--dev-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ckpt = load_checkpoint(args.base)
    cfg = model_config_from_checkpoint(ckpt)
    tok = tokenizer_from_spec(cfg.get("tokenizer"))
    context_length = args.context_length or cfg["context_length"]
    print(f"base: {args.base} | context {context_length} | vocab {tok.n_vocab}")

    examples = build_examples(tok, context_length, args.max_examples, args.seed)
    rng = random.Random(args.seed)
    rng.shuffle(examples)
    n_dev = max(1, int(len(examples) * args.dev_frac))
    dev, train = examples[:n_dev], examples[n_dev:]
    print(f"train {len(train)} / dev {len(dev)}")

    write_packed(train, context_length, OUT_DIR / "train.h5")
    write_packed(dev, context_length, OUT_DIR / "dev.h5")


if __name__ == "__main__":
    main()
