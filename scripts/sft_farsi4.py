"""Fine-tune a Persian checkpoint for short passage-based question answering.

    python scripts/sft_farsi4.py models/fa/phase4/base.pt models/fa/phase4/qa.pt

Use complete answerable examples from the official PQuAD training and validation
splits (AUT-NLP, https://github.com/AUT-NLP/PQuAD, CC BY-SA 4.0). Evaluate the first
reference answer including EOT, both before and after one epoch of supervised training.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Iterator
from dataclasses import dataclass, fields
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.post_training_config import SFTConfig
from scripts.generate_text import load_trained_model
from scripts.prepare_farsi4 import RAW
from scripts.prepare_farsi_data import normalize
from scripts.prepare_sft_data import write_packed
from scripts.prepare_tiny_data import download
from scripts.train_sft import train
from src.benchmarks.scoring import Request, score_requests
from src.checkpoint import load_checkpoint, model_config_from_checkpoint
from src.device import resolve_device
from src.models.modern import ModernConfig
from src.post_training.chat_template import encode_chat
from src.tokenizer import BPETokenizer, Tokenizer, tokenizer_from_spec

PQUAD = "https://raw.githubusercontent.com/AUT-NLP/PQuAD/b1724102bdb2f00a61c8ca9f81250ceff9db1872/Dataset"
QA_DATA = Path("data/fa/phase4_qa")
Row = tuple[list[int], list[int]]


def qa_prompt(context: str, question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"متن: {normalize(context)}\nپرسش: {normalize(question)}"}]


def qa_examples(articles: list[dict], tok: Tokenizer, window: int) -> Iterator[Row]:
    """Keep the passage, question and answer together, with no supervised padding."""
    pairs = [
        (p["context"], q)
        for a in articles
        for p in a["paragraphs"]
        for q in p["qas"]
        if not q["is_impossible"] and q["answers"]
    ]
    random.Random(42).shuffle(pairs)
    for passage, qa in pairs:
        answer = normalize(qa["answers"][0]["text"])
        if not answer:
            continue
        messages = [*qa_prompt(passage, qa["question"]), {"role": "assistant", "content": answer}]
        ids, mask = encode_chat(messages, tokenizer=tok)
        pad = window - len(ids)
        if pad >= 0:
            yield ids + [tok.eot_token] * pad, mask + [0] * pad


def sample(split: str, size: int, tok: Tokenizer, window: int) -> list[Row]:
    path = download(f"{PQUAD}/{split}.json", RAW / "pquad" / "Dataset" / f"{split}.json")
    articles = json.loads(path.read_text(encoding="utf-8"))["data"]
    rows = list(islice(qa_examples(articles, tok, window), size))
    if len(rows) != size:
        raise ValueError(f"Only {len(rows)} usable examples in {split}, expected {size}")
    return rows


@dataclass(kw_only=True)
class PersianSFTConfig(SFTConfig):
    """Retain the non-default SwiGLU width and BPE in the SFT checkpoint."""

    ffn_hidden: int | None
    tokenizer: dict
    t_context_length: int


def training_config(
    cfg: dict, base: Path, out: Path, data: Path, *, epochs: int = 1,
    train_file: str = "qa_train.h5", dev_file: str = "qa_val.h5", eval_steps: int = 200,
    max_steps: int = -1,
) -> PersianSFTConfig:
    if cfg["arch"] != "modern":
        raise ValueError("Expected a modern Persian checkpoint")
    model_keys = {f.name for f in fields(ModernConfig)} | {"arch", "tokenizer", "t_context_length"}
    architecture = {f.name: cfg[f.name] for f in fields(PersianSFTConfig) if f.name in model_keys and f.name in cfg}
    result = PersianSFTConfig(
        **architecture,
        pretrained_ckpt=str(base),
        out_ckpt=str(out),
        data_path=str(data / train_file),
        dev_path=str(data / dev_file),
        log_dir="logs/fa",
        seed=42,
        batch_size=16,
        grad_accum=1,
        epochs=epochs,
        eval_steps=eval_steps,
        max_steps=max_steps,
        warmup_steps=20,
        lr=5e-5,
        min_lr=5e-6,
        save_every=1000,
    )
    if ModernConfig.from_mapping(cfg) != ModernConfig.from_mapping(vars(result)):
        raise ValueError("SFT configuration does not reproduce the base model")
    return result


def evaluate(path: Path, rows: list[Row]) -> None:
    device = resolve_device("auto")
    model, _, window, _ = load_trained_model(str(path), device)
    requests = []
    for ids, mask in rows:
        start = mask.index(1)
        requests.append(Request(tuple(ids[:start]), tuple(ids[start : start + sum(mask)])))
    scores = score_requests(lambda x: model(x)[0], requests, max_length=window, device=device)
    nll = -sum(s.loglik for s in scores) / sum(len(r.continuation) for r in requests)
    print(f"{path}: validation answer NLL={nll:.5f} greedy exact={sum(s.greedy for s in scores)}/{len(scores)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-size", type=int, default=8192,
                        help="Answerable PQuAD training examples to pack (must fit the window)")
    parser.add_argument("--epochs", type=int, default=1, help="Supervised training epochs")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Existing checkpoint: {args.out}")
    config = model_config_from_checkpoint(load_checkpoint(args.base))
    cfg = training_config(config, args.base, args.out, QA_DATA, epochs=args.epochs)
    tok = tokenizer_from_spec(cfg.tokenizer)
    if not isinstance(tok, BPETokenizer) or tok.n_vocab != cfg.vocab_size:
        raise ValueError("Expected a matching Persian BPE")
    window = min(cfg.context_length, cfg.t_context_length)
    dev = sample("Validation", 512, tok, window)
    train_rows = sample("Train", args.train_size, tok, window)
    if {tuple(ids[: mask.index(1)]) for ids, mask in dev}.intersection(
        tuple(ids[: mask.index(1)]) for ids, mask in train_rows
    ):
        raise ValueError("Validation prompts overlap training prompts")
    write_packed(train_rows, window, cfg.data_path)
    write_packed(dev, window, cfg.dev_path)
    evaluate(args.base, dev)
    train(cfg)
    evaluate(args.out, dev)


if __name__ == "__main__":
    main()
