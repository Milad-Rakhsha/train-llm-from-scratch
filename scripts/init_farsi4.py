"""Initialize Phase 4 from the Persian Phase 3 model with its expanded tied vocabulary.

    python scripts/init_farsi4.py

Retain the trained blocks, remap shared tokens by UTF-8 bytes, and initialize new
merges from their two constituents. Start a new optimizer and data order at step zero.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_text import load_trained_model
from scripts.prepare_farsi4 import OUT, TRAIN_ORDER_SEED
from src.checkpoint import atomic_save
from src.models.factory import build_model
from src.tokenizer import BPETokenizer, tokenizer_spec


@torch.no_grad()
def resized_embeddings(old: BPETokenizer, new: BPETokenizer, weights: torch.Tensor) -> torch.Tensor:
    """A numeric ID need not refer to the same bytes in the new vocabulary."""
    index = {old.token_bytes(i): i for i in range(256 + len(old.merges))}
    table = weights.new_empty((new.n_vocab, weights.shape[1])).normal_(std=0.02)
    table[:256].copy_(weights[:256])
    for i, (left, right) in enumerate(new.merges, start=256):
        existing = index.get(new.token_bytes(i))
        if existing is not None:
            table[i] = weights[existing]
        else:
            table[i] = (table[left] + table[right]) * 0.5
    for name, idx in new.special_tokens.items():
        if name in old.special_tokens:
            table[idx] = weights[old.special_tokens[name]]
    return table


def main() -> None:
    target = Path("models/fa/phase4_controlled/init.pt")
    if target.exists():
        raise SystemExit(f"Existing initialization: {target}")
    torch.manual_seed(42)
    model, old, window, cfg = load_trained_model("models/fa/77m.pt", "cpu")
    if not isinstance(old, BPETokenizer) or model.token_embed.weight is not model.lm_head.weight:
        raise ValueError("Expected Phase 3 tied BPE model")
    new = BPETokenizer.load(OUT / "tokenizer.json")
    state = model.state_dict()
    state["token_embed.weight"] = state["lm_head.weight"] = resized_embeddings(old, new, state["token_embed.weight"])
    cfg = {
        **model.config.to_dict(),
        "arch": cfg["arch"],
        "vocab_size": new.n_vocab,
        "tokenizer": tokenizer_spec(new),
        "data_seed": TRAIN_ORDER_SEED,
        "t_context_length": window,
    }
    check = build_model(cfg)
    check.load_state_dict(state)
    print("Parameters:", sum(p.numel() for p in check.parameters()))
    atomic_save({"model_state_dict": state, "config": cfg, "steps": 0, "stage": "vocabulary_expansion"}, target)


if __name__ == "__main__":
    main()
