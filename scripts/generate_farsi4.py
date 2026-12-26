"""Continue Persian text with a style control, or ask about a short passage using a QA model.

python scripts/generate_farsi4.py models/fa/phase4_controlled/base.pt "در این جهان" --style rumi
python scripts/generate_farsi4.py models/fa/phase4/qa.pt "حافظ اهل کجا بود؟" --context "حافظ اهل شیراز بود."
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_text import load_trained_model
from scripts.prepare_farsi4 import QUOTAS, control
from scripts.prepare_farsi_data import normalize
from scripts.sft_farsi4 import qa_prompt
from src.device import resolve_device
from src.post_training.chat_template import encode_prompt
from src.tokenizer import BPETokenizer


def prompt_ids(tok: BPETokenizer, text: str, *, style: str | None = None, context: str | None = None) -> list[int]:
    if context is not None:
        return encode_prompt(qa_prompt(context, text), tokenizer=tok)
    tag = control(style)
    if tag not in tok.special_tokens:
        raise ValueError(f"This checkpoint does not support {tag}")
    return [tok.special_tokens[tag], *tok.encode_ordinary(normalize(text))]


def completion_text(tok: BPETokenizer, ids: list[int]) -> str:
    stops = set(tok.special_tokens.values())
    end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
    return tok.decode(ids[:end])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("text", help="Opening text or question")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--style", choices=tuple(QUOTAS))
    mode.add_argument("--context", help="Passage for the QA model")
    parser.add_argument("--tokens", type=int, default=64, help="Maximum new tokens within the training window")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = resolve_device("auto")
    model, tok, window, _ = load_trained_model(args.checkpoint, device)
    if not isinstance(tok, BPETokenizer):
        parser.error("Expected a Persian BPE checkpoint")
    ids = prompt_ids(tok, args.text, style=args.style, context=args.context)
    if len(ids) >= window or args.tokens < 1:
        parser.error(f"Prompt must be shorter than {window} tokens and --tokens must be positive")
    torch.manual_seed(args.seed)
    output = model.generate(
        torch.tensor([ids], device=device),
        min(args.tokens, window - len(ids)),
        context_window=window,
        temperature=0.8,
        top_k=1 if args.context is not None else 40,
    )
    continuation = completion_text(tok, output[0, len(ids) :].tolist())
    print(continuation if args.context is not None else normalize(args.text) + continuation)


if __name__ == "__main__":
    main()
