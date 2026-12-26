"""Score the original Persian holdout across vocabularies and test poet tags.

    python scripts/eval_farsi4.py models/fa/77m.pt models/fa/phase4_controlled/base.pt

Bits per UTF-8 byte covers the same text in every model, without author hints.
The separate tag test compares the same opening tokens with three different controls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_text import load_trained_model
from scripts.prepare_farsi4 import ROOT, assign_style, control, documents
from src.benchmarks.scoring import Request, Score, score_requests
from src.device import resolve_device
from src.tokenizer import BPETokenizer, Tokenizer

POET_TAGS = ("ferdowsi", "hafez", "rumi")


def document_requests(tok: Tokenizer, text: str, window: int) -> Iterator[Request]:
    """Predict all text tokens once, resetting context at each document boundary."""
    ids = tok.encode_ordinary(text)
    for i in range(0, len(ids), window):
        previous = ids[i - 1] if i else tok.eot_token
        yield Request((previous,), tuple(ids[i : i + window]))


def author_requests(tok: BPETokenizer, text: str, limit: int) -> list[Request]:
    opening = tuple(tok.encode_ordinary(text)[:limit])
    return [Request((tok.special_tokens[control(name)],), opening) for name in POET_TAGS]


def author_metrics(tag: str, requests: list[Request], scores: list[Score]) -> dict:
    """Count strict wins per document; average negative log-likelihood per target token."""
    width = len(POET_TAGS)
    idx = POET_TAGS.index(tag)
    best = 0
    correct = other = 0.0
    for i in range(0, len(scores), width):
        losses = [-s.loglik for s in scores[i : i + width]]
        own = losses.pop(idx)
        best += own < min(losses)
        correct += own
        other += sum(losses) / len(losses)
    n = sum(len(r.continuation) for r in requests[::width])
    return dict(documents=len(scores) // width, best=best, correct_nll=correct / n, other_nll=other / n)


def evaluate(path: str, device: str) -> dict:
    model, tok, window, _ = load_trained_model(path, device)

    def score(requests: list[Request]) -> list[Score]:
        return score_requests(lambda x: model(x)[0], requests, max_length=window, device=device)

    result = {"model": path, "bits_per_byte": {}}
    for domain in ("wiki", "prose", "poetry"):
        docs = list(documents(ROOT / domain / "val.jsonl"))
        requests = [r for _, text in docs for r in document_requests(tok, text, window)]
        n_bytes = sum(len(text.encode("utf-8")) for _, text in docs)
        result["bits_per_byte"][domain] = -sum(s.loglik for s in score(requests)) / (math.log(2) * n_bytes)
        if domain == "poetry" and all(control(tag) in tok.special_tokens for tag in POET_TAGS):
            result["poet_tags"] = {}
            for tag in POET_TAGS:
                group = [text for url, text in docs if assign_style(domain, url) == tag]
                cases = [r for text in group for r in author_requests(tok, text, min(96, window))]
                result["poet_tags"][tag] = author_metrics(tag, cases, score(cases))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    for path in args.checkpoints:
        print(json.dumps(evaluate(path, resolve_device("auto")), indent=2), flush=True)
