"""Build the phase-5 Farsi pretraining set from PersianML/persian-text-corpus.

Downloads (or reuses cached) shards of PersianML/persian-text-corpus from the
HuggingFace Hub, applies the same quality + dedupe filters the Farsi pipeline
already uses, mixes in the Ganjoor poetry/prose text so the model keeps its
classical register, and encodes everything with the existing BPE tokenizer
into data/fa/phase5/train.h5.

PersianML/persian-text-corpus: MIT license, ~24.6 GB in 28 parquet shards,
~14.7M documents (mean ~2,000 chars), 96%+ pass the quality filter.

Run (all shards we plan to use, default 0-6):
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/prepare_phase5_data.py --shards 0-6

Outputs:
    data/fa/phase5/train.h5       flat int32 token stream
    data/fa/phase5/train.jsonl    provenance {"url","text"} rows
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tokenizer import BPETokenizer

OUT = Path("data/fa/phase5")
WIKI_VAL = Path("data/fa/mixed/val.jsonl")  # dedupe against existing dev docs


def usable(text: str, *, strict: bool = False) -> bool:
    """Quality gate shared with prepare_farsi_data.py (looser here: web text)."""
    if not 200 <= len(text) <= 20000:
        return False
    if re.search(r"https?://|\[\[|\{\{|<ref", text):
        return False
    fa = len(re.sub("[^آ-غف-يپچژگکی]", "", text))
    return fa >= (0.7 if strict else 0.6) * len(text)


def text_key(text: str) -> str:
    """Same fuzzy duplicate key as prepare_farsi_data.py."""
    return re.sub(r"[\W\d_]+", "", text)[:4000]


def load_shards(first: int, last: int) -> list[tuple[str, str]]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    docs: list[tuple[str, str]] = []
    for shard in range(first, last + 1):
        fname = f"data/train-{shard:05d}-of-00028.parquet"
        path = hf_hub_download("PersianML/persian-text-corpus", fname, repo_type="dataset")
        table = pq.read_table(path, columns=["text"])
        n = table.num_rows
        docs.extend((f"persianml/shard{shard}/row{i}", t) for i, t in enumerate(table.column("text").to_pylist()))
        print(f"  shard {shard}: {n:,} docs", flush=True)
    return docs


def ganjoor_docs() -> list[tuple[str, str]]:
    """Poetry+prose text from the local Ganjoor DB (already on disk)."""
    from scripts.prepare_farsi_data import ganjoor_all_docs, ganjoor_database
    from pathlib import Path as P

    with ganjoor_database(P("data/raw/fa")) as db:
        return [(url, text) for url, text in ganjoor_all_docs(db)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default="0-6", help="inclusive range of corpus shards, e.g. 0-6")
    ap.add_argument("--ganjoor-mult", type=int, default=2, help="repeat factor for poetry/prose text")
    ap.add_argument("--out", default="data/fa/phase5")
    args = ap.parse_args()

    first, last = (int(x) for x in args.shards.split("-"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"loading shards {first}-{last} ...", flush=True)
    docs = load_shards(first, last)
    n_raw = len(docs)

    # dedupe against dev set first (never train on eval docs), then self-dedupe
    seen: set[str] = set()
    if WIKI_VAL.exists():
        with WIKI_VAL.open(encoding="utf-8") as f:
            for line in f:
                seen.add(text_key(json.loads(line)["text"]))
    kept: list[tuple[str, str]] = []
    n_dupe = 0
    for url, text in docs:
        if not isinstance(text, str) or not text.strip():
            continue
        key = text_key(text)
        if not key or key in seen:
            n_dupe += 1
            continue
        seen.add(key)
        if usable(text):
            kept.append((url, text))
    print(f"{n_raw:,} raw -> {len(kept):,} usable+unique ({n_dupe:,} dupes/rejects dropped)", flush=True)

    # mix in the classical text so the model keeps poetic register
    g = ganjoor_docs()
    print(f"ganjoor: {len(g):,} docs x{args.ganjoor_mult}", flush=True)
    kept.extend(g * args.ganjoor_mult)

    tok = BPETokenizer.load("data/fa/tokenizer.json")
    print(f"loaded tokenizer, vocab {tok.n_vocab}", flush=True)

    from scripts.prepare_tiny_data import encode_documents

    stream = encode_documents(tok, [text for _, text in kept], "phase5")
    import numpy as np

    with out.joinpath("train.jsonl").open("w", encoding="utf-8") as jf:
        for url, text in kept:
            print(json.dumps({"url": url, "text": text}, ensure_ascii=False), file=jf)

    arr = np.asarray(stream, dtype=np.int32)
    print(f"total tokens: {len(arr):,}", flush=True)

    from src.tokenizer import tokenizer_spec
    from scripts.prepare_tiny_data import write_h5

    write_h5(out / "train.h5", arr, tokenizer_spec(tok), "fa/phase5", len(kept))
    print(f"wrote {out/'train.h5'} ({len(arr):,} tokens, {len(kept):,} docs)", flush=True)


if __name__ == "__main__":
    main()
