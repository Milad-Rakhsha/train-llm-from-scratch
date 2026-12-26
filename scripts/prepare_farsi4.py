"""Prepare the style-controlled Phase 4 corpus from the Phase 3 sample and original holdout.

    python scripts/prepare_farsi4.py tokenizer
    python scripts/prepare_farsi4.py collect
    python scripts/prepare_farsi4.py pack

Run from the repository root. Artifacts are written under data/fa/phase4_controlled,
separate from the 4,096-vocabulary data/fa/phase4 corpus.
Sources: Wikipedia contributors (20231101.fa), Ganjoor Desktop 2.81, and Ganjoor (گنجور),
https://github.com/ganjoor/ganjoor-data (CC BY-NC-SA 4.0). Source URLs are retained per document.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_farsi_data import (
    EXTRA_PROSE,
    PROSE,
    Doc,
    Source,
    ganjoor_database,
    ganjoor_docs,
    literary_sources,
    normalize,
    select_sources,
    wiki_docs,
)
from scripts.prepare_tiny_data import write_h5
from src.tokenizer import EOT, BPETokenizer, tokenizer_spec

ROOT = Path("data/fa")
RAW = Path("data/raw/fa")
# Keep this 16,384-vocabulary, style-controlled corpus separate from the
# 4,096-vocabulary corpus produced by prepare_farsi_data.py --phase 4.
OUT = ROOT / "phase4_controlled"
REVISION = "f912d73a1acbf646a8638fffe21c9bbc75806102"
AUTHORS = ("beyhaghi", "keikavus", "aroozi", "ghazzali", "daye", "hamid", "eynolghozat")
POETS = (
    "saeb",
    "bidel",
    "sanaee",
    "khosro",
    "jami",
    "khaghani",
    "masood",
    "kamal",
    "ouhadi",
    "shahnematollah",
    "salman",
    "seyf",
    "anvari",
    "farrokhi",
    "mohtasham",
    "nezari",
    "naserkhosro",
    "vahshi",
    "feyz",
    "asadi",
    "khajoo",
    "asad",
    "eraghi",
    "helali",
    "orfi",
    "onsori",
    "roodaki",
)
# Each 256-token window begins with its source control. 2M windows make 50,000 batches of 40.
QUOTAS = {"wiki": 1360000, "prose": 160000, "verse": 360000, "ferdowsi": 45000, "hafez": 5000, "rumi": 70000}
WINDOW = 256
# mix_blocks scatters rows; the training iterator gathers rows. Reusing the
# scatter permutation for the gather would put every source back in one run.
PACK_SEED = 42
TRAIN_ORDER_SEED = int(np.random.SeedSequence(PACK_SEED).spawn(1)[0].generate_state(1)[0])


def control(name: str) -> str:
    return f"<|{name}|>"


def documents(path: Path) -> Iterator[Doc]:
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            yield row["url"], row["text"]


def assign_style(domain: str, url: str) -> str:
    if domain != "poetry":
        return domain
    slug = url.split("/")[3]
    return {"ferdousi": "ferdowsi", "hafez": "hafez", "moulavi": "rumi"}.get(slug, "verse")


def tokenizer_sample() -> Iterator[str]:
    """Use the shuffled Phase 3 training set only, capping Wikipedia's contribution."""
    left = {"wiki": 6_000_000, "prose": 3_000_000, "poetry": 4_000_000}
    for url, text in documents(ROOT / "phase3/train.jsonl"):
        work = "/".join(url.split("/")[3:5])
        domain = (
            "wiki"
            if url.startswith("https://fa.wikipedia.org/")
            else "prose"
            if work in PROSE + EXTRA_PROSE
            else "poetry"
        )
        if left[domain] > 0:
            yield text
            left[domain] -= len(text)


def additional_prose(root: Path, authors: Iterable[str]) -> Iterator[Doc]:
    for author in authors:
        for path in sorted((root / author).rglob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            paragraphs = [v for v in record.get("Verses", []) if v["Position"] == "Paragraph"]
            text = normalize("\n".join(v["Text"] for v in sorted(paragraphs, key=lambda v: v["VOrder"])))
            if text:
                yield "https://ganjoor.net" + record["FullUrl"], text


def prose_checkout() -> Path:
    root = RAW / "ganjoor-data"
    git = ["git", "-C", str(root)]
    if not root.exists():
        subprocess.run(["git", "init", str(root)], check=True)
        subprocess.run([*git, "remote", "add", "origin", "https://github.com/ganjoor/ganjoor-data.git"], check=True)
        subprocess.run([*git, "config", "remote.origin.promisor", "true"], check=True)
        subprocess.run([*git, "config", "remote.origin.partialclonefilter", "blob:none"], check=True)
        subprocess.run([*git, "fetch", "--depth=1", "--filter=blob:none", "origin", REVISION], check=True)
        subprocess.run([*git, "sparse-checkout", "set", "--cone", *(f"poets/{a}" for a in AUTHORS)], check=True)
        subprocess.run([*git, "checkout", "--detach", REVISION], check=True)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Unexpected Ganjoor revision")
    return root / "poets"


def phase4_sources() -> Iterator[Source]:
    yield from literary_sources(RAW, 3)
    yield "prose", additional_prose(prose_checkout(), AUTHORS), None
    with ganjoor_database(RAW) as db:
        for poet in POETS:
            yield "poetry", ganjoor_docs(db, poet, prose=False), None
    for shard in range(4):
        yield "wiki", wiki_docs(RAW, 4, shard), None


def collect() -> None:
    held_out = list(documents(ROOT / "mixed/val.jsonl"))
    temp = OUT / "documents.jsonl.part"
    with temp.open("w", encoding="utf-8") as f:
        for domain, docs in select_sources(phase4_sources(), held_out=held_out):
            print(domain, len(docs), sum(len(text) for _, text in docs), "characters", flush=True)
            for url, text in docs:
                row = {"url": url, "text": text, "style": assign_style(domain, url)}
                print(json.dumps(row, ensure_ascii=False), file=f)
    temp.replace(OUT / "documents.jsonl")


def make_blocks(tok: BPETokenizer, style: str, texts: Iterable[str], window: int = WINDOW) -> np.ndarray:
    stream = array("i")
    for text in texts:
        stream.extend(tok.encode_ordinary(text))
        stream.append(tok.eot_token)
    n = len(stream) // (window - 1)
    blocks = np.empty((n, window), dtype=np.int32)
    blocks[:, 0] = tok.special_tokens[control(style)]
    blocks[:, 1:] = np.frombuffer(stream, dtype=np.int32, count=n * (window - 1)).reshape(n, window - 1)
    return blocks


def block_counts(rows: np.ndarray, count: int, eot: int) -> dict[str, int]:
    """Account for the final partial repeat using exactly the prefix sampled by mix_blocks."""
    if not 0 < len(rows) <= count:
        raise ValueError(f"Need 1..{count} full source windows, got {len(rows)}")
    repeats, partial = divmod(count, len(rows))
    width = rows.shape[1] - 1
    first = len(rows) * width - int(np.count_nonzero(rows[:, 1:] == eot))
    used = first * repeats + partial * width - int(np.count_nonzero(rows[:partial, 1:] == eot))
    return dict(
        source_blocks=len(rows),
        sampled_blocks=count,
        first_pass_text=first,
        replay_text=used - first,
        control=count,
        delimiters=count * width - used,
    )


def mix_blocks(groups: dict[str, np.ndarray], counts: dict[str, int], eot: int) -> np.ndarray:
    """Pool full copies and the remaining prefix of each source, then shuffle the windows."""
    width = next(iter(groups.values())).shape[1]
    n = sum(counts.values())
    stream = np.empty(n * width + 1, dtype=np.int32)
    stream[-1] = eot
    rows = stream[:-1].reshape(n, width)
    positions = np.random.default_rng(PACK_SEED).permutation(n)
    offset = 0
    for style, count in counts.items():
        blocks = groups[style]
        if not 0 < len(blocks) <= count:
            raise ValueError(f"Need 1..{count} full source windows for {style}; got {len(blocks)}")
        for i in range(0, count, len(blocks)):
            k = min(len(blocks), count - i)
            rows[positions[offset : offset + k]] = blocks[:k]
            offset += k
    return stream


def pack() -> None:
    """Save tokenized windows and count replay separately from text, delimiters and control IDs."""
    tok = BPETokenizer.load(OUT / "tokenizer.json")
    spec = tokenizer_spec(tok)
    rng = random.Random(42)
    by_style: dict[str, list[str]] = {name: [] for name in QUOTAS}
    with (OUT / "documents.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            by_style[row["style"]].append(row["text"])
    stats = {}
    groups = {}
    for name in QUOTAS:
        texts = by_style.pop(name)
        rng.shuffle(texts)
        rows = make_blocks(tok, name, texts)
        groups[name] = rows
        stats[name] = dict(documents=len(texts), **block_counts(rows, QUOTAS[name], tok.eot_token))
        print(name, stats[name], flush=True)
    stream = mix_blocks(groups, QUOTAS, tok.eot_token)
    total_docs = sum(v["documents"] for v in stats.values())
    write_h5(OUT / "train.h5", stream, spec, "fa/phase4_controlled", total_docs)
    held: dict[str, list[str]] = {name: [] for name in QUOTAS}
    for domain in ("wiki", "prose", "poetry"):
        for url, text in documents(ROOT / domain / "val.jsonl"):
            held[assign_style(domain, url)].append(text)
    val = np.concatenate([make_blocks(tok, name, texts) for name, texts in held.items() if texts])
    write_h5(
        OUT / "val.h5", np.append(val.ravel(), np.int32(tok.eot_token)), spec, "fa/phase4_controlled", sum(map(len, held.values()))
    )
    (OUT / "counts.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tokenizer", "collect", "pack"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "tokenizer":
        tok = BPETokenizer.train(
            tokenizer_sample(), 16384, special_tokens=[EOT, *(control(style) for style in QUOTAS)], verbose=True
        )
        if tok.n_vocab != 16384:
            raise ValueError("Insufficient vocabulary")
        tok.save(OUT / "tokenizer.json")
    elif stage == "collect":
        collect()
    else:
        pack()
