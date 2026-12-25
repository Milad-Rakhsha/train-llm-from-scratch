"""Build Persian Wikipedia, narrative prose, poetry and mixed datasets for one comparison.

    uv pip install pyarrow
    python scripts/prepare_farsi_data.py
    python scripts/prepare_farsi_data.py --phase 2
    python scripts/prepare_farsi_data.py --phase 3

Each JSONL row retains the article or section URL. See scripts/eval_farsi.py for
the training and evaluation commands. Run the baseline first. The two larger
mixtures reuse its tokenizer and held-out documents. They add successively
larger samples of Wikipedia and more literary works without resplitting.

Sources: Persian Wikipedia contributors, via https://huggingface.co/datasets/wikimedia/wikipedia
(20231101.fa, shard 0), and Ganjoor (گنجور), https://github.com/ganjoor/desktop/releases/tag/v2.81.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_tiny_data import download, encode_documents, write_h5
from src.tokenizer import BPETokenizer, tokenizer_spec

WIKI = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
    "b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.fa/train-00000-of-00004.parquet"
)
GANJOOR = "https://github.com/ganjoor/desktop/releases/download/v2.81/ganjoor.s3db.zip"
PROSE = (
    "saadi/golestan",
    "monshi/kelile-demni",
    "varavini/marzbanname",
    "naserkhosro/safarname",
    "attar/tazkerat-ol-ouliya",
)
POETRY = ("hafez/ghazal", "ferdousi/shahname", "moulavi/masnavi")
EXTRA_PROSE = ("hojviri/kashfol-mahjoob", "moulavi/fhmfh", "moulavi/7m")
EXTRA_VERSE = ("moulavi/shams", "nezami/5ganj", "saadi/boostan", "attar/manteghotteyr")
WIKI_BUDGET = {1: 2_000_000, 2: 14_000_000, 3: 62_000_000, 4: 120_000_000}
LETTERS = str.maketrans("كي", "کی")
Doc = tuple[str, str]  # source URL and text
Source = tuple[str, Iterable[Doc], int | None]  # domain, documents from one work, character budget
Splits = dict[str, dict[str, list[Doc]]]


def normalize(text: str) -> str:
    """Unify Arabic kaf and yeh with Persian forms while retaining half-spaces and line breaks."""
    text = unicodedata.normalize("NFC", text).translate(LETTERS)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def clean_wiki(text: str) -> str:
    body = re.split(r"(?m)^[ \t]*(?:جستارهای وابسته|منابع|پانویس|پیوند به بیرون)[ \t]*$", text, maxsplit=1)[0]
    return normalize(body)


def ganjoor_docs(db: sqlite3.Connection, work: str, *, prose: bool) -> list[Doc]:
    """Keep prose paragraphs (-1) or the two ordered halves of verse (0, 1)."""
    positions = (-1,) if prose else (0, 1)
    rows = db.execute(
        "SELECT p.url, v.position, v.text FROM poem p JOIN verse v ON p.id = v.poem_id "
        "WHERE p.url LIKE ? ORDER BY p.id, v.vorder",
        (f"https://ganjoor.net/{work}/%",),
    )
    docs = []
    for url, group in groupby(rows, key=lambda row: row[0]):
        text = normalize("\n".join(line for _, pos, line in group if pos in positions))
        if text:
            docs.append((url, text))
    return docs


def usable_wiki(text: str, *, baseline: bool = False) -> bool:
    """Skip stubs, residual markup and pages dominated by non-Persian script."""
    if not 700 <= len(text) <= 12000:
        return False
    if baseline:
        return True
    if re.search(r"\[\[|{{|<ref|https?://|[|�]", text):
        return False
    return len(re.sub("[^آ-غف-يپچژگکی]", "", text)) >= 0.60 * len(text)


def wiki_docs(raw: Path, phase: int, shard: int = 0) -> Iterator[Doc]:
    import pyarrow.parquet as pq

    url = WIKI.replace("00000-of", f"{shard:05d}-of")
    target = raw / (f"fa-{shard}.parquet" if shard else "fa.parquet")
    table = pq.read_table(download(url, target), columns=["url", "text"])
    rng = random.Random(42)
    if phase == 1:
        sample = rng.sample(range(len(table)), 5000)
    else:
        # Larger runs read the same permutation up to their own character budget.
        sample = list(range(len(table)))
        rng.shuffle(sample)
    for start in range(0, len(sample), 2000):
        for row in table.take(sample[start : start + 2000]).to_pylist():
            text = clean_wiki(row["text"])
            if usable_wiki(text, baseline=phase == 1):
                yield row["url"], text


def sources(raw: Path, phase: int = 1) -> Iterator[Source]:
    yield "wiki", wiki_docs(raw, phase), WIKI_BUDGET[phase]
    yield from literary_sources(raw, phase)


@contextmanager
def ganjoor_database(raw: Path) -> Iterator[sqlite3.Connection]:
    """Open the cached Ganjoor Desktop database read-only for one source pass."""
    archive = download(GANJOOR, raw / "ganjoor.s3db.zip")
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        path = z.extract("ganjoor.s3db", tmp)
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
            yield db


def ganjoor_all_docs(db: sqlite3.Connection) -> list[Doc]:
    """Every poem of every work, all verse positions (-1, 0, 1) in order."""
    rows = db.execute(
        "SELECT p.url, v.vorder, v.position, v.text FROM poem p "
        "JOIN verse v ON v.poem_id = p.id ORDER BY p.id, v.vorder"
    )
    docs = []
    for url, group in groupby(rows, key=lambda row: row[0]):
        text = normalize("\n".join(line for _, _, _, line in group))
        if text:
            docs.append((url, text))
    return docs


def literary_sources(raw: Path, phase: int) -> Iterator[Source]:
    if phase == 4:
        with ganjoor_database(raw) as db:
            yield "poetry", ganjoor_all_docs(db), None
        return
    prose = PROSE if phase == 1 else PROSE + EXTRA_PROSE
    verse = POETRY if phase < 3 else POETRY + EXTRA_VERSE
    with ganjoor_database(raw) as db:
        for work in prose:
            yield "prose", ganjoor_docs(db, work, prose=True), None
        for work in verse:
            yield "poetry", ganjoor_docs(db, work, prose=False), 900_000 if phase == 1 else None


def text_key(text: str) -> str:
    """Ignore punctuation, digits, spacing and vowel marks for duplicate detection only."""
    return re.sub(r"[\W\d_]+", "", text)


def select_sources(
    inputs: Iterable[Source], *, held_out: Sequence[Doc] = (), rng: random.Random | None = None
) -> Iterator[tuple[str, list[Doc]]]:
    """Keep the first instance of each URL and text across all works, never cutting a document."""
    urls = {url for url, _ in held_out}
    keys = {text_key(text) for _, text in held_out}
    for domain, docs, budget in inputs:
        if rng is not None:
            pool = list(docs)
            docs = rng.sample(pool, len(pool))
        chosen = []
        for url, text in docs:
            key = text_key(text)
            if url in urls or not key or key in keys:
                continue
            urls.add(url)
            keys.add(key)
            chosen.append((url, text))
            if budget is not None:
                budget -= len(text)
                if budget <= 0:
                    break
        if domain == "wiki" and budget is not None and budget > 0:
            raise ValueError("Not enough eligible Wikipedia text for the requested budget")
        yield domain, chosen


def split_sources(inputs: Iterable[Source]) -> Splits:
    """Sample whole documents, holding out about 10% from each work before pooling."""
    rng = random.Random(42)
    splits: Splits = {}
    for domain, chosen in select_sources(inputs, rng=rng):
        if len(chosen) < 2:
            raise ValueError(f"Need at least two distinct documents per source in {domain}")
        cut = max(1, len(chosen) // 10)
        parts = splits.setdefault(domain, {"train": [], "val": []})
        parts["val"].extend(chosen[:cut])
        parts["train"].extend(chosen[cut:])

    splits["mixed"] = {part: [doc for parts in splits.values() for doc in parts[part]] for part in ("train", "val")}
    for parts in splits.values():
        for docs in parts.values():
            rng.shuffle(docs)
    return splits


def expanded_train(inputs: Iterable[Source], held_out: list[Doc]) -> list[Doc]:
    train = [doc for _, docs in select_sources(inputs, held_out=held_out) for doc in docs]
    random.Random(42).shuffle(train)
    return train


def write_split(out: Path, domain: str, part: str, docs: list[Doc], tok: BPETokenizer) -> None:
    path = out / domain / part
    ids = encode_documents(tok, [text for _, text in docs], f"{domain}/{part}")
    write_h5(path.with_suffix(".h5"), ids, tokenizer_spec(tok), f"fa/{domain}", len(docs))
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for url, text in docs:
            print(json.dumps({"url": url, "text": text}, ensure_ascii=False), file=f)


def prepare(splits: Splits, out: Path) -> None:
    tok = BPETokenizer.train((text for _, text in splits["mixed"]["train"]), 4096)
    tok.save(out / "tokenizer.json")
    for domain, parts in splits.items():
        for part, docs in parts.items():
            write_split(out, domain, part, docs, tok)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--phase",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="1: baseline and validation data (default); 2: 13M training data; "
        "3: 77M training data; 4: full corpus (120M wiki chars + every Ganjoor work).",
    )
    phase = parser.parse_args().phase
    out = Path("data/fa")
    inputs = sources(Path("data/raw/fa"), phase)
    if phase == 1:
        prepare(split_sources(inputs), out)
    else:
        tok = BPETokenizer.load(out / "tokenizer.json")
        with (out / "mixed/val.jsonl").open(encoding="utf-8") as f:
            held_out = [(r["url"], r["text"]) for r in map(json.loads, f)]
        train = expanded_train(inputs, held_out)
        write_split(out, f"phase{phase}", "train", train, tok)


if __name__ == "__main__":
    main()
