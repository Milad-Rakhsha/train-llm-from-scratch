"""Scrape Ganjoor's "برگردان به زبان ساده" couplet summaries.

For each poem page of the major classical poets, extract every
(verse couplet, modern-Farsi summary) pair from the coupletsummary
blocks, plus the poem-level خلاصه notice when present.

Output: data/raw/fa/poem_sft/couplet_summaries.jsonl
        one row per (poem, couplet): {"poet", "poem_title", "poem_url",
        "verse", "summary"}

Run:  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python3 scripts/scrape_ganjoor_summaries.py
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import sqlite3
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path("data/raw/fa/poem_sft")
OUT = ROOT / "couplet_summaries.jsonl"
DB_ZIP = Path("data/raw/fa/ganjoor.s3db.zip")

# Poets whose classical verse the phase-3 model already saw.
WORKERS = int(os.environ.get("SCRAPE_WORKERS", "8"))
DELAY = float(os.environ.get("SCRAPE_DELAY", "0.35"))

POET_IDS = {
    "حافظ": 2,
    "فردوسی": 4,
    "مولوی": 5,
    "نظامی": 6,
    "سعدی": 7,
    "عطار": 9,
    "سنایی": 10,
    "ناصرخسرو": 13,
    "خاقانی": 16,
    "خواجوی کرمانی": 20,
    "صائب تبریزی": 22,
    "جامی": 24,
    "باباطاهر": 28,
    "عبید زاکانی": 34,
    "فایز": 61,
    "خلیل‌الله خلیلی": 48,
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}

PAIR_RE = re.compile(
    r'<div id="summary-(\d+)" class="coupletsummary">\s*'
    r"<blockquote id=\"sb-\1\">(.*?)</blockquote>\s*"
    r'<div class="notice" id="sn-\1">(.*?)</div>',
    re.DOTALL,
)
POEM_SUMMARY_RE = re.compile(
    r'<div class="notice" id="summary" data-nosnippet>.*?<p>(.*?)</p>', re.DOTALL
)


def clean_html(x: str) -> str:
    x = re.sub(r"<[^>]+>", "\n", x)
    x = x.replace("&#x200C;", "\u200c").replace("&nbsp;", " ")
    x = x.replace("&#x201C;", "\u201c").replace("&#x201D;", "\u201d")
    x = re.sub(r"&[a-z]+;", " ", x)
    x = re.sub(r"[ \t]+", " ", x)
    # couplet halves: join mesras with " / "
    lines = [l.strip() for l in x.split("\n") if l.strip()]
    return " / ".join(lines)


def poem_urls() -> dict[str, list[tuple[str, str]]]:
    """poet -> [(poem title, url)] from the bundled Ganjoor sqlite db."""
    zf = zipfile.ZipFile(DB_ZIP)
    db_path = zf.namelist()[0]
    result: dict[str, list[tuple[str, str]]] = {}
    with tempfile.TemporaryDirectory() as td:
        zf.extract(db_path, td)
        db = sqlite3.connect(os.path.join(td, db_path))
        for name, pid in POET_IDS.items():
            rows = db.execute(
                "SELECT title, url FROM poem WHERE cat_id IN "
                "(SELECT id FROM cat WHERE poet_id=?) ORDER BY id",
                (pid,),
            ).fetchall()
            result[name] = rows
    return result


def parse_page(html: str, poet: str, title: str, url: str) -> list[dict]:
    rows = []
    for m in PAIR_RE.finditer(html):
        verse = clean_html(m.group(2))
        summary = clean_html(m.group(3))
        # drop the leading "#" anchor link text from the verse
        verse = re.sub(r"^#\s*/\s*", "", verse)
        if not verse or not summary:
            continue
        rows.append(
            {
                "poet": poet,
                "poem_title": title,
                "poem_url": url,
                "verse": verse,
                "summary": summary,
            }
        )
    return rows


def fetch_one(job):
    """Fetch a single poem page; returns (job, rows_or_None). Thread-safe."""
    poet, title, url = job
    session = requests.Session()
    session.headers.update(HEADERS)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=30)
        except Exception:
            time.sleep(2)
            continue
        if r.status_code == 429:
            time.sleep(30)
            continue
        if r.status_code == 200:
            return job, parse_page(r.text, poet, title, url)
        return job, None
    return job, None


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)

    # resume support: skip poems we already scraped
    done: set[str] = set()
    if OUT.exists():
        with OUT.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["poem_url"])
                except Exception:
                    pass
        print(f"resuming: {len(done)} poems already scraped", flush=True)

    urls = poem_urls()
    jobs = [(poet, t, u) for poet, poems in urls.items() for (t, u) in poems if u not in done]
    print(f"{len(jobs)} poems left to try ({WORKERS} workers, {DELAY}s spacing)", flush=True)

    n_pairs = 0
    n_poems_with = 0
    lock_out = []
    with OUT.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {}
        for job in jobs:
            futures[pool.submit(fetch_one, job)] = job
        done_n = 0
        for fut in as_completed(futures):
            job, rows = fut.result()
            done_n += 1
            if rows:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_pairs += len(rows)
                n_poems_with += 1
            if done_n % 200 == 0:
                out.flush()
                print(f"  {done_n}/{len(jobs)} poems | {n_poems_with} with summaries | {n_pairs} pairs", flush=True)
    print(f"done: {n_poems_with} poems with summaries, {n_pairs} verse/summary pairs -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
