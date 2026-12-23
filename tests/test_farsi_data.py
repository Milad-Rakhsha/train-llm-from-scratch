"""Invariants for the Persian corpus comparison, using only local fixtures."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import h5py

from scripts.prepare_farsi_data import (
    Source,
    clean_wiki,
    expanded_train,
    ganjoor_docs,
    prepare,
    split_sources,
    usable_wiki,
)
from src.tokenizer import BPETokenizer, tokenizer_from_spec


def test_ganjoor_groups_in_reading_order_and_separates_prose() -> None:
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE poem (id INTEGER, url TEXT);
        CREATE TABLE verse (poem_id INTEGER, vorder INTEGER, position INTEGER, text TEXT);
        INSERT INTO poem VALUES (1, 'https://ganjoor.net/a/b/1'), (2, 'https://ganjoor.net/a/b/2'),
                                (3, 'https://ganjoor.net/a/bc/1');
        INSERT INTO verse VALUES (1, 2, 1, 'دوم'), (1, 1, 0, 'اول'), (2, 1, -1, 'حكايت می‌شود'),
                                 (3, 1, -1, 'دیگر');
    """)
    assert ganjoor_docs(db, "a/b", prose=False) == [("https://ganjoor.net/a/b/1", "اول\nدوم")]
    assert ganjoor_docs(db, "a/b", prose=True) == [("https://ganjoor.net/a/b/2", "حکایت می‌شود")]
    db.close()


def test_wikipedia_keeps_paragraphs_not_the_bibliography() -> None:
    assert clean_wiki("دو  شهر\n\nدر ايران\nمنابع \nکتاب") == "دو شهر\nدر ایران"


def test_split_before_mixing_and_tokenizing(tmp_path: Path) -> None:
    def sources() -> Iterator[Source]:
        for work, domain in (("a", "prose"), ("b", "prose"), ("c", "poetry"), ("d", "wiki")):
            docs = [(f"{work}/{i}", f"می‌روم به {work}{chr(97 + i)} {i}") for i in range(20)]
            yield domain, docs + [(f"{work}/copy", docs[0][1])], None

    splits = split_sources(sources())
    assert splits == split_sources(sources())
    for part in ("train", "val"):
        mixed = splits["mixed"][part]
        assert sorted(mixed) == sorted(doc for name in ("wiki", "prose", "poetry") for doc in splits[name][part])
        assert {url[0] for url, _ in mixed} == set("abcd")
    texts = [text for part in splits["mixed"].values() for _, text in part]
    assert len(texts) == len(set(texts)) == 80

    prepare(splits, tmp_path)
    tok = BPETokenizer.load(tmp_path / "tokenizer.json")
    train = [text for _, text in splits["mixed"]["train"]]
    assert tok.to_dict() == BPETokenizer.train(train, 4096).to_dict()
    for domain, parts in splits.items():
        for part, docs in parts.items():
            path = tmp_path / domain / part
            with h5py.File(path.with_suffix(".h5")) as f:
                ids = f["tokens"]
                assert tokenizer_from_spec(ids.attrs["tokenizer"]).to_dict() == tok.to_dict()
                assert tok.decode(ids[:]) == "".join(text + "<|endoftext|>" for _, text in docs)
            rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
            assert [(row["url"], row["text"]) for row in rows] == docs


def test_expansion_keeps_original_holdout_and_deduplicates_across_works() -> None:
    held_out = [("held", "به نام خداوند جان و خرد")]
    inputs = [
        ("wiki", [("held", "این متن تغییر کرده است"), ("copy", "به نامِ خداوند جان و خرد!")], None),
        ("prose", [("a", "یکی بود، یکی نبود."), ("b", "داستانی دیگر")], None),
        ("poetry", [("c", "یکی بود یکی نبود"), ("d", "که از سنگ خارا")], None),
    ]
    result = expanded_train(inputs, held_out)
    assert result == expanded_train(inputs, held_out)
    assert sorted(result) == [("a", "یکی بود، یکی نبود."), ("b", "داستانی دیگر"), ("d", "که از سنگ خارا")]


def test_expansion_applies_each_budget_to_whole_accepted_documents() -> None:
    inputs = [
        ("wiki", [("a", "اول"), ("b", "دوم"), ("c", "سوم")], 2),
        ("poetry", [("d", "چهارم")], None),
    ]
    assert sorted(expanded_train(inputs, [("a", "اول")])) == [("b", "دوم"), ("d", "چهارم")]


def test_wiki_quality_rejects_markup_and_non_persian_articles() -> None:
    text = "پژوهشگران دربارهٔ زبان فارسی می‌نویسند. " * 30
    assert usable_wiki(text)
    assert not usable_wiki(text + "{{ردیف}}")
    assert not usable_wiki("This is an article in English. " * 50)
    assert not usable_wiki("مقاله کوتاه")


def test_baseline_uses_the_same_document_identity_as_later_phases() -> None:
    inputs = [
        ("prose", [("a", "گفت: یکی بود."), ("b", "پرواز پرندگان")], None),
        ("poetry", [("a", "تکرار نشانی"), ("c", "گفت یکی بود"), ("d", "درخت"), ("e", "آسمان")], None),
    ]
    parts = split_sources(inputs)["mixed"]
    assert {url for url, _ in parts["train"] + parts["val"]} == {"a", "b", "d", "e"}
    assert len(parts["train"] + parts["val"]) == 4
