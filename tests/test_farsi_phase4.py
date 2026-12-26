"""Corpus, sampling and controls for the large Persian training run."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.prepare_farsi4 import additional_prose, assign_style, control, make_blocks, mix_blocks
from src.tokenizer import EOT, BPETokenizer


def test_style_controlled_phase4_output_does_not_collide_with_4k_phase4() -> None:
    from scripts.prepare_farsi4 import OUT

    assert OUT == Path("data/fa/phase4_controlled")
    assert OUT != Path("data/fa/phase4")


def test_only_original_prose_is_included(tmp_path: Path) -> None:
    work = tmp_path / "beyhaghi"
    work.mkdir()
    record = {
        "FullUrl": "/beyhaghi/tarikh/sh1",
        "PoemSummary": "summary",
        "Verses": [
            {"VOrder": 2, "Position": "Paragraph", "Text": "دوم"},
            {"VOrder": 1, "Position": "Paragraph", "Text": "اول"},
            {"VOrder": 3, "Position": "Comment", "Text": "comment"},
        ],
    }
    (work / "sh1.json").write_text(json.dumps(record))
    assert list(additional_prose(tmp_path, ["beyhaghi"])) == [("https://ganjoor.net/beyhaghi/tarikh/sh1", "اول\nدوم")]


def test_author_only_labels_verse_and_controls_cannot_be_injected() -> None:
    assert assign_style("prose", "https://ganjoor.net/moulavi/fhmfh/sh1") == "prose"
    assert assign_style("poetry", "https://ganjoor.net/moulavi/shams/sh1") == "rumi"
    tok = BPETokenizer([], special_tokens=[EOT, control("hafez"), control("rumi")])
    rows = make_blocks(tok, "hafez", ["abc<|rumi|>xyz", "second"], 5)
    assert np.all(rows[:, 0] == tok.special_tokens[control("hafez")])
    assert tok.special_tokens[control("rumi")] not in rows
    assert (
        rows[:, 1:].flatten().tolist()
        == (tok.encode_ordinary("abc<|rumi|>xyz") + [tok.eot_token] + tok.encode_ordinary("second") + [tok.eot_token])[
            : len(rows) * 4
        ]
    )


def test_replay_uses_every_full_block_and_has_exact_counts() -> None:
    groups = {"a": np.array([[1, 2, 3], [1, 4, 5]], dtype=np.int32), "b": np.array([[7, 8, 9]], dtype=np.int32)}
    mixed = mix_blocks(groups, {"a": 5, "b": 2}, 99)
    assert mixed.size == 7 * 3 + 1 and mixed[-1] == 99
    rows = mixed[:-1].reshape(7, 3)
    assert sorted(rows[:, 1]) == [2, 2, 2, 4, 4, 8, 8]
    with pytest.raises(ValueError):
        mix_blocks(groups, {"a": 1, "b": 6}, 99)


def test_transfer_follows_bytes_not_token_ids_and_keeps_special_tokens_separate() -> None:
    import torch

    from scripts.init_farsi4 import resized_embeddings

    old = BPETokenizer([(65, 66), (67, 68)])
    new = BPETokenizer([(67, 68), (65, 66), (257, 256)], special_tokens=[EOT, control("hafez")])
    weights = torch.arange(old.n_vocab * 3, dtype=torch.float32).reshape(-1, 3)
    result = resized_embeddings(old, new, weights)
    torch.testing.assert_close(result[256], weights[257])
    torch.testing.assert_close(result[257], weights[256])
    torch.testing.assert_close(result[258], (weights[256] + weights[257]) / 2)
    torch.testing.assert_close(result[new.eot_token], weights[old.eot_token])
    assert not torch.equal(result[-1], result[new.eot_token])


def test_byte_comparison_counts_every_target_once_across_different_merges() -> None:
    from scripts.eval_farsi4 import document_requests

    texts = ["ABABAB", "AZ", "سلام"]
    for tok in (BPETokenizer([]), BPETokenizer([(65, 66)])):
        for text in texts:
            requests = list(document_requests(tok, text, 3))
            assert requests[0].context == (tok.eot_token,)
            assert all(0 < len(r.continuation) <= 3 for r in requests)
            assert tok.decode([t for r in requests for t in r.continuation]) == text
            for first, second in zip(requests, requests[1:]):
                assert second.context == first.continuation[-1:]


def test_author_comparison_scores_identical_targets_and_does_not_credit_ties() -> None:
    from scripts.eval_farsi4 import POET_TAGS, author_metrics, author_requests
    from src.benchmarks.scoring import Score

    tok = BPETokenizer([], special_tokens=[EOT, *(control(tag) for tag in POET_TAGS)])
    requests = author_requests(tok, "abc", 2)
    assert {r.continuation for r in requests} == {(97, 98)}
    assert [r.context for r in requests] == [(tok.special_tokens[control(tag)],) for tag in POET_TAGS]
    scores = [Score(float(x), False) for x in (-1, -2, -3, -2, -2, -2)]
    result = author_metrics(POET_TAGS[0], requests * 2, scores)
    assert result["best"] == 1
    assert result["documents"] == 2
    assert result["correct_nll"] == pytest.approx(3 / 4)
    assert result["other_nll"] == pytest.approx(9 / 8)


def test_chat_uses_the_checkpoint_eot_and_supervises_only_the_answer() -> None:
    from src.post_training.chat_template import encode_chat, encode_prompt

    tok = BPETokenizer([], special_tokens=[EOT, control("wiki")])
    prompt = [{"role": "user", "content": "کجاست؟ <|wiki|>"}]
    ids, mask = encode_chat([*prompt, {"role": "assistant", "content": "ایران"}], tokenizer=tok)
    start = encode_prompt(prompt, tokenizer=tok)
    answer = tok.encode_ordinary("ایران") + [tok.eot_token]
    assert ids == start + answer
    assert ids.count(tok.eot_token) == 2
    assert tok.special_tokens[control("wiki")] not in ids
    assert mask == [0] * len(start) + [1] * len(answer)


def test_qa_uses_only_complete_answerable_examples_and_masks_padding() -> None:
    from scripts.sft_farsi4 import qa_examples, qa_prompt
    from src.post_training.chat_template import encode_prompt

    tok = BPETokenizer([])
    qa = {"question": "کجا؟", "answers": [{"text": "شیراز"}], "is_impossible": False}
    paragraph = {"context": "در شیراز", "qas": [qa, dict(qa, is_impossible=True), dict(qa, answers=[])]}
    articles = [{"paragraphs": [paragraph, dict(paragraph, context="در شیراز" * 100)]}]
    rows = list(qa_examples(articles, tok, 120))
    assert len(rows) == 1
    ids, mask = rows[0]
    prompt = encode_prompt(qa_prompt("در شیراز", "کجا؟"), tokenizer=tok)
    answer = tok.encode_ordinary("شیراز") + [tok.eot_token]
    assert len(ids) == len(mask) == 120
    assert ids[: len(prompt)] == prompt
    assert [t for t, flag in zip(ids, mask) if flag] == answer
    assert mask == [0] * len(prompt) + [1] * len(answer) + [0] * (120 - len(prompt) - len(answer))


def test_qa_training_round_trip_preserves_custom_bpe_and_model_width(tmp_path: Path) -> None:
    import torch

    from scripts.generate_text import load_trained_model
    from scripts.prepare_sft_data import write_packed
    from scripts.sft_farsi4 import training_config
    from scripts.train_sft import train
    from src.models.factory import build_model
    from src.tokenizer import tokenizer_spec

    tok = BPETokenizer([], special_tokens=[EOT, control("wiki")])
    config = dict(
        arch="modern",
        n_embed=16,
        n_head=2,
        n_blocks=1,
        ffn_hidden=32,
        context_length=32,
        vocab_size=tok.n_vocab,
        tokenizer=tokenizer_spec(tok),
        t_context_length=32,
    )
    base, out = tmp_path / "base.pt", tmp_path / "sft.pt"
    torch.save({"config": config, "model_state_dict": build_model(config).state_dict()}, base)
    cfg = training_config(config, base, out, tmp_path)
    cfg.device = "cpu"
    cfg.log_dir = str(tmp_path)
    cfg.batch_size = cfg.max_steps = 1
    for path in (cfg.data_path, cfg.dev_path):
        write_packed([([1] * 31 + [tok.eot_token], [0] * 30 + [1, 1])], 32, path)
    train(cfg)
    model, restored, window, _ = load_trained_model(str(out), "cpu")
    assert window == 32 and model.config.ffn_hidden == 32
    assert tokenizer_spec(restored) == tokenizer_spec(tok)


def test_generation_keeps_one_style_control_and_stops_at_any_special() -> None:
    from scripts.generate_farsi4 import completion_text, prompt_ids
    from scripts.sft_farsi4 import qa_prompt
    from src.post_training.chat_template import encode_prompt

    tok = BPETokenizer([], special_tokens=[EOT, control("wiki"), control("rumi")])
    wiki, rumi = tok.special_tokens[control("wiki")], tok.special_tokens[control("rumi")]
    assert prompt_ids(tok, "در <|wiki|>", style="rumi") == [rumi] + tok.encode_ordinary("در <|wiki|>")
    assert prompt_ids(tok, "کجا؟", context="در شیراز") == encode_prompt(qa_prompt("در شیراز", "کجا؟"), tokenizer=tok)
    for stop in (wiki, rumi, tok.eot_token):
        assert completion_text(tok, [97, 98, stop, 99]) == "ab"


def test_source_accounting_includes_partial_replays_and_excludes_delimiters() -> None:
    from scripts.prepare_farsi4 import block_counts

    rows = np.array([[7, 1, 2, 99], [7, 2, 3, 4]], dtype=np.int32)
    counts = block_counts(rows, 5, 99)
    assert counts["first_pass_text"] == 5
    assert counts["replay_text"] == 7
    assert counts["control"] == 5
    assert counts["delimiters"] == 3
    with pytest.raises(ValueError):
        block_counts(rows[:0], 5, 99)


def test_checkpoint_order_does_not_undo_the_packing_shuffle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the actual checkpoint -> iterator path, not just the on-disk distribution."""
    import torch

    from data_loader.data_loader import get_batch_iterator
    from scripts.init_farsi4 import main
    from scripts.prepare_farsi4 import OUT
    from scripts.prepare_tiny_data import write_h5
    from src.checkpoint import load_checkpoint
    from src.models.factory import build_model
    from src.tokenizer import tokenizer_spec

    monkeypatch.chdir(tmp_path)
    OUT.mkdir(parents=True)
    Path("models/fa").mkdir(parents=True)
    old = BPETokenizer([])
    tok = BPETokenizer([], special_tokens=[EOT, control("wiki"), control("prose")])
    tok.save(OUT / "tokenizer.json")
    cfg = dict(
        arch="modern",
        n_embed=16,
        n_head=2,
        n_blocks=1,
        ffn_hidden=32,
        context_length=8,
        vocab_size=old.n_vocab,
        tokenizer=tokenizer_spec(old),
        t_context_length=8,
    )
    torch.save({"config": cfg, "model_state_dict": build_model(cfg).state_dict()}, "models/fa/77m.pt")
    main()
    seed = load_checkpoint("models/fa/phase4_controlled/init.pt")["config"]["data_seed"]
    groups = {tag: make_blocks(tok, tag, ["a" * 700], window=8) for tag in ("wiki", "prose")}
    stream = mix_blocks(groups, {"wiki": 600, "prose": 200}, tok.eot_token)
    path = OUT / "train.h5"
    write_h5(path, stream, tokenizer_spec(tok), "test", 2)
    it = get_batch_iterator(str(path), 40, 8, device="cpu", seed=seed)
    for _ in range(4):
        batch, _ = next(it)
        assert set(batch[:, 0].tolist()) == {tok.special_tokens[control(name)] for name in groups}
