"""The comparison scores every held-out target once with a common vocabulary."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts import eval_farsi
from scripts.eval_farsi import validation_loss
from scripts.prepare_tiny_data import write_h5
from src.tokenizer import BPETokenizer, tokenizer_spec


def test_validation_loss_counts_the_short_final_window_and_checks_tokenizer(tmp_path: Path) -> None:
    spec = tokenizer_spec(BPETokenizer.train("آسمان", 260))
    path = tmp_path / "val.h5"
    ids = np.array([1, 2, 3, 4, 5, 1, 2, 5], dtype=np.int32)
    write_h5(path, ids, spec, "test", 1)

    def predict_next(x: torch.Tensor) -> torch.Tensor:
        return F.one_hot(x + 1, num_classes=260).float()

    tokens = torch.tensor(ids, dtype=torch.long)
    expected = F.cross_entropy(predict_next(tokens[:-1]), tokens[1:])
    assert validation_loss(path, spec, predict_next, 3, "cpu") == pytest.approx(expected.item())
    other = tokenizer_spec(BPETokenizer.train("دریا", 260))
    with pytest.raises(ValueError, match="tokenizer"):
        validation_loss(path, other, predict_next, 3, "cpu")


def test_comparison_can_include_only_the_requested_sizes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loaded: list[str] = []

    def load_model(path: str, device: str) -> tuple[None, BPETokenizer, int, dict]:
        loaded.append(path)
        return None, BPETokenizer([]), 256, {}

    monkeypatch.setattr(sys, "argv", ["eval_farsi.py", "--models", "mixed", "13m", "77m"])
    monkeypatch.setattr(eval_farsi, "load_trained_model", load_model)
    monkeypatch.setattr(
        eval_farsi, "validation_loss", lambda path, *args: {"wiki": 2, "prose": 3, "poetry": 7}[path.parent.name]
    )
    eval_farsi.main()
    assert loaded == ["models/fa/mixed.pt", "models/fa/13m.pt", "models/fa/77m.pt"]
    assert capsys.readouterr().out.splitlines()[-1] == "77m,2.00000,3.00000,7.00000,4.00000"
