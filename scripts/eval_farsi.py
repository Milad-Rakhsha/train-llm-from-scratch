r"""Compare next-token loss on the same held-out Persian texts (lower is better).

After scripts/prepare_farsi_data.py, train four models from scratch in a fresh output directory:

    for name in wiki prose poetry mixed; do
        python scripts/train_transformer.py --preset student --arch modern --seed 42 \
            --device cuda --amp --steps 1200 --batch-size 16 --eval-every 150 \
            --train-path "data/fa/$name/train.h5" --dev-path "data/fa/$name/val.h5" \
            --out-path "models/fa/$name.pt" --sample "در این جهان"
    done
    python scripts/eval_farsi.py

To compare the mixed baseline with the two larger models on the same splits:

    python scripts/prepare_farsi_data.py --phase 2
    bash scripts/train_farsi.sh 2
    python scripts/prepare_farsi_data.py --phase 3
    bash scripts/train_farsi.sh 3
    python scripts/eval_farsi.py --models mixed 13m 77m

Scores are nats per target token. The mean weights each of the three domains equally.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_text import load_trained_model
from src.benchmarks.scoring import LogitsFn, Request, score_requests
from src.device import resolve_device
from src.tokenizer import tokenizer_spec


def validation_loss(path: Path, spec: dict[str, Any], logits: LogitsFn, window: int, device: str) -> float:
    """Score consecutive windows, including the last partial window, without resampling."""
    with h5py.File(path) as f:
        data = f["tokens"]
        if json.loads(data.attrs["tokenizer"]) != spec:
            raise ValueError(f"{path} and model must use the same tokenizer")
        ids = data[:].tolist()
    if len(ids) < 2:
        raise ValueError(f"No next-token targets in {path}")
    requests = [Request((ids[i],), tuple(ids[i + 1 : i + 1 + window])) for i in range(0, len(ids) - 1, window)]
    scores = score_requests(logits, requests, max_length=window, device=device)
    return -sum(score.loglik for score in scores) / (len(ids) - 1)


def main() -> None:
    domains = ("wiki", "prose", "poetry")
    baseline = (*domains, "mixed")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=(*baseline, "13m", "77m"),
        default=baseline,
        metavar="NAME",
        help="Models in models/fa: wiki, prose, poetry, mixed (defaults), 13m or 77m.",
    )
    args = parser.parse_args()
    device = resolve_device("auto")
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", *domains, "mean"])
    for name in args.models:
        model, tok, window, _ = load_trained_model(f"models/fa/{name}.pt", device)
        spec = tokenizer_spec(tok)
        losses = [
            validation_loss(
                Path("data/fa") / domain / "val.h5", spec, lambda x, model=model: model(x)[0], window, device
            )
            for domain in domains
        ]
        writer.writerow([name, *(f"{value:.5f}" for value in (*losses, fmean(losses)))])


if __name__ == "__main__":
    main()
