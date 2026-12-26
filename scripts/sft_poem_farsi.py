"""Fine-tune the Persian base model on the packed literary instruction set.

    python scripts/sft_poem_farsi.py models/fa/phase4/base.pt models/fa/phase4/poem.pt
    python scripts/sft_poem_farsi.py models/fa/phase4/base.pt models/fa/phase4/poem.pt --max-steps 5000

Trains on the pre-packed data/fa/poem_sft/{train,dev}.h5: 441,639 rows (and 9,013 dev
rows) of 256 tokens, chat-formatted poetry explanations, prose modernization and
literary Q&A, with loss masks on the assistant turns. One epoch is about 27,600
steps of batch 16 (~1 hour on an RTX 5080); --max-steps caps it for a first taste.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.sft_farsi4 import training_config
from scripts.train_sft import train
from src.checkpoint import load_checkpoint, model_config_from_checkpoint

POEM = Path("data/fa/poem_sft")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=1, help="Supervised training epochs")
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Cap optimizer steps; -1 = run full epochs (a cap shortens the cosine schedule)")
    parser.add_argument("--eval-steps", type=int, default=1000,
                        help="Evaluate on the dev rows every N steps (the dev pass costs ~30s)")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Existing checkpoint: {args.out}")
    config = model_config_from_checkpoint(load_checkpoint(args.base))
    cfg = training_config(
        config, args.base, args.out, POEM,
        epochs=args.epochs, train_file="train.h5", dev_file="dev.h5",
        eval_steps=args.eval_steps, max_steps=args.max_steps,
    )
    train(cfg)


if __name__ == "__main__":
    main()
