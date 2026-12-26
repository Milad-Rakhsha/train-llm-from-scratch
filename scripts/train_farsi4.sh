#!/usr/bin/env bash
# Continue the expanded Phase 3 model for one pass over the weighted Phase 4 stream.
# From the repository root, prepare the data and run scripts/init_farsi4.py first.
set -euo pipefail
data=data/fa/phase4_controlled
out=models/fa/phase4_controlled
if [[ -e "$out/base.pt" ]]; then
    echo "Existing final checkpoint: $out/base.pt" >&2
    exit 1
fi
resume="$out/init.pt"
if compgen -G "$out/base_checkpoints/checkpoint_step_*.pt" >/dev/null; then
    resume=latest
fi
python -u scripts/train_transformer.py --preset small --arch modern --device cuda --amp --seed 42 \
    --set n_embed=768 --set n_head=12 --set n_blocks=10 --set ffn_hidden=2176 \
    --steps 50000 --batch-size 40 --lr 1.5e-4 --set t_eval_iters=8 --eval-every 500 \
    --checkpoint-every 1000 --keep-last 2 --resume "$resume" \
    --train-path "$data/train.h5" --dev-path "$data/val.h5" \
    --out-path "$out/base.pt" --sample "در این جهان"
