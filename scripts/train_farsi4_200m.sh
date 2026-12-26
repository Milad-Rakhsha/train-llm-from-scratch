#!/usr/bin/env bash
# Train a ~200M parameter Persian base model from the phase-4 corpus.
#
# Prerequisites (run once):
#   uv pip install torch --index-url https://download.pytorch.org/whl/cu128
#   uv pip install h5py pyarrow
#   mkdir -p models/fa/phase4
#
# Data required (already present in data/):
#   data/fa/phase4/train.h5   (tokenized phase-4 corpus)
#   data/fa/mixed/val.h5      (validation set; phase4/val.h5 was never created)
#   data/fa/tokenizer.json    (4096-vocab BPE — the only tokenizer on disk)
#
# This workflow uses the 4096-token BPE and data/fa/phase4/train.h5. The separate
# style-controlled 16,384-vocabulary workflow writes to data/fa/phase4_controlled.
# Optional read-only preflight (needs h5py):
#   python3 -c "import h5py, numpy as np; d=h5py.File('data/fa/phase4/train.h5','r')['tokens']; print('max id:', int(np.max(d[:])))"
#
# From the repository root:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/train_farsi4_200m.sh
set -euo pipefail

out=models/fa/phase4
mkdir -p "$out"

if [[ -e "$out/base.pt" ]]; then
    echo "Existing final checkpoint: $out/base.pt" >&2
    exit 1
fi

# Modern config (vocab 4096): n_embed=1024, n_head=16, n_blocks=16,
# ffn_hidden=2688. The trainer reports 207,653,888 parameters for this setup.
python -u scripts/train_transformer.py --preset small --arch modern --device cuda --amp --amp-dtype bf16 --seed 42 \
    --set vocab_size=4096 \
    --set n_embed=1024 --set n_head=16 --set n_blocks=16 --set ffn_hidden=2688 \
    --set t_context_length=256 \
    --steps 50000 --batch-size 40 --lr 1.5e-4 \
    --set t_lr_decayed=1.5e-5 --set t_lr_decay_step=40000 \
    --eval-every 500 --set t_eval_iters=8 \
    --checkpoint-every 1000 --keep-last 2 --checkpoint-dir "$out/checkpoints" \
    --train-path data/fa/phase4/train.h5 \
    --dev-path data/fa/mixed/val.h5 \
    --out-path "$out/base.pt" \
    --sample "در این جهان" \
    --report-memory \
    "$@"
