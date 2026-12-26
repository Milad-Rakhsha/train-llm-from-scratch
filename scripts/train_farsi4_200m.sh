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
# Vocab note: the existing tokenizer.json is 4096 tokens. If phase4/train.h5 was
# packed with the intended 16384-vocab tokenizer it will contain IDs >= 4096 and
# this run will fail. Verify first (needs h5py):
#   python3 -c "import h5py; f=h5py.File('data/fa/phase4/train.h5','r'); d=f['data']; print(d.max(), d.dtype)"
# If IDs >= 4096, either re-pack phase4 with the 4096 tokenizer, or switch
# --set vocab_size=16384 below (model grows to ~216M; generation needs a 16384
# tokenizer that does not yet exist).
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

# ~203M tied-parameter modern config (vocab 4096):
#   n_embed=1024, n_head=16, n_blocks=16, ffn_hidden=2688, tie_embeddings=on
# Parameter breakdown: ~199M in blocks + ~4.2M tied embeddings ≈ 203M total.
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
