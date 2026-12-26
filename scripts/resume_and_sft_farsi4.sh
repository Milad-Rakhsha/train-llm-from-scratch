#!/usr/bin/env bash
# Resume ~200M Persian base-model training to 50,000 steps, then run SFT + eval.
#
# Stage 1 resumes from the newest periodic checkpoint and writes
# models/fa/phase4/base.pt. Use only for an interrupted, unfinished base run.
# Stage 2 fine-tunes on all 16,502 fitting PQuAD examples for 3 epochs.
# Stage 3 evaluates the base and QA checkpoints and writes logs/fa/phase4-eval.json.
#
# Run once from the repo root:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/resume_and_sft_farsi4.sh
#
# NOTE: I cannot continuously monitor this across sessions, so this script chains
# all three stages together. Run it in a terminal multiplexer (tmux/screen) or
# with nohup if you want it to survive disconnects.
set -euo pipefail

BASE=models/fa/phase4/base.pt
SFT_OUT=models/fa/phase4/qa.pt
CKPT_DIR=models/fa/phase4/checkpoints

echo "=== STAGE 1: resume base-model training (41,000 -> 50,000 steps) ==="
if [[ -e "$BASE" ]]; then
    echo "Final checkpoint already exists: $BASE" >&2
    exit 1
fi
mkdir -p "$CKPT_DIR" logs/fa

python -u scripts/train_transformer.py --preset small --arch modern --device cuda --amp --amp-dtype bf16 --seed 42 \
    --set vocab_size=4096 \
    --set n_embed=1024 --set n_head=16 --set n_blocks=16 --set ffn_hidden=2688 \
    --set t_context_length=256 \
    --steps 50000 --batch-size 40 --lr 1.5e-4 \
    --set t_lr_decayed=1.5e-5 --set t_lr_decay_step=40000 \
    --eval-every 500 --set t_eval_iters=8 \
    --checkpoint-every 1000 --keep-last 2 --checkpoint-dir "$CKPT_DIR" \
    --resume latest \
    --train-path data/fa/phase4/train.h5 \
    --dev-path data/fa/mixed/val.h5 \
    --out-path "$BASE" \
    --sample "در این جهان" \
    --report-memory 2>&1 | tee logs/fa/phase4-train.log

echo "=== STAGE 1 done: $BASE ==="

echo "=== STAGE 2: SFT on PQuAD (Persian passage QA) ==="
python -u scripts/sft_farsi4.py "$BASE" "$SFT_OUT" --train-size 16502 --epochs 3 2>&1 | tee logs/fa/phase4-sft.log

echo "=== STAGE 2 done: $SFT_OUT ==="

echo "=== STAGE 3: evaluation (bits/byte + poet tags) ==="
python -u scripts/eval_farsi4.py "$BASE" "$SFT_OUT" 2>&1 | tee logs/fa/phase4-eval.json

echo "=== ALL DONE ==="
