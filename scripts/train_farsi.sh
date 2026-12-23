#!/usr/bin/env bash
# Train a Persian base model from the repository root after prepare_farsi_data.py --phase N.
set -euo pipefail

case "${1:-}" in
    2) name=13m; size=(--set ffn_hidden=1152 --lr 6e-4 --steps 2400 --batch-size 32) ;;
    3) name=77m; size=(--set n_embed=768 --set n_head=12 --set n_blocks=10 --set ffn_hidden=2176
                      --lr 3e-4 --steps 4000 --batch-size 48) ;;
    *) echo "Usage: bash scripts/train_farsi.sh {2|3}" >&2; exit 2 ;;
esac

# Both sizes use the 256-token context from small. The original 13m and 77m
# presets assume a much larger vocabulary than the shared 4,096-token BPE.
out="models/fa/$name.pt"
if [[ -e "$out" ]]; then
    echo "Checkpoint already exists: $out. Move it before retraining." >&2
    exit 1
fi
python -u scripts/train_transformer.py --preset small --arch modern --seed 42 \
    --device cuda --amp --eval-every 400 --checkpoint-every 800 --keep-last 1 \
    --train-path "data/fa/phase$1/train.h5" --dev-path data/fa/mixed/val.h5 \
    --out-path "$out" --sample "در این جهان" "${size[@]}"
