#!/usr/bin/env bash
# Run after scripts/train_farsi4.sh from the repository root.
set -euo pipefail
out=models/fa/phase4
if [[ ! -s "$out/base.pt" ]]; then
    echo "Missing final checkpoint: $out/base.pt" >&2
    exit 1
fi
mkdir -p logs/fa
python -u scripts/eval_farsi4.py "$out/base.pt" | tee logs/fa/phase4-eval.json
python -u scripts/sft_farsi4.py "$out/base.pt" "$out/qa.pt"
