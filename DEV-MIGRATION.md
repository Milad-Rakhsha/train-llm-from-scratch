# Dev Migration — macOS laptop → RTX 5080 Linux machine

This repo is now committed at `36aef83` (branch `milad/farsi`) with the full Farsi
pipeline in Git. Everything *code* moves via `git clone` / `git push`. The things
Git can't carry are the big generated artifacts — those go on the hard drive.

---

## 1. Move via Git (the repo itself)

```bash
# on this laptop, when ready:
git remote add <name> <your-git-remote>   # if not already pushed somewhere
git push -u milad/farsi

# on the 5080 machine:
git clone <your-git-remote> train-llm-from-scratch
cd train-llm-from-scratch
git checkout milad/farsi
pip install -e .          # editable install: config/, src/, data_loader/, ui/ on path
pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell (sm_120) needs torch ≥ 2.7 / CUDA 12.8+
```

## 2. Pack onto the hard drive (generated artifacts, ~2.7 GB total)

Copy these paths **with their directory structure preserved** (relative to repo root):

| Path | Size | What it is | Regenerable? |
|---|---|---|---|
| `models/student_phase4.pt` | 41 MB | **Best base checkpoint** (pretrained, 3.4M params) | expensive: 15k steps pretraining |
| `models/student_phase4_sft.pt` | 14 MB | **Best SFT checkpoint** (poem interpreter, dev 3.06) | expensive: 12k SFT steps on top |
| `models/student_phase3*.pt` | ~110 MB | Earlier bases + SFT rounds (history, optional) | yes |
| `models/farsi_13m*.pt` | ~150 MB | 13M-param family (history, optional) | yes |
| `data/fa/tokenizer.json` | 47 KB | **BPE tokenizer (vocab 4096)** — embedded in every checkpoint too | cheap to move, critical |
| `data/fa/phase4/train.h5` | 227 MB | Phase-4 pretraining tokens (60M tokens) | ~30 min prep |
| `data/fa/mixed/{train,val}.h5` + `.jsonl` | 19 MB | Phase-1 baseline + **val.h5 used as dev set for all pretraining evals** | cheap |
| `data/fa/poetry/`, `data/fa/prose/` | 13 MB | Phase-1 domain splits (optional) | cheap |
| `data/fa/poem_sft/{train,dev}.h5` | ~740 MB | **SFT pack** (441k verse→summary rows) | ~15 min prep |
| `data/raw/fa/fa.parquet` | 284 MB | Persian Wikipedia dump shard 0 (source) | re-downloadable |
| `data/raw/fa/ganjoor.s3db.zip` | 48 MB | Ganjoor full DB (source of all poetry) | re-downloadable |
| `data/raw/fa/poem_sft/couplet_summaries.jsonl` | 224 MB | Scraped 451k couplet summaries (source of SFT pack) | ~2 h re-scrape (resumable) |
| `data/raw/fa/poem_sft/poems.jsonl` | 196 MB | kakooch poems (unused candidate) | re-downloadable |

**Minimum viable set (≈1.4 GB):** `models/student_phase4*.pt` (2 files),
`data/fa/tokenizer.json`, `data/fa/phase4/train.h5`, `data/fa/mixed/val.h5`,
`data/fa/poem_sft/{train,dev}.h5`, `data/raw/fa/poem_sft/couplet_summaries.jsonl`.

Everything under `data/raw/` is re-downloadable from public sources (see
`FARSI-DATA.md` for every URL), and the h5 packs can be rebuilt with
`scripts/prepare_farsi_data.py --phase 4` and `scripts/prepare_poem_sft_data.py` —
so if the drive is tight, raw files are the first thing to drop.

Suggested rsync (to an external drive mounted at `/Volumes/DRIVE`):

```bash
rsync -av --progress \
  models/student_phase4.pt models/student_phase4_sft.pt \
  /Volumes/DRIVE/train-llm/models/

rsync -av --progress \
  data/fa/tokenizer.json \
  data/fa/mixed/ data/fa/phase4/ data/fa/poem_sft/ \
  /Volumes/DRIVE/train-llm/data/fa/

rsync -av --progress data/raw/fa/ /Volumes/DRIVE/train-llm/data/raw/fa/
```

## 3. On the 5080 machine — verify before continuing development

```bash
python3 scripts/train_transformer.py --preset tiny --steps 50 --device cuda --amp --amp-dtype bf16   # smoke test CUDA
python3 - << 'EOF'  # verify checkpoints load
from src.checkpoint import load_checkpoint, model_config_from_checkpoint
from src.models.factory import build_model
import torch
ckpt = load_checkpoint('models/student_phase4.pt')
cfg = model_config_from_checkpoint(ckpt)
m = build_model(cfg); m.load_state_dict(ckpt['model_state_dict']); m.to('cuda').eval()
print('OK', sum(p.numel() for p in m.parameters()), 'params on', next(m.parameters()).device)
EOF
```

Then the next training run (bigger model, ~100–200M params, phase-5 data) is:

```bash
python3 scripts/train_transformer.py --preset small \
  --train-path data/fa/phase5/train.h5 --dev-path data/fa/mixed/val.h5 \
  --out-path models/small_phase5.pt --steps 15000 \
  --device cuda --amp --amp-dtype bf16
```

(`small` = 13.9M params. For the real 100–200M model, add a custom preset to
`config/presets.py` — e.g. n_embed 768 / 12 blocks ≈ 85M, n_embed 1024 / 16
blocks ≈ 200M. The GPU table in README.md is the sizing reference.)

## 4. What's NOT moved (regenerable or disposable)

- `logs/` — training logs ( disposable )
- `models/*.pt` other than the two above — history; regenerable from recipes in `FARSI-DATA.md` §7
- `__pycache__`, `.venv`, HF cache (`~/.cache/huggingface`) — rebuilt on demand
- `data/fa/poetry/`, `data/fa/prose/`, `data/fa/wiki/`, `data/fa/phase2/`, `data/fa/phase3/` — regenerable via `prepare_farsi_data.py --phase {1,2,3}`
