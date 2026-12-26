# Moving the Persian LLM project to another machine

Git carries source code and documentation. The project’s datasets, logs, and model checkpoints are gitignored local artifacts; moving the repository alone does **not** move them. For data sources, licenses, and rebuild commands, see [`FARSI-DATA.md`](FARSI-DATA.md). For training recipes and results, see [`FARSI-EXPERIMENTS.md`](FARSI-EXPERIMENTS.md).

## 1. Get the code and environment

```bash
git clone https://github.com/Milad-Rakhsha/train-llm-from-scratch.git
cd train-llm-from-scratch
git checkout milad/farsi

uv venv
source .venv/bin/activate
# Install a CUDA-enabled PyTorch build appropriate for the host/driver.
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
uv pip install pyarrow huggingface_hub
```

Use a CUDA-capable GPU for the reported 200M training recipes. The original run used an RTX 5080 16 GB. CPU inference is possible but slow; training times will vary by GPU, storage, and software versions.

## 2. Choose what to transfer

### To run inference with the final models

Copy these exact checkpoint files, preserving the paths:

| Artifact | Approximate size | Description |
|---|---:|---|
| `models/fa/phase4/base.pt` | 2.44 GB | 207.65M-parameter base model |
| `models/fa/phase4/qa.pt` | 2.44 GB | PQuAD passage-QA SFT checkpoint |
| `models/fa/phase4/poem.pt` | 2.44 GB | Ganjoor verse-explanation SFT checkpoint |

Together they occupy about 7.3 GB. The tokenizer/config are embedded in the checkpoints, so generation does not require the HDF5 training files. `qa_8k_1ep.pt` is an earlier comparison run; it is not required. Do not transfer the checkpoint from the overlapping/zero-loss QA attempt as a valid result.

Use an external drive, object/artifact storage, or an appropriate model host. Do not add these files to normal Git: each is multi-GB and GitHub’s ordinary per-file limit is 100 MB. No Hugging Face model repository is currently configured by this project.

### To continue or reproduce base pretraining

Transfer the following data artifacts:

```text
data/fa/phase4/train.h5
data/fa/mixed/val.h5
```

`data/fa/tokenizer.json` is useful for inspection and data preparation; the base checkpoint also embeds its tokenizer. To rebuild data instead of copying it, use the 4K Phase-4 commands in `FARSI-DATA.md`—do not run the separate 16K style-controlled packer into the same directory.

### To reproduce either SFT

- QA SFT downloads/caches PQuAD when run, so internet access is needed if it is not already cached.
- Verse-explanation SFT needs `data/fa/poem_sft/{train,dev}.h5`. To rebuild those files, the raw Ganjoor summaries and a compatible base checkpoint are needed; see `FARSI-DATA.md`.

The prepared Phase-5 file (`data/fa/phase5/train.h5`, about 9.84 GB) is optional: it is not used by the three final checkpoints above. It is required only for a future Phase-5 continuation experiment.

## 3. Copy while preserving paths

Example from an external drive mounted at `/mnt/drive`:

```bash
mkdir -p models/fa/phase4
rsync -av --progress \
  /mnt/drive/train-llm/models/fa/phase4/base.pt \
  /mnt/drive/train-llm/models/fa/phase4/qa.pt \
  /mnt/drive/train-llm/models/fa/phase4/poem.pt \
  models/fa/phase4/

rsync -av --progress \
  /mnt/drive/train-llm/data/fa/phase4/ \
  data/fa/phase4/
rsync -av --progress \
  /mnt/drive/train-llm/data/fa/mixed/val.h5 \
  data/fa/mixed/val.h5
rsync -av --progress \
  /mnt/drive/train-llm/data/fa/poem_sft/ \
  data/fa/poem_sft/
```

Run only the copy blocks for the task you need. Check available space first; the three final checkpoints alone need roughly 7.3 GB.

## 4. Verify the copied checkpoints

```bash
python - <<'PY'
from src.checkpoint import load_checkpoint, model_config_from_checkpoint
for path in (
    "models/fa/phase4/base.pt",
    "models/fa/phase4/qa.pt",
    "models/fa/phase4/poem.pt",
):
    ckpt = load_checkpoint(path, map_location="cpu")
    cfg = model_config_from_checkpoint(ckpt)
    print(path, "steps=", ckpt.get("steps"), "arch=", cfg.get("arch"), "vocab=", cfg.get("vocab_size"))
PY
```

Then try inference, for example:

```bash
python scripts/generate_farsi4.py models/fa/phase4/qa.pt \
  "پایتخت ایران کدام شهر است؟" \
  --context "تهران، پایتخت و بزرگ‌ترین شهر ایران است."
```

## 5. Reproduce by retraining

The commands in `FARSI-EXPERIMENTS.md` and `FARSI-DATA.md` rebuild data and train equivalent checkpoints. They do **not** fetch the existing `.pt` files, and GPU/runtime nondeterminism means a retrained checkpoint is not guaranteed to be bit-for-bit identical. Preserve the original files separately if exact checkpoint identity matters.
