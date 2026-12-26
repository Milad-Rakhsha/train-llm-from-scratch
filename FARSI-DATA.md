# Persian data ledger

This file is the source of truth for **data provenance, licenses, preparation, and derived data artifacts** in the Persian training track. Model configurations, training metrics, and final checkpoint locations belong in [`FARSI-EXPERIMENTS.md`](FARSI-EXPERIMENTS.md).

> Data and model artifacts under `data/` and `models/` are local, gitignored files. Git contains the preparation code and these instructions, not the artifacts themselves.

## Data sources

| Source | Raw artifact / preparation | Use and status | License / redistribution note |
|---|---|---|---|
| [Persian Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), dump `20231101.fa` | `data/raw/fa/fa.parquet`; downloaded/cached by `scripts/prepare_farsi_data.py` | Pretraining phases 1–4; Phase 4 uses a 120M-character budget | CC BY-SA 4.0; retain attribution and comply with share-alike terms. |
| [Ganjoor Desktop](https://github.com/ganjoor/desktop/releases/tag/v2.81) database | `data/raw/fa/ganjoor.s3db.zip`; used by `scripts/prepare_farsi_data.py`, `scripts/prepare_farsi4.py`, and `scripts/prepare_phase5_data.py` | Classical poetry and prose for pretraining; source poem URLs for the summary scraper | Ganjoor data is identified as CC BY-NC-SA 4.0 in its project materials. Check the source terms before redistributing derivatives. |
| Ganjoor.net “برگردان به زبان ساده” couplet summaries | `data/raw/fa/poem_sft/couplet_summaries.jsonl`; `scripts/scrape_ganjoor_summaries.py` | Poem-explanation SFT; 451,913 scraped rows, 451,790 unique. The collection mixes contributor-written and AI-generated summaries; the scraper/ledger records the details. | Website content has separate rights/terms from the Ganjoor Desktop database. Do not assume it is freely redistributable; review its terms before sharing data or model weights. |
| [PersianML/persian-text-corpus](https://huggingface.co/datasets/PersianML/persian-text-corpus) | `scripts/prepare_phase5_data.py --shards 0-6`; output `data/fa/phase5/` | Phase-5 web/news text corpus is prepared, **but has not been used to continue the 207M base model**. Seven of 28 shards were used. | Dataset card declares MIT. Preserve source attribution and verify upstream card/revision when rebuilding. |
| [PQuAD](https://github.com/AUT-NLP/PQuAD) | Downloaded on demand by `scripts/sft_farsi4.py` into `data/raw/fa/pquad/Dataset/` | Extractive passage-QA SFT. The current 256-token setup uses 16,502 answerable training examples that fit and samples 512 validation examples. | Source project identifies CC BY-SA 4.0. Retain attribution/share-alike notices as required. |
| [kakooch/ganjoor-processed](https://huggingface.co/datasets/kakooch/ganjoor-processed) | `data/raw/fa/poem_sft/poems.jsonl` | Downloaded candidate; not part of the current 207M base or SFT recipes. | Check the dataset card and underlying source terms before reuse or redistribution. |
| Persian ShareGPT instructions; Persian subset of Aya | `data/raw/fa/poem_sft/sharegpt_fa_instruction.json`, `aya_persian.parquet` | Downloaded candidates; not used in the current final checkpoints. | Follow each dataset card and upstream-source terms. |

The precise Ganjoor Desktop source revision, PersianML shard range, and PQuAD URL revision are pinned in the corresponding preparation scripts. When the scripts or source revisions change, update this ledger in the same commit.

## Tokenizer

The current 200M base uses `data/fa/tokenizer.json`, a byte-level BPE with **4,096 vocabulary entries** (3,839 merges plus byte tokens and the end-of-text token). Its tokenizer spec is also stored in each checkpoint. EOT is ID 4095 for this tokenizer.

The style-controlled experiment uses a different **16,384-token** tokenizer with style control tokens. Keep those vocabularies and their HDF5 outputs separate.

## Derived datasets and which runs used them

| Artifact | Contents | Consumed by / state |
|---|---|---|
| `data/fa/mixed/{train,val}.h5` | Phase-1 mixed stream and held-out validation stream; the validation stream has 216,629 tokens | Base-model validation for the 207M run; also the held-out source set for later data preparation. |
| `data/fa/phase4/train.h5` | 59,890,139-token stream, 4,096-token BPE | **Used by `models/fa/phase4/base.pt`**, the 207,653,888-parameter base model. This is the 4K-vocabulary Phase-4 workflow. |
| `data/fa/phase4_controlled/{train,val}.h5` | 16,384-token style-controlled corpus; source control tokens are prepended to 256-token windows | Optional/older style-control workflow built by `scripts/prepare_farsi4.py`; not the dataset used by the 207M base. |
| `data/fa/phase5/train.h5` and `train.jsonl` | 2,460,866,283 tokens from PersianML shards 0–6 plus Ganjoor text repeated twice | **Prepared only**; no Phase-5 continuation checkpoint exists yet. |
| `data/fa/poem_sft/{train,dev}.h5` | 441,639 training rows and 9,013 dev rows; 256-token rows with `tokens` and `loss_mask` | Used by `models/fa/phase4/poem.pt`. Each example is a **single verse/couplet → simple modern Persian explanation/paraphrase** chat task. It is not a general prose-modernization or literary-Q&A dataset. |
| `data/fa/phase4_qa/{qa_train,qa_val}.h5` | Generated by the QA SFT script; packed tokens plus assistant-answer loss masks | Used transiently by `scripts/sft_farsi4.py`; can be regenerated from the cached/downloadable PQuAD source. |

### Important: there are two Phase-4 builders

These are distinct experiments and must not overwrite one another:

1. **4K vocabulary, 200M base:** `scripts/prepare_farsi_data.py --phase 4` writes `data/fa/phase4/train.h5`. This is the data used for `models/fa/phase4/base.pt`.
2. **16K vocabulary, style controls:** `scripts/prepare_farsi4.py {tokenizer,collect,pack}` writes `data/fa/phase4_controlled/`. Its model outputs are under `models/fa/phase4_controlled/`.

The output paths were separated so the two builders can no longer silently replace each other’s tokenizer or token stream.

## Rebuild data

Run commands from the repository root in the project virtual environment. Requirements include the project dependencies plus `pyarrow`; Phase 5 additionally needs `huggingface_hub`.

### 4K Phase-4 data for the 207M base

```bash
python scripts/prepare_farsi_data.py --phase 1  # tokenizer + mixed train/validation; source downloads are cached
python scripts/prepare_farsi_data.py --phase 4  # data/fa/phase4/train.h5
```

This requires the source downloads used by the script (Persian Wikipedia and Ganjoor). `--phase 1` is needed to create the 4K tokenizer and held-out `mixed/val` used by Phase 4.

### Optional 16K style-controlled Phase 4

```bash
python scripts/prepare_farsi_data.py --phase 1
python scripts/prepare_farsi_data.py --phase 2
python scripts/prepare_farsi_data.py --phase 3
python scripts/prepare_farsi4.py tokenizer
python scripts/prepare_farsi4.py collect
python scripts/prepare_farsi4.py pack
```

The three earlier phases supply the Phase-3 checkpoint-era training sample and held-out documents used by this separate pipeline. Outputs go under `data/fa/phase4_controlled/`.

### Phase-5 corpus

```bash
uv pip install pyarrow huggingface_hub
python scripts/prepare_phase5_data.py --shards 0-6
```

This requires the 4K tokenizer, the mixed validation JSONL for de-duplication, and the local Ganjoor database. Output is a derived dataset—not a trained model.

### Poem explanation SFT data

```bash
python scripts/scrape_ganjoor_summaries.py
python scripts/prepare_poem_sft_data.py --base models/fa/phase4/base.pt
```

The scraper is resumable. Rebuilding the packed data needs the raw summaries and a checkpoint with the desired tokenizer/context configuration. See [`FARSI-EXPERIMENTS.md`](FARSI-EXPERIMENTS.md) for the actual training command and results.

### PQuAD QA data

No separate preprocessing command is required: `scripts/sft_farsi4.py` downloads/caches PQuAD and writes the packed files under `data/fa/phase4_qa/` when it runs.

## Data and model distribution

The raw data and derived HDF5 files are gitignored. The final `.pt` checkpoints are also gitignored and approximately 2.4 GB each because they contain training state. **Do not add them to ordinary Git.** To reproduce the runs on another machine, transfer the required data artifacts and checkpoints using an external drive or a model/artifact host; alternatively, rebuild the data and retrain using the recipes in [`FARSI-EXPERIMENTS.md`](FARSI-EXPERIMENTS.md). Check source licensing before publishing derived datasets or model weights.
