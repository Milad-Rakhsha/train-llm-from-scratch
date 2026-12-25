# فارسی Data Ledger — `farsi-data`

Every Persian text source gathered for this project, where it lives on disk, its license, and exactly which stage consumed it (pretraining / tokenizer training / SFT / not-yet-used).

> Last updated: 2024-12-24 — after the phase-4 pretrain + full-data SFT completed.

---

## 1. Wikipedia (Persian)

| | |
|---|---|
| **Source** | `wikimedia/wikipedia` dump `20231101.fa` |
| **Raw file** | `data/raw/fa/fa.parquet` (284 MB) |
| **Downloaded by** | `scripts/prepare_farsi_data.py` (`download()` helper, cached) |
| **Content** | Persian Wikipedia articles, text-only |
| **Char budget** | Phase 1: 2M chars · Phase 2: 14M chars · Phase 3: 62M chars · Phase 4: **120M chars** |
| **License** | CC BY-SA 4.0 (Wikimedia terms of use) |
| **Used for** | **Pretraining** — mixed into every phase |

Encoded subsets (HDF5, flat `int32` token streams + JSONL with `{"url","text"}`):

| Artifact | Tokens | Consumed by |
|---|---|---|
| `data/fa/wiki/train.h5` | 639,001 | Baseline experiments |
| `data/fa/mixed/train.h5` + `val.h5` | 1,881,099 + 216,629 | **Pretraining phase 1** (`models/farsi_13m.pt`, `models/student.pt`) |
| `data/fa/phase2/train.h5` | 7,179,985 | Pretraining phase 2 |
| `data/fa/phase3/train.h5` | 25,401,652 | Pretraining phase 3 |
| `data/fa/phase4/train.h5` | **59,890,139** | **Pretraining phase 4** — current best base model |

---

## 2. Ganjoor classical poetry & prose (SQLite)

| | |
|---|---|
| **Source** | Ganjoor Desktop 2.81 database — https://github.com/ganjoor/ganjoor-data (CC BY-NC-SA 4.0) |
| **Raw file** | `data/raw/fa/ganjoor.s3db.zip` (48 MB) |
| **Contents** | `poet` (72 poets) · `cat` (859 collections) · `poem` (63,791) · `verse` (1,649,240 verses) |
| **Used for** | **Pretraining** (verse text) + poem URL list for the summary scraper (§4) |

Works encoded into the pretraining phases (all from this DB):

- **Poetry:** Hafez ghazals · Ferdowsi Shahnameh · Rumi Masnavi (+ phase 3 extras: Mowlavi Shams, Nezami's five treasures, Saadi Boostan, Attar Mantegh-oṭ-ṭeyr)
- **Prose:** Saadi Golestan · Monshi Qelile & Demne · Varavini Marzban-name · Naser Khosrow Safar-name · Attar Tazkerat-ol-Ouliya (+ phase 3 extras: Hojviri Kashf-al-Mahjub, Mowlavi Fihe-ma-fihe, Mowlavi Majāles-e Sabʿa)
- **Phase 4 (new): every poem of every work in the DB — 750 works, all ~1.64M verses, all positions** via `ganjoor_all_docs()`

| Artifact | Tokens |
|---|---|
| `data/fa/poetry/train.h5` + `val.h5` | 639,537 + — |
| `data/fa/prose/train.h5` + `val.h5` | 602,561 + — |
| (same text mixed into) `mixed / phase2 / phase3 / phase4` above | see §1 |

---

## 3. Tokenizer corpus (BPE)

| | |
|---|---|
| **What** | Byte-level BPE, vocab 4,096, trained **from scratch** on the Phase-3 training sample (Wikipedia capped at 6M chars, prose 3M, poetry 4M) |
| **Spec file** | `data/fa/tokenizer.json` (embedded in every checkpoint under `config.tokenizer`) |
| **Trained by** | `scripts/prepare_farsi_data.py` / `scripts/prepare_tiny_data.py` (BPE training path) |
| **Used for** | All pretraining + SFT encoding. `scripts/prepare_poem_sft_data.py` reads it back out of the checkpoint |

---

## 4. Ganjoor "برگردان به زبان ساده" couplet summaries 🆕

| | |
|---|---|
| **Source** | ganjoor.net poem pages — the per-couplet *"برگردان به زبان ساده"* (modern-Farsi paraphrase) blocks |
| **Scraped by** | `scripts/scrape_ganjoor_summaries.py` (threaded, 10 workers, resume-safe) |
| **Raw file** | `data/raw/fa/poem_sft/couplet_summaries.jsonl` (224 MB) |
| **Rows** | **451,913** (451,790 unique — 123 dupes) from 33,705 poem pages |
| **Schema** | `{"poet", "poem_title", "poem_url", "verse", "summary"}` |
| **License** | Site content © Ganjoor; summaries are a mix of human-written (~20.8k) and AI-generated (~358k, prefix `هوش مصنوعی:` — kept, prefix stripped) |
| **Used for** | **SFT** (see §6) |

Coverage by poet:

| Poet | Pairs |
|---|---|
| عطار (Attar) | 101,507 |
| صائب تبریزی (Saeb Tabrizi) | 79,826 |
| مولوی (Rumi) | 66,910 |
| فردوسی (Ferdowsi) | 34,488 |
| جامی (Jami) | 28,791 |
| نظامی (Nezami) | 27,792 |
| عبید زاکانی (Obeyd Zakani) | 26,607 |
| سنایی (Sanai) | 25,994 |
| خاقانی (Khaqani) | 17,438 |
| سعدی (Saadi) | 16,815 |
| ناصرخسرو (Naser Khosrow) | 11,002 |
| خواجوی کرمانی (Khaju Kermani) | 8,840 |
| حافظ (Hafez) | 4,807 |
| باباطاهر (Baba Taher) | 764 |
| فایز (Faez) | 224 |
| خلیل‌الله خلیلی (Khalilollah Khalili) | 108 |

---

## 4b. PersianML/persian-text-corpus (phase 5 web text) 🆕

| | |
|---|---|
| **Source** | https://huggingface.co/datasets/PersianML/persian-text-corpus (MIT license) |
| **What** | 24.6 GB, 28 parquet shards, ~14.7M scraped Persian web documents (articles, essays, news), single `text` column, mean ~2,000 chars/doc |
| **Quality measured** | 96.6% pass our quality filter on a 200k-row sample; 88% usable+unique across shards 0–6 (433k of 3.67M dropped) |
| **Used for** | **Pretraining phase 5** |
| **Script** | `scripts/prepare_phase5_data.py` (shards 0–6 so far; rest of the 28 available for phase 6+) |

Encoded: `data/fa/phase5/train.h5` — **2,460,866,283 tokens** (3.14M web docs + Ganjoor ×2), the current largest pretraining set (~40× phase 4). |

## 5. Downloaded-but-unused (candidates for later stages)

| Source | File | Rows | Notes |
|---|---|---|---|
| kakooch/ganjoor-processed (`poems.jsonl`) | `data/raw/fa/poem_sft/poems.jsonl` (196 MB) | 112,416 poems | Full-text poems by 72 poets; overlaps §2. Could extend pretraining verse quota |
| ysn-rfd Persian instruction ShareGPT | `data/raw/fa/poem_sft/sharegpt_fa_instruction.json` | 5,654 | General Persian Q→A (not poem-specific). ~400 mention poetry. Candidate for general-assistant SFT mixing |
| ErfanMoosaviMonazzah/persian-instructions (Aya, Persian subset) | `data/raw/fa/poem_sft/aya_persian.parquet` | 1,578 | General Persian instructions. Same use as above |
| PQuAD (AUT-NLP) | downloaded on demand by `scripts/sft_farsi4.py` | ~90k QA | Persian SQuAD-style reading comprehension. Used by the (not yet run) phase-4 QA pipeline |
| fa.wikisource.org | — (not scraped) | — | Classical editions, e.g. Qazvini-Ghani Divan-e Hafez; only poem text there, no paraphrase — Ganjoor summaries (§4) are a better fit |

---

## 6. How each stage consumed the data

### Pretraining (`scripts/train_transformer.py`)
Flat token streams from §1+§2, encoded with §3 BPE. Checkpoints in `models/`:

| Checkpoint | Arch | Params | Data | Dev loss |
|---|---|---|---|---|
| `models/student.pt` | student | 3.4M | mixed (phase 1), 20 steps | — |
| `models/farsi_13m.pt` | 13m | 1.3M | mixed, 4,800 steps | 5.52 |
| `models/farsi_13m_phase3.pt` / `_phase3v2.pt` | 13m | 1.3M | phase 3, 5,000 steps | 5.60 / 5.59 |
| `models/student_phase3.pt` | student | 3.4M | phase 3, 5,000 steps | 4.97 |
| `models/student_phase4.pt` | student | 3.4M | **phase 4**, 15,000 steps (~2.6 epochs) | **4.47** ← best base |

### SFT — poem interpreter (`scripts/prepare_poem_sft_data.py` + `scripts/train_poem_sft.py`)
- **Data:** §4 pairs → chat format via `encode_chat` (user: *"این بیت را به فارسی ساده تفسیر کن: …"*, assistant: summary). Prompt-masked loss on assistant tokens only.
- **Packed (full scrape):** `data/fa/poem_sft/train.h5` (441,639 rows × 256) + `dev.h5` (9,013 rows, 2% split). 450,652 usable of 451,913 scraped (1,261 too long for ctx 256).
- **Training runs:**
  - v1 (partial 380k data): `student_phase3.pt` → 3k + 8k steps → `student_phase3_sft2.pt`, dev **3.56**
  - v2 (**full data, fresh phase-4 base**): `student_phase4.pt` → 12,000 steps, batch 64 → `models/student_phase4_sft.pt`, dev **3.06** ← current best

---

## 7. Reproduce everything

(All pretraining uses `KMP_DUPLICATE_LIB_OK=TRUE` on this laptop's Homebrew Python.)

```bash
# 1. Pretraining data (phases 1–3)
python3 scripts/prepare_farsi_data.py --phase 3          # also writes tokenizer if missing

# 2. Pretrain the base
python3 scripts/prepare_farsi_data.py --phase 4
python3 scripts/train_transformer.py --preset student \
  --train-path data/fa/phase4/train.h5 --dev-path data/fa/mixed/val.h5 \
  --out-path models/student_phase4.pt --steps 15000 --eval-every 1000

# 3. Scrape couplet summaries (resumable, ~10 workers)
python3 scripts/scrape_ganjoor_summaries.py

# 4. Build + train the poem interpreter
python3 scripts/prepare_poem_sft_data.py --base models/student_phase3.pt
python3 scripts/train_poem_sft.py --base models/student_phase4.pt \
  --steps 12000 --batch-size 64 --lr 8e-5 --eval-every 1500 \
  --out models/student_phase4_sft.pt
```
