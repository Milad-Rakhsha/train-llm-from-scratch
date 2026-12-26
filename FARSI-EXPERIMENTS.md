# Persian LLM experiments and reproduction

This is the concise report for the current Persian model experiments. For dataset provenance, licensing, preparation, and data-only rebuild commands, see [`FARSI-DATA.md`](FARSI-DATA.md). Older exploratory notes remain in Git history; this document records the current results and supported recipes rather than a chat transcript.

## Current status

Three checkpoints were trained from the 4K-token Persian BPE and the Phase-4 corpus:

| Checkpoint | Stage | Training data | Current result |
|---|---|---|---|
| `models/fa/phase4/base.pt` | Base pretraining | `data/fa/phase4/train.h5` (59,890,139 tokens); dev set `data/fa/mixed/val.h5` (216,629 tokens) | 207,653,888 parameters; 50,000 steps; next-token cross-entropy: checkpoint train loss 1.4195, mixed-validation loss 3.9074. |
| `models/fa/phase4/qa.pt` | Extractive passage-QA SFT from the base | PQuAD: 16,502 fitting training examples × 3 epochs; 512 sampled validation examples | Masked answer-token cross-entropy: last logged train loss 0.122; PQuAD validation loss 0.789 at step 3,000. Final exact-match was not preserved. This is short-answer extraction, not general chat. |
| `models/fa/phase4/poem.pt` | Verse-explanation SFT from the base | `data/fa/poem_sft/{train,dev}.h5` (441,639 / 9,013 packed rows) | Masked assistant-token cross-entropy on the held-out Ganjoor-derived dev rows decreased from 2.487 to 1.719 at step 27,000 during one epoch (~27,600 steps). |

The QA and verse-explanation checkpoints are **separate fine-tunes from the same base**, not sequential stages. The exact final checkpoint artifacts are local files and are not in Git. Their approximate on-disk size is 2.4 GB each because the checkpoints retain training state. Use an artifact store or copy them to another machine; the commands below retrain, rather than download, the weights.

## Experiment history

This is a compact chronology; the early-phase metrics below are recorded in the original experiment log and were not rerun for this report. Cross-entropy is in nats per predicted/supervised token. The Phase-4 base, QA, and poem losses use different datasets and masks, so compare them only within their own evaluation protocol.

| Generation | Model / data | Recorded evaluation |
|---|---|---|
| Initial pipeline smoke test | 139,648 parameters; 200 steps on synthetic Persian weather reports | Validation loss 5.889 → 0.475. Demonstrated the pipeline only; it did not test general Persian ability. |
| Phase 1 mixed-corpus model | 2.56M parameters; 1,200 steps; Wikipedia, prose, poetry | Mean held-out cross-entropy 4.806 across the three domain splits. |
| Phase 2 | 13.08M parameters; 2,400 steps; expanded corpus | Mean held-out cross-entropy 4.063 on those same three domain splits. |
| Phase 3 | 76.89M parameters; 4,000 steps; 25.40M-token corpus | Mean held-out cross-entropy 3.780 on the same three domain splits. Data and model size both changed, so the gain cannot be attributed to model size alone. |
| Phase 4 — current 4K track | 207.65M parameters; 50,000 steps; 59.89M-token stream | `models/fa/phase4/base.pt`; mixed-validation loss 3.9074. This validation mixture differs from the earlier domain-specific evaluation. |
| Post-training | Two independent SFT branches from the Phase-4 base: PQuAD QA and Ganjoor verse explanation | Checkpoint-specific dev results are in the current-status table above. |

A separate 16K-vocabulary style-control pipeline also exists (`data/fa/phase4_controlled/`, `models/fa/phase4_controlled/`). It is a separate experiment, not the data or model lineage of the 207M checkpoints described here.

## Base pretraining

### Configuration and data

- Modern decoder: RoPE, RMSNorm, SwiGLU, grouped-query attention.
- `n_embed=1024`, `n_head=16`, `n_blocks=16`, `ffn_hidden=2688`.
- 4,096-token BPE; 256-token context; batch size 40; bf16 AMP; seed 42.
- 50,000 optimizer steps at LR 1.5e-4, decayed 10× at step 40,000.
- 512M training tokens consumed, or about 8.5 passes over the 59.9M-token stream.
- Trained on one RTX 5080 16 GB. The run was interrupted and resumed, so elapsed wall-clock time is not a reliable single-run benchmark.

The checkpoint stores the per-step loss history under `losses`. A 2,048-step moving average reached 1.506 at step 48,834 and was 1.514 at the final step. The checkpoint's `dev_loss=3.9074` is measured on `data/fa/mixed/val.h5`, a different data mixture from the Phase-4 training stream; do not interpret the train/dev gap as a clean same-distribution overfitting measurement.

**This run used the 4K-vocabulary corpus at `data/fa/phase4/train.h5`.** It did not use the separate 16K style-controlled data built by `scripts/prepare_farsi4.py`; that pipeline now writes to `data/fa/phase4_controlled/` and trains to `models/fa/phase4_controlled/`. See [`FARSI-DATA.md`](FARSI-DATA.md#important-there-are-two-phase-4-builders).

### Train or resume

Prepare the data as described in `FARSI-DATA.md`, then run:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_farsi4_200m.sh
```

The script writes periodic checkpoints under `models/fa/phase4/checkpoints/` and the final checkpoint to `models/fa/phase4/base.pt`. If the run is interrupted before the final checkpoint is written, rerun with:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_farsi4_200m.sh --resume latest
```

Do not run two jobs that write to the same model/data paths concurrently. The first QA attempt in this project was damaged by overlapping runs; the final QA checkpoint was produced by a clean single-process rerun.

## Supervised fine-tuning

### Passage-based QA

`scripts/sft_farsi4.py` uses the first reference answer in each answerable PQuAD example. The prompt contains `متن:` (passage) and `پرسش:` (question); only the answer and its end-of-turn token are supervised. At a 256-token window, 16,502 training examples fit. The script samples 512 validation examples and downloads/caches PQuAD when needed.

```bash
HDF5_USE_FILE_LOCKING=FALSE python -u scripts/sft_farsi4.py \
    models/fa/phase4/base.pt models/fa/phase4/qa.pt \
    --train-size 16502 --epochs 3
```

QA inference returns only a short answer span by design:

```bash
python scripts/generate_farsi4.py models/fa/phase4/qa.pt \
    "پایتخت ایران کدام شهر است؟" \
    --context "تهران، پایتخت و بزرگ‌ترین شهر ایران است."
```

### Verse explanation / paraphrase

The prepared training set comes from Ganjoor couplet summaries. Each example asks for a single verse/couplet to be explained or paraphrased in simple/modern Persian. **It does not train general classical-prose modernization or open-ended literary question answering.** Those were exploratory prompts, not represented by this dataset.

Build the packed dataset as described in `FARSI-DATA.md`, then run one epoch:

```bash
HDF5_USE_FILE_LOCKING=FALSE python -u scripts/sft_poem_farsi.py \
    models/fa/phase4/base.pt models/fa/phase4/poem.pt
```

For a quick, deliberately shortened run, append `--max-steps 5000`; that is not equivalent to the reported full epoch.

A minimal inference example using the checkpoint's tokenizer and chat template:

```bash
python - <<'PY'
import torch
from scripts.generate_text import load_trained_model
from src.post_training.chat_template import encode_prompt

model, tok, window, _ = load_trained_model("models/fa/phase4/poem.pt", "cuda")
messages = [{"role": "user", "content":
    "این ابیات را به فارسی امروزی بازگو کن:\nتوانا بود هر که دانا بود\nز دانش دل پیر برنا بود"}]
ids = encode_prompt(messages, tokenizer=tok)
with torch.no_grad():
    out = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=120,
                         context_window=window, temperature=0.8, top_k=1)
generated = out[0, len(ids):].tolist()
if tok.eot_token in generated:
    generated = generated[:generated.index(tok.eot_token)]
print(tok.decode(generated))
PY
```

The sample generations are qualitative only. An exploratory prose-modernization prompt produced a plausible answer, but prose modernization and literary Q&A are outside the trained task; verse explanations were inconsistent.

## Evaluation and interpretation

- Base loss, QA answer loss, and poem-SFT loss use different data and masks; they are not directly comparable to one another.
- The QA log records dev loss, but a final exact-match figure for the 16.5k × 3 run is not preserved in the checked-in artifacts. Re-evaluate before quoting one.
- The poem-SFT dev loss is measured on the held-out rows of the same Ganjoor-derived verse-summary task. It does not measure general Persian instruction-following.
- `scripts/eval_farsi4.py` can evaluate held-out domain bits-per-byte. Its poet-tag metrics apply only to checkpoints with the corresponding 16K style-control tokens.

## Data status and next work

- **Phase 4:** the 4K data used by the 207M base is ready; the model has completed 50,000 steps.
- **Phase 5:** `data/fa/phase5/train.h5` is a prepared 2.46B-token PersianML/Ganjoor corpus. The current 207M model has **not** been continued on it.
- **Context:** the trained base uses 256 tokens. Increasing context requires a deliberate continuation/extension experiment and new evaluation; it is not already part of these checkpoints.
- **Next comparisons:** evaluate a Phase-5 continuation against the Phase-4 base on held-out PersianML data, then rerun QA and verse SFT only if the base improves.

## Checkpoint handling

Do not commit the multi-GB `.pt` files to ordinary Git. Keep the exact files in a backup/artifact store and record a checksum plus the associated Git revision and data manifests. The final outputs are `base.pt`, `qa.pt`, and `poem.pt`; `qa_8k_1ep.pt` is an earlier comparison run, not the final QA checkpoint. The corrupted overlapping-run checkpoint is not a valid model artifact.
