# Explore exmample training

> experiment with a custom llm&#x20;
>
> I want to try this&#x20;
> [https://github.com/Milad-Rakhsha/train-llm-from-scratch#who-this-is-for](https://github.com/Milad-Rakhsha/train-llm-from-scratch#who-this-is-for)
>
> but for a differnet data set in different language, can you create a worktree we cna work on that?&#x20;
> how does this work with another language like farsi and another completely different data set?

<details><summary>4 previous messages</summary>

> <details><summary>Searched the web</summary>
>
> Searched the web for `https://github.com/Milad-Rakhsha/train-llm-from-scratch#who-this-is-for`
>
> </details>
>
> I’ll set up a separate Farsi worktree from your fork, then check how the tokenizer and training scripts handle Persian text and a custom dataset.
>
> What would you like the Farsi model to learn from? If you have a dataset, you can share a path, link, or example record.
> - Use a small Persian sample to check the pipeline first
> - My own text or documents
> - A public Persian dataset
>
> The worktree is ready on `experiment/farsi`. The repo already accepts UTF-8 text and trains a tokenizer on it, so there’s no need to change the Transformer. All 17 tokenizer and small-model tests passed. I’ll run a short check with synthetic Persian weather reports to verify the full path through generation.
</details>

**Yes! We can train a Farsi language model completely from scratch using this repository.** I've set up the worktree and successfully trained a miniature Persian model as a first experiment.

## 1. Workspace

| | |
|---|---|
| Repository | [train-llm-from-scratch](https://github.com/Milad-Rakhsha/train-llm-from-scratch) |
| Branch | `experiment/farsi` |
| Worktree | [train-llm-from-scratch-farsi](file:///home/mrakhsha/Documents/Repos/train-llm-from-scratch-farsi) |
| Python | 3.12 — isolated virtual environment |
| GPU | NVIDIA RTX 6000 Ada, 48 GB |
| Tests | 17 passed |

The original `main` branch remains untouched.

## 2. How does training in Farsi work?

The Transformer itself doesn't care which language we're using. It learns patterns between numerical tokens.

```text
Persian dataset
      ↓
Text cleaning and normalization
      ↓
Train our own Persian tokenizer (BPE)
      ↓
Convert text into token IDs
      ↓
Train Transformer from random weights
      ↓
Persian base language model
      ↓
Optional instruction fine-tuning
      ↓
Persian assistant
```

The important differences are **the dataset and tokenizer**, not the neural network architecture.

For example, I tested this sentence:

> امروز هوای شیراز بارانی است و دما به ۱۷ درجه می‌رسد.

| Tokenizer | Tokens |
|---|---:|
| Original GPT-2 tokenizer | 59 |
| Our experimental Persian tokenizer | 14 |

That's approximately **4.2× fewer tokens** for this particular example.

We'll also want to account for Persian-specific text conventions, such as `ی` versus `ي`, `ک` versus `ك`, and نیم‌فاصله.

## 3. First experiment — completed

I created 3,000 synthetic Persian weather reports and trained a model from scratch.

| Metric | Result |
|---|---:|
| Parameters | 139,648 |
| Training steps | 200 |
| Initial validation loss | 5.889 |
| Final validation loss | 0.475 |

**Input:**

> امروز هوای شیراز

**Generated output:**

> امروز هوای شیراز مه‌آلود است و دما به ۸ درجه می‌رسد. فردا آسمان صاف خواهد بود.

This confirms the entire pipeline works. This particular output also appeared in the training data, so it demonstrates pattern learning rather than general Persian proficiency.

You can run it yourself:

```bash
cd ~/Documents/Repos/train-llm-from-scratch-farsi
source .venv/bin/activate

python scripts/generate_text.py \
    --model_path models/farsi-smoke.pt \
    --input_text "امروز هوای شیراز" \
    --max_new_tokens 18 --seed 42 --device cpu
```

## 4. What should we train next?

We have several interesting possibilities:

| Dataset | What the model would learn |
|---|---|
| Persian Wikipedia | Encyclopedic writing and general knowledge |
| Persian literature | Literary language and storytelling |
| Ferdowsi, Hafez, Rumi | Classical Persian poetry |
| Persian news | Contemporary formal Persian |
| Persian conversations | Everyday informal language |
| Your own documents | Domain-specific terminology and writing |

**My recommendation:** Start with a real Persian corpus and a small model, then progressively scale toward 13M, 77M, and larger models while measuring quality and computational cost.

The worktree is ready for that.

**What dataset do you have in mind?** Are you interested in building a general-purpose Farsi LLM, something based on Persian literature, or a model specialized in a completely different subject?

> Can we try on&#x20;
>
>
>
> | Persian Wikipedia     | Encyclopedic writing and general knowledge |
> | --------------------- | ------------------------------------------ |
> | Persian literature    | Literary language and storytelling         |
> | Ferdowsi, Hafez, Rumi | Classical Persian poetry                   |
>
> ?

<details><summary>5 previous messages</summary>

> I’ll look for real Persian texts in all three categories and run a small comparison in the Farsi worktree. I’ll keep the model size and tokenizer the same so we can see what changes with the training data.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `Persian ganjoor sqlite download Ferdowsi Rumi Hafez Persian prose Kalileh Demneh Golestan ghbook datasets https github گنجور مجموعه آثار sqlite ...`
>
> Searched the web for `گنجور رومیزی مجموعه ها بارگیری gdb دانلود گنجور رومیزی اشعار xml desktop ganjoor دمنه`
>
> Searched the web for `https://github.com/ganjoor/ganjoor-data`
>
> </details>
>
> I found a Persian Wikipedia snapshot and Ganjoor’s downloadable collection. I’ll use prose passages from five works, including Saadi’s *Golestan* and *Kalila and Dimna*, and poetry from Ferdowsi’s *Shahnameh*, Hafez’s ghazals, and Rumi’s *Masnavi*. I’ll also train a fourth model on all three categories and compare them on the same held-out texts.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `https://ganjoor.net/hafez/ghazal`
>
> </details>
>
> All four models finished training. Each specialist did best on its own text type, and the mixed model had the lowest average loss across the three. I also checked that no document URL or exact document text appeared in both training and validation. The samples show distinct writing styles, but they still repeat phrases and invent facts.
</details>

Yes — **I trained four Persian language models from scratch**, including one combining all three datasets.

Everything is available in our `experiment/farsi` worktree.

## 1. Training datasets

| Dataset | Training documents | Training tokens |
|---|---:|---:|
| Persian Wikipedia | 668 | 639,001 |
| Persian literature | 699 | 602,561 |
| Classical Persian poetry | 1,238 | 639,537 |
| **Combined** | **2,605** | **1,881,099** |

I used real text from [Persian Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and [Ganjoor](https://github.com/ganjoor/desktop/releases/tag/v2.81).

**Literature:**
- گلستان سعدی
- کلیله و دمنه
- مرزبان‌نامه
- سفرنامه ناصرخسرو
- تذکرة‌الاولیاء عطار

**Poetry:**
- [شاهنامه فردوسی](https://ganjoor.net/ferdousi/shahname)
- [غزلیات حافظ](https://ganjoor.net/hafez/ghazal)
- [مثنوی معنوی مولانا](https://ganjoor.net/moulavi/masnavi)

## 2. Actual experiment results

All four models used the same architecture and training settings:

- **2.56 million parameters**
- 4 Transformer blocks
- 4,096-token custom Persian vocabulary
- 256-token context window
- 1,200 training steps
- NVIDIA RTX 6000 Ada GPU

I evaluated every model against all three held-out datasets.

| Trained on | Wikipedia ↓ | Literature ↓ | Poetry ↓ | Average ↓ |
|---|---:|---:|---:|---:|
| Wikipedia | **4.68** | 6.86 | 7.50 | 6.34 |
| Literature | 7.71 | **4.66** | 6.92 | 6.43 |
| Poetry | 8.74 | 7.68 | **4.31** | 6.91 |
| **Combined** | 4.91 | 4.85 | 4.65 | **4.81** |

Lower validation loss is better.

The interesting result is that **each specialist performs best in its own domain, but the combined model performs best overall.**

## 3. What did the poetry model generate?

I gave it this prompt:

> به نام خداوند جان و خرد

It generated:

> به گیتی چنین گفت پس شهریار  
> که با او که باشد مرا روزگار  
> زمانی به من بر تو بدرم داد  
> چنان چون ز گفتار او بد نهفت

I verified that the first two generated lines do not appear verbatim in our training corpus.

It is already picking up classical vocabulary and verse structure, although its meaning, grammar and meter are still inconsistent.

## 4. Try it yourself

```bash
cd ~/Documents/Repos/train-llm-from-scratch-farsi
source .venv/bin/activate

python scripts/generate_text.py \
    --model_path models/fa/poetry.pt \
    --input_text $'به نام خداوند جان و خرد\n' \
    --max_new_tokens 32 \
    --temperature 0.7 --top_k 40 \
    --device cpu --seed 42
```

You can switch between the four trained checkpoints:

```text
models/fa/wiki.pt
models/fa/prose.pt
models/fa/poetry.pt
models/fa/mixed.pt
```

I also added reproducible data preparation and evaluation scripts. All 29 targeted tests passed.

## 5. Where I suggest we go next

This was a small proof of concept. We have considerably more room to experiment.

| Experiment | Parameters | Training data |
|---|---:|---|
| ✅ Completed | 2.56M | Small sampled corpus |
| Phase 2 | 13M | Expanded Wikipedia and literary collections |
| Phase 3 | 77M | Larger, curated Persian corpus |
| Phase 4 | 100M–300M | Broad Persian pretraining and instruction tuning |

**I'd recommend building our own Persian base model next**, using a larger dataset and experimenting with how much Wikipedia, literature, and poetry to mix together.

We could even introduce special tokens such as `<wiki>`, `<story>`, `<hafez>`, `<ferdowsi>` and `<rumi>` to investigate whether a single model can learn to switch writing styles on demand.

> go ahed with pase 2 and phase 3

<details><summary>5 previous messages</summary>

> I’ll train both models from scratch, keeping the original tokenizer and held-out texts so the results are comparable. I’ll also check the actual parameter counts: the repo’s preset names assume a much larger vocabulary than our Persian tokenizer uses.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `https://ganjoor.net/moulavi/shams`
>
> </details>
>
> The 13M run is underway. Phase 2 has 7.18 million training tokens, and Phase 3 has 25.40 million. I verified that every Phase 2 document is included in Phase 3 and that neither training set contains any of the 287 held-out documents by URL or normalized text.
>
> Phase 2 finished. Its average held-out loss fell from 4.81 to 4.06, with improvements in all three categories. Phase 3 is training now. At its current speed, training and evaluation should take about 10 more minutes.
>
> The 77M run is past halfway. All 229 repository tests passed, and rebuilding the datasets in a separate directory reproduced the tokenizer, documents, and token IDs for all three phases. One difference to keep in mind: Wikipedia makes up 85% of Phase 3’s tokens, up from 68% in Phase 2. The final comparison will show how prose and poetry fared separately.
</details>

**Both Phase 2 and Phase 3 are complete.** We now have three Persian base models trained entirely from scratch.

## 1. Training results

| | Phase 1 | Phase 2 | Phase 3 |
|---|---:|---:|---:|
| Parameters | 2.56M | 13.08M | 76.89M |
| Training documents | 2,605 | 8,063 | 31,368 |
| Dataset tokens | 1.88M | 7.18M | 25.40M |
| Tokens processed | 4.92M | 19.66M | 49.15M |
| Training steps | 1,200 | 2,400 | 4,000 |
| Transformer blocks | 4 | 6 | 10 |

I expanded the dataset using [Persian Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and additional works from [Ganjoor](https://ganjoor.net/), including دیوان شمس، بوستان سعدی، خمسه نظامی and منطق‌الطیر.

## 2. Did the larger models improve?

Yes, across all three categories.

| Validation loss ↓ | 2.56M | 13M | 77M |
|---|---:|---:|---:|
| Wikipedia | 4.913 | 3.704 | **3.119** |
| Literature | 4.852 | 4.492 | **4.361** |
| Poetry | 4.654 | 3.994 | **3.859** |
| **Average** | **4.806** | **4.063** | **3.780** |

The 77M model achieved **21.4% lower average validation loss** than our initial mixed model. Both model size and training data increased, so this improvement cannot be attributed to size alone.

## 3. Actual generated poetry

Using the same prompt and sampling settings:

**Prompt:**
> به نام خداوند جان و خرد

**13M model:**
> ز ما را بد و نیک و بد آفرید  
> به من داد یزدان پاک و خرد  
> ز پیوند وز داد و کار خرد  
> بگوهر بدو داد و داد و بمرد

**77M model:**
> همی خواندش مرد دانا که بود  
> به ایران چنین گفت کای کردگار  
> تو آن را که در من ندارد به کار  
> به جان و به تن و جان و تن و جان

The models are learning recognizable Persian literary patterns, but repetition, grammatical errors and factual inaccuracies remain significant.

## 4. Try the models yourself

```bash
cd ~/Documents/Repos/train-llm-from-scratch-farsi
source .venv/bin/activate

python scripts/generate_text.py \
    --model_path models/fa/77m.pt \
    --input_text $'به نام خداوند جان و خرد\n' \
    --max_new_tokens 48 \
    --temperature 0.7 --top_k 40 --seed 42 --device cpu
```

Available checkpoints:

| Model | File | Size |
|---|---|---:|
| Phase 2 | `models/fa/13m.pt` | 150 MB |
| Phase 3 | `models/fa/77m.pt` | 881 MB |

All 229 repository tests passed. I also verified dataset reproducibility and training/validation separation.

## 5. My recommendation for Phase 4

**Before increasing the model size again, I'd train the 77M model on substantially more data.**

We can investigate:

- Increasing the corpus to 500M–1B tokens.
- Training a larger Persian tokenizer with 16,384 tokens.
- Balancing Wikipedia, literature and poetry more deliberately.
- Introducing author-specific tokens to control writing style.
- Eventually adding Persian instruction fine-tuning for conversational behavior.

Our 77M model peaked at just **7.97 GiB of allocated GPU memory** on your 48 GB GPU. We have considerable room for further experimentation.

> yes try these they make sesne

<details><summary>11 previous messages</summary>

> I’ll keep the 77M architecture and start Phase 4 in the same worktree. First I’ll measure how much usable Persian text we have after filtering, then set up the larger tokenizer, a balanced training mix, author controls, and a separate instruction-tuning trial. I’ll keep the Phase 3 checkpoint intact for comparison.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `Huggingface Persian open Persian corpus natural language Persian literature prose dataset cleaned Persian books Persian Wikipedia dataset Persian Persian CC Persian web news persian text hf fa Farsi ...`
>
> </details>
>
> If the original sources fall short of 500M distinct tokens, which mix would you prefer for the long run?
> - Keep Wikipedia and classical literature as the focus; repeat curated texts and report the unique and replayed counts separately
> - Add other public Persian prose, such as news and educational writing, to reach 500M with less repetition
>
> **If the original sources fall short of 500M distinct tokens, which mix would you prefer for the long run?**
>
> Keep Wikipedia and classical literature as the focus; repeat curated texts and report the unique and replayed counts separately
>
> I’ll keep the corpus to Wikipedia and classical Persian writing. I’ll count source tokens before replay separately from the 500M-token training budget, and measure the effect of each author tag on held-out poems rather than relying on a few generated lines.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `PersianQA GitHub Persian QA Farsi Wikipedia questions dataset license PersianQA train test SQuAD authors questions Persian free`
>
> </details>
>
> Context compaction
>
> Source: automatic
> Status: completed
>
> Phase 4 is training on the GPU. The 512M-token run contains 121.93M first-pass text tokens from deduplicated documents, 386.97M replayed text tokens, and 3.10M control and separator tokens. The new tokenizer used 16% fewer tokens on the same 287 held-out documents. I’ll use the first checkpoint to test author controls and Persian question answering while training continues.
>
> The first checkpoint is still behind Phase 3 on all three text categories. The correct poet tag scored best on 46 of 137 held-out poems, about what you’d expect by chance. The separate question-answering trial improved from 0 to 38 exact matches out of 512, so it’s learning the task but isn’t reliable yet. I’ll queue the same checks for the final model.
>
> I found a training-order problem: two shuffles used the same seed and canceled each other out. The first checkpoint had seen only Wikipedia, so it wasn’t a valid test of the poet tags. I stopped that run and will restart from the original Phase 4 initialization after verifying the batches contain all six sources. The corpus counts are unchanged.
>
> The corrected run has processed 10.24M tokens. I verified that every 1,000-step segment of the planned run includes all six sources. On the new checkpoint, the correct poet tag scored best on **130 of 137** held-out poem openings: 23/23 for Ferdowsi, 42/49 for Hafez, and 65/65 for Rumi. That shows the model uses the tags, though it doesn’t establish the quality of generated poetry.
</details>

**Phase 4 is running on your GPU.** I've preserved the Phase 3 model and continued development in the [Farsi worktree](~/Documents/Repos/train-llm-from-scratch-farsi).

### Training dataset

As requested, I've kept the focus on [Persian Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and [classical Persian literature](https://github.com/ganjoor/ganjoor-data).

| Source | First-pass tokens | Replayed tokens |
|---|---:|---:|
| Wikipedia | 109.80M | 236.49M |
| Literary prose | 1.94M | 38.82M |
| Poetry | 10.20M | 111.66M |
| **Total** | **121.93M** | **386.97M** |

Including control and separator tokens, the training budget is **512 million tokens** across 211,070 deduplicated documents.

### Early results

- **Tokenizer:** Expanded from 4,096 to 16,384 tokens, using 16% fewer tokens for the same Persian text.
- **Model:** 86.3M parameters, retaining the previous transformer architecture.
- **Author controls:** The correct author tag scored best on 130 of 137 held-out poem openings.
- **Instruction tuning:** A separate [PQuAD](https://github.com/AUT-NLP/PQuAD) pilot improved exact answers from 0 to 33 out of 512. Still experimental.

### Generated poetry

Using the same prompt, **«به نام»**, with different author controls:

**Ferdowsi**
> به نام و به کام شاه شاه  
> به تاج و به تاج و کلاه و کلاه  
> ز درگاه او شد دلش شاد شد

**Hafez**
> به نام و به نام تو در دل نگر  
> ز روی تو سوی من شد از دل نگر

**Rumi**
> به نام و ننگ است  
> بیا که هر روز از روی تو  
> هزار بار از دل و جان سپاری

The stylistic differences are emerging, although repetition and coherence still need improvement.

### Training status

- GPU training continues in the background.
- Latest reported step: 1,500 / 50,000.
- Final evaluation and instruction tuning are queued automatically.
- All 241 tests passed.

The early checkpoint still trails Phase 3 on general text prediction. We'll know whether the larger training run improves that once it finishes.

You can monitor progress with:

```bash
cd ~/Documents/Repos/train-llm-from-scratch-farsi
tail -f logs/fa/phase4-train.log
```

> okay now let's summarize what you have done so far. Can you create an html and walk me through the steps ?

I've created an interactive HTML walkthrough covering the entire experiment so far.

**[Open the Persian LLM walkthrough]( /home/mrakhsha/Documents/design-docs/persian-llm-walkthrough.html)**

It walks you through eight steps:

1. **Data preparation** — collecting and cleaning Persian Wikipedia, literature and poetry.
2. **Tokenization** — interactive examples showing how Persian text becomes numbers.
3. **Model training** — comparing the 2.56M, 13M and 77M models.
4. **Data balancing** — understanding the 512M-token training budget and replay.
5. **Evaluation** — training curves and cross-model comparisons.
6. **Author controls** — comparing Ferdowsi, Hafez and Rumi.
7. **Instruction tuning** — teaching the model to answer questions.
8. **Hands-on experimentation** — copyable commands to try the models yourself.

### An encouraging new result

At step 8,000, Phase 4 surpassed Phase 3 on **all three held-out text categories**. It also correctly distinguished the poet in 132 of 137 samples (96.4%).

Training continues in the background.

The HTML is self-contained, mobile-friendly, and includes a **Print / Save PDF** option.

> how do I see this hmtl locally on a different machine ? forward ssh port

I've started a web server on the remote machine serving just the HTML walkthrough.

**1. On your other machine**, run:

```bash
ssh -N -L 8765:127.0.0.1:8765 mrakhsha@62df0fc-lcedt
```

Replace the hostname with your usual SSH alias or IP address if necessary.

**2. Open your local browser:**

[http://localhost:8765](http://localhost:8765)

**3.** Keep the SSH terminal open while viewing. Press `Ctrl+C` to disconnect.

The server is verified running, accessible through localhost only, and will automatically shut down after four hours.

> okay what is the next step to improve what we have?

I would focus on **training quality rather than increasing the model size** next.

I just evaluated the 18,000-step checkpoint, and we're starting to see signs of overfitting.

## 1. Where we are now

Scores on the same 287 held-out documents (lower is better):

| Dataset | Phase 3 | Phase 4 — 8K steps | Phase 4 — 18K steps |
|---|---:|---:|---:|
| Wikipedia | 0.883 | 0.834 | **0.812** |
| Literature | 1.157 | **1.115** | 1.186 |
| Poetry | 1.085 | **1.010** | 1.034 |

The model is improving on Wikipedia but getting worse at predicting unseen literature and poetry.

Meanwhile, author identification has improved to **134 out of 137 poems (97.8%)**.

## 2. Why this might be happening

Our smaller literary datasets are being repeated much more frequently.

| Dataset | Average exposures so far | Planned exposures |
|---|---:|---:|
| Wikipedia | 1.14× | 3.15× |
| Classical prose | 7.57× | 21.06× |
| Poetry | 4.30× | 11.95× |

This makes excessive replay a strong candidate for the problem, although we should verify that with a controlled experiment.

## 3. Proposed roadmap

| Phase | Experiment | Goal |
|---|---|---|
| **5** | Improve data sampling and checkpoint selection | Reduce overfitting |
| **6** | Expand unique Persian literature | Improve vocabulary and generalization |
| **7** | Increase context from 256 to 1,024 tokens | Experiment with longer stories and poems |
| **8** | Persian instruction fine-tuning | Improve question answering and conversation |
| **9** | Scale to 150–300M parameters | Test whether additional capacity improves quality |
| **10** | Interactive local web interface | Chat with the model and select writing styles |

## 4. What I recommend doing immediately

For **Phase 5**, I would:

- Keep the current 86M-parameter architecture and tokenizer.
- Sample each source without replacement before repeating it.
- Experiment with limiting literary replay.
- Automatically preserve the best-performing checkpoints, not just the latest two.
- Introduce early stopping based on held-out performance.
- Evaluate generated Persian for repetition, memorization, coherence and poetic quality.
- Extend our HTML walkthrough with side-by-side model comparisons.

One important limitation: the current checkpoint rotation has already removed the 8,000-step weights, although we retained its evaluation results.

**My recommendation is to make Phase 5 a controlled experiment in generalization.** We want a model that can compose new Persian literature, not simply remember the literature it has read.

The current training run is still running. I haven't interrupted it.

> We need to expand our data from literature but we might not have that much&#x20;
> We might be able to use a mixture of data as follows. There migth be books that include poems or prose with interpretation and modern description of their meaning. This might be a good SFT data for us, can you search the web and gather as many of these sources as possible

<details><summary>4 previous messages</summary>

> I’ll search in Persian and English for sources that pair an original passage with a modern explanation. I’ll separate human commentary from AI-generated summaries, check what’s downloadable and what reuse terms are stated, and collect the links in a searchable catalog.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `Persian poetry interpretation explanation dataset GANJOOR poem meaning modern Persian SFT Huggingface GitHub ...`
>
> Searched the web for `site:huggingface.co/datasets Persian poetry interpretation paraphrase meaning Hafez poetry SFT literary`
>
> Searched the web for `Persian classical to modern poetry paraphrase Persian poetry explanation dataset GitHub parallel corpus Persian simplification`
>
> Searched the web for `site:github.com ganjoor-data meaning couplets paraphrase human Persian`
>
> Searched the web for `شرح بیت به بیت غزلیات حافظ معنی ساده سایت کل غزل حافظ گنجور شرح جلالی`
>
> Searched the web for `سایت شرح مثنوی معنوی به زبان ساده کریم زمانی معنی بیت به بیت شرح متن`
>
> Searched the web for `شاهنامه فردوسی متن همراه با معنی بیت به بیت بازنویسی به نثر روان سایت شاهنامه خوانی`
>
> Searched the web for `شرح گلستان سعدی متن حکایت معنی به زبان ساده امروزی متن و معنی همراه سایت`
>
> Searched the web for `"شرح" "حافظ" "غزل" معنی ابیات -site:ganjoor.net -site:ivajeh.ir -فال`
>
> Searched the web for `"مثنوی" "شرح" نی نامه بیت به بیت زبدةالاسرار -site:ganjoor.net سایت شرح و تفسیر مولانا`
>
> Searched the web for `"شرح" "غزل" سعدی گنجور سایت معنی غزل سعدی بیت به بیت -site:ganjoor.net`
>
> Searched the web for `"معنی" "بوستان سعدی" شرح و تفسیر حکایت سایت معنی لغات بیت به بیت -site:ganjoor.net`
>
> Searched the web for `"شرح" رباعیات خیام معنی تفسیر رباعی سایت به زبان ساده -site:ganjoor.net`
>
> Searched the web for `شرح شاهنامه فردوسی بیت به بیت به نثر شاهنامه منثور مصطفی جیحونی خالقی مطلق کتاب خرید شرح بیت به بیت کزازی`
>
> Searched the web for `شاهنامه به نثر روان کتاب بازنویسی کیومرث احمدی منصور رستگار فریدون جنیدی دبیرسیاقی شاهنامه به نثر`
>
> Searched the web for `شرح مثنوی معنوی کتاب شرح مثنوی استاد فروزانفر شهیدی استعلامی زمانی نشر شرح ابیات`
>
> Searched the web for `کتاب شرح غزل های حافظ حافظ نامه خرمشاهی شرح غزل حافظ خطیب رهبر نشر معرفی کتاب`
>
> Searched the web for `site:iranketab.ir شرح گلستان سعدی تصحیح شرح خزائلی شرح بوستان سعدی یوسفی خطیب رهبر`
>
> Searched the web for `site:iranketab.ir شرح غزلیات شمس کریم زمانی شرح غزل مولانا تفسیر`
>
> Searched the web for `site:taaghche.com "شرح" "غزل" حافظ "تفسیر" معنی غزل های حافظ شیرازی`
>
> Searched the web for `site:taaghche.com "شرح" "غزلیات شمس" مولانا منتخب معنی واژگان`
>
> Searched the web for `site:taaghche.com "شرح" گلستان سعدی معنی و توضیح حکایات گلستان به زبان امروز`
>
> Searched the web for `site:taaghche.com "شرح" "بوستان سعدی" معنی ابیات نثر امروزی`
>
> Searched the web for `site:taaghche.com "کلیله و دمنه" متن و شرح بازنویسی زبان ساده امروزی`
>
> Searched the web for `site:taaghche.com "تاریخ بیهقی" "شرح" بازنویسی زبان امروز شرح واژگان`
>
> Searched the web for `"Persian poetry" "interpretation" "dataset" poem meaning dataset classical Persian explanation literary benchmark`
>
> Searched the web for `"Persian" "poetry" "paraphrase" classical Persian literature Persian paraphrasing dataset بیت به نثر arxiv NLP","`
>
> Searched the web for `"Persian" Classical "Modern Persian" parallel corpus historical text simplification Persian prose rewriting dataset NLP Persian`
>
> Searched the web for `site:github.com "Persian" poetry explanation meanings Hafez interpretation tafsir fal github JSON`
>
> Searched the web for `site:github.com حافظ فال معنی تفسیر json غزل تعبیر مجموعه داده`
>
> Searched the web for `site:github.com شاهنامه معنی بیت به بیت تفسیر اشعار شرح معنی غزلیات فارسی آرایه`
>
> Searched the web for `site:setare.com "معنی" حکایت فارسی بازگردانی به نثر ساده گلستان سعدی قابوس نامه مرزبان نامه منطق الطیر`
>
> Searched the web for `شرح حکایت زبان فارسی ساده گلستان سعدی معنی کلمات مقصود معنی ضرب المثل فارسی سایت گام به گام -site:ganjoor.net -site:setare.com`
>
> Searched the web for `site:fa.wikisource.org "توضیح" بعضی ابیات کلیات سعدی "توضیحات" شرح لغات`
>
> Searched the web for `site:ganjoor.net "برگردان" یا شرح "نثر" شاهنامه خلاصه هوش مصنوعی گنجور تفسیر فردوسی`
>
> Searched the web for `site:shahnameh.eu شرح شاهنامه بیت معنی OR site:ferdowsi.ir`
>
> Searched the web for `site:didarejan.com شرح معنی حافظ مثنوی گلستان بازگردانی`
>
> Searched the web for `site:shahnameh.com OR site:ferdowsi.org OR site:shahnamehpajohan.ir "شرح" بیت معنی واژگان شاهنامه`
>
> Searched the web for `site:taaghche.com "به زبان ساده" "مثنوی" شرح بیت بازنویسی مثنوی مولانا`
>
> Searched the web for `site:taaghche.com "شرح" "غزلیات سعدی" بیت معنی تفسیر غزل`
>
> Searched the web for `site:taaghche.com "شرح" "رباعیات خیام" تفسیر معنی رباعیات`
>
> Searched the web for `site:taaghche.com "شرح" "منطق الطیر" عطار شرح واژگان هدهد`
>
> Searched the web for `site:taaghche.com "شرح" "هفت پیکر" نظامی معنی مخزن الاسرار شرح ابیات`
>
> Searched the web for `site:taaghche.com "شرح" "خسرو و شیرین" لیلی و مجنون شرح معنی بیت به بیت بازنویسی`
>
> Searched the web for `site:taaghche.com "شرح" "دیوان" قصاید خاقانی ناصرخسرو شرح واژه ابیات`
>
> Searched the web for `site:taaghche.com "شاهنامه" "نامه باستان" شاهنامه فردوسی گزارش ویرایش کزازی`
>
> Searched the web for `site:taaghche.com "شرح" "رستم و سهراب" شرح داستان شاهنامه معنی لغات گزیده`
>
> Searched the web for `site:taaghche.com "بازنویسی" "مرزبان نامه" نثر ساده زبان امروز حکایت`
>
> Searched the web for `site:taaghche.com "بازنویسی" "قابوس نامه" آسان به زبان امروز و شرح`
>
> Searched the web for `site:taaghche.com "بازنویسی" "تذکره الاولیا" نثر ساده امروزی حکایت عطار`
>
> Searched the web for `site:taaghche.com "بازنویسی" "تاریخ بیهقی" به زبان ساده داستان حسنک وزیر`
>
> Searched the web for `site:taaghche.com شرح "فیه ما فیه" مولانا نثر شرح لغات گزیده`
>
> </details>
>
> I found and downloaded a structured collection that separates contributor annotations from generated explanations. It has 24,187 Persian entries in the contributor-meaning field, but only 660 are prose. Some entries are corrections or vocabulary notes rather than paraphrases. I’ll keep those distinctions in the inventory and focus the remaining search on prose and edited commentaries.
>
> <details><summary>Searched the web</summary>
>
> Searched the web for `"معنی" "حسنک وزیر" متن و معنی درس تاریخ بیهقی به زبان ساده لغات عبارت به عبارت`
>
> Searched the web for `"معنی" "قابوس نامه" درس متن همراه با معنی "گنج حکمت" بازگردانی -site:setare.com`
>
> Searched the web for `معنی متن به نثر روان فارسی "مرزبان نامه" معنی حکایت نثر ساده معنی کلمات و آرایه`
>
> Searched the web for `"معنی" عبارت به عبارت "کلیله و دمنه" شیر و گاو بازگردانی فارسی شرح متن`
>
> Searched the web for `"معنی" "تذکرة الاولیا" فارسی بایزید درس معنی به نثر شرح عبارات حکایت`
>
> Searched the web for `معنی درس گلستان سعدی فارسی دوازدهم شکر نعمت معنی متن قلمرو زبانی بازگردانی معنی متن به زبان ساده`
>
> Searched the web for `site:jafarisaeed.ir فارسی درس "تاریخ بیهقی" برگردان قاضی بست معنی`
>
> Searched the web for `site:jafarisaeed.ir "بازگردانی" گلستان شکر نعمت درس آداب سفر گنج حکمت`
>
> Searched the web for `site:jafarisaeed.ir "بازگردانی" "کلیله" پیام «گنج حکمت»`
>
> Searched the web for `site:setare.com معنی حکایت فارسی قابوس نامه گلستان گنج حکمت فارسی نهم کلیله "به زبان ساده"`
>
> Searched the web for `site:hamyar.in "معنی" فارسی شکر نعمت گنج حکمت "بازگردانی" به نثر ساده`
>
> Searched the web for `site:virgool.io شرح غزل حافظ بیت به بیت بازگردانی`
>
> Searched the web for `site:didarejan.com "شرح" مثنوی منطق الطیر`
>
> Searched the web for `https://huggingface.co/datasets/armanj/ganjoor-commentary`
>
> Searched the web for `https://github.com/ganjoor/ganjoor-data/blob/main/README.md`
>
> Searched the web for `https://iranlore.com/fa/`
>
> Searched the web for `https://fa.wikisource.org/wiki/%DA%A9%D9%84%DB%8C%D8%A7%D8%AA_%D8%B3%D8%B9%D8%AF%DB%8C/%D8%A8%D9%88%D8%B3%D8%AA%D8%A7%D9%86/%D8%AA%D9%88%D8%B6%DB%8C%D8%AD_%D8%A8%D8%B9%D8%B6%DB%8C_%D8%A7%D8%A8%DB%8C%D8%A7%D8%AA`
>
> Searched the web for `https://yebeyt.com/saadi/divan/ghazals/sh207`
>
> Searched the web for `https://divanekhial.com/poet/khayyam/robaee/robaee-21`
>
> Searched the web for `https://taaghche.com/book/230751/%DA%A9%D9%84%DB%8C%D9%84%D9%87-%D9%88-%D8%AF%D9%85%D9%86%D9%87`
>
> Searched the web for `site:ganjoor.net/about منابع شرح معنی بیت هوش مصنوعی گنجور کاربر گنجور`
>
> Searched the web for `site:yebeyt.com "معنی" "سعدی" "گلستان" نثر معنی`
>
> Searched the web for `site:yebeyt.com "معنی" شاهنامه فردوسی مولوی غزل حافظ معنی بیت به بیت`
>
> Searched the web for `site:taaghche.com "شرح" "گلشن راز" شبستری معنی`
>
> Searched the web for `site:taaghche.com "شرح" سنایی "حدیقه" گزیده واژه ها ابیات`
>
> Searched the web for `site:taaghche.com "شرح" "اشعار" بیدل دهلوی غزلیات شرح تفسیر اشعار`
>
> Searched the web for `site:taaghche.com "شرح" "غزلیات" صائب تبریزی شرح و معنی غزلیات`
>
> Searched the web for `site:taaghche.com "شرح" "اشعار" عطار غزلیات عطار "غزل" شرح بیت`
>
> Searched the web for `site:taaghche.com "شرح" "شرح شوق" حافظ جلد اول تفسیر`
>
> Searched the web for `"تفسیر" "مثنوی" دفتر اول سایت "شرح" نی نامه آنلاین سایت دیدارجان و نردبان و شرح کریم زمانی -site:taaghche.com -site:ganjoor.net -site:telegram.me -site:t.me`
>
> Searched the web for `site:shamsrumi.com شرح مثنوی شریف تفسیر نی نامه فروزانفر`
>
> Searched the web for `site:rumisite.com "شرح" نی نامه تفسیر مثنوی دفتر اول`
>
> Searched the web for `"بیت به بیت" معنی شاهنامه فردوسی به زبان امروزی "معنی" سایت -site:ganjoor.net -site:ivajeh.ir -site:parsiandej.ir`
>
> Searched the web for `site:masnavi.net شرح مثنوی فارسی تفسیر معنوی مولوی داستان`
>
> Searched the web for `"شرح" غزل حافظ حافظ خوانی حافظ نامه معنی غزل وب سایت -site:ganjoor.net -site:tahlilak.com -site:taaghche.com`
>
> Searched the web for `"آموزش" "برگردان" متن فارسی گنج حکمت درس فارسی غزل تفسیر "سعدی" -site:ganjoor.net -site:taaghche.com`
>
> Searched the web for `site:yebeyt.com شاهنامه فردوسی "معنی بیت به بیت" رستم`
>
> Searched the web for `site:atlasdate.ir "به زبان امروز" معنی شاهنامه مولوی سعدی مرزبان نامه`
>
> Searched the web for `site:atlasdate.ir "به زبان امروز" کلیله و دمنه تذکره الاولیا`
>
> Searched the web for `site:ketabrah.ir "شرح" "داستان" شاهنامه فردوسی معنی بیت برگردان به فارسی امروز`
>
> Searched the web for `site:ganjoor.net/prosody "معنی" یا site:ganjoor.net/saadi/golestan "معنی" خلاصه`
>
> Searched the web for `site:ganjoor.net "منبع" "شرح غزل‌های سعدی" معنی بیت مفسر`
>
> Searched the web for `site:ketabrah.ir شرح مثنوی به نثر ساده تفسیر مثنوی مولوی به زبان امروز`
>
> Searched the web for `site:taaghche.com "تفسیر" "شرح" "مثنوی" بیت به بیت شرح ساده مثنوی نی نامه معنی مولوی دفتر اول`
>
> Searched the web for `site:taaghche.com "به نثر" "شاهنامه" بازنویسی شاهنامه فردوسی به زبان امروزی جلد نثر نو`
>
> Searched the web for `site:taaghche.com "نثر" "مثنوی" مثنوی به نثر زبان امروز شرح دفتر اول حقایق`
>
> Searched the web for `site:taaghche.com "گلستان" "به زبان" بازنویسی قصه های شیرین ایرانی گلستان امروزی داستان های سعدی`
>
> Searched the web for `site:taaghche.com "گزیده" "تاریخ بیهقی" همراه با شرح و تفسیر متن توضیحات لغات`
>
> Searched the web for `site:taaghche.com "بازنویسی" "بوستان" سعدی قصه‌های شیرین حکایات سعدی`
>
> Searched the web for `site:taaghche.com "شرح" "قابوس نامه" شرح دشواری ها گزیده توضیح لغات`
>
> Searched the web for `site:taaghche.com "داستان" "هزار و یک شب" بازنویسی زبان امروزی`
>
> Searched the web for `site:taaghche.com "شرح" "کلیله و دمنه" شرح مشکلات متن "لغات"`
>
> Searched the web for `"شرح غزلهای حافظ" هروی معرفی دوره چهار جلد کتاب ابیات معنی خرید`
>
> Searched the web for `"درس حافظ" استعلامی "شرح" غزل حافظ کتاب معنی ناشر`
>
> Searched the web for `"شرح غزل های سعدی" فرح نیازکار نشر انتشارات معنی غزل چاپ کتاب`
>
> Searched the web for `"مثنوی" "شرح" محمد استعلامی ۷ جلد متن همراه توضیحات کتاب خرید`
>
> Searched the web for `"شرح سودی" "حافظ" ترجمه شرح ابیات خرید کتاب معرفی`
>
> Searched the web for `"شرح" "مثنوی" جعفر شهیدی شرح مثنوی شریف ادامه فروزانفر نشر کتاب`
>
> Searched the web for `شرح غزلیات دیوان شمس شفیعی کدکنی گزیده توضیح غزلیات شمـس شرح ابیات کتاب`
>
> Searched the web for `"شرح" "بوستان سعدی" خزائلی معنی ابیات نشر کتاب خرید`
>
> Searched the web for `"شرح" "گلستان سعدی" خزائلی شرح لغات و معنی کتاب خرید نشر`
>
> Searched the web for `site:ganj.org "شرح" مولوی معنی ابیات`
>
> Searched the web for `"مثنوی" "به زبان ساده" "دفتر اول" درس معنی بیت به بیت شرح داستان پادشاه و کنیزک مولوی -site:ganjoor.net`
>
> Searched the web for `site:tahlilak.com "شرح" "مثنوی" حکایت طوطی و بازرگان پادشاه و کنیزک`
>
> Searched the web for `site:tahlilak.com "معنی" "خیام" رباعی تفسیر`
>
> Searched the web for `site:divanekhial.com فردوسی شاهنامه معنی و تفسیر بیت به بیت خرد شرح`
>
> Searched the web for `site:tahlilak.com "شرح" سعدی "غزل" معنی و تفسیر`
>
> Searched the web for `site:ganjoor.net "معنی" منبع "غزل‌های سعدی" "نیازکار" سعدی فرح شرح غزل های سعدی`
>
> Searched the web for `site:divanekhial.com مولانا "مثنوی" شرح تفسیر غزل دیوان شمس`
>
> Searched the web for `site:divanekhial.com غزلیات حافظ معنی شرح تحلیل تفسیر غزل ۱`
>
> Searched the web for `site:taaghche.com "سفرنامه ناصرخسرو" به زبان ساده بازنویسی قصه‌های شیرین`
>
> Searched the web for `site:taaghche.com "سیاست نامه" بازنویسی قصه‌ ساده نثر نظام الملک`
>
> Searched the web for `site:taaghche.com "چهار مقاله" بازنویسی ساده نظامی عروضی شرح لغات`
>
> Searched the web for `site:taaghche.com "جوامع الحکایات" بازنویسی حکایات نثر امروز`
>
> Searched the web for `site:taaghche.com "هفت پیکر" بازنویسی زبان ساده به نثر امروز انتخاب قصه`
>
> Searched the web for `site:taaghche.com "مثنوی" "قصه" گزیده الهی نامه عطار بازنویسی ساده فارسی`
>
> Searched the web for `site:taaghche.com "کشکول" شیخ بهایی قصه های خوب بازنویسی`
>
> Searched the web for `site:taaghche.com "لیلی و مجنون" به نثر بازنویسی زبان ساده داستان منظومه نظامی`
>
> Searched the web for `site:taaghche.com "مرصاد العباد" شرح لغات گزیده شرح ساده`
>
> Searched the web for `site:taaghche.com "نظم و نثر" "شاهنامه" همراه ابیات و بازنویسی رستم زال شاهنامه`
>
> Searched the web for `site:taaghche.com "به نظم و نثر فارسی" اسکندرنامه یا "خسرو و شیرین" نظم و نثر فارسی`
>
> Searched the web for `"به نظم و نثر فارسی" نظامی "خسرو و شیرین" کتاب مخزن الاسرار به نظم و نثر فارسی -site:goodreads.com`
>
> Searched the web for `site:taaghche.com "همراه با" "به نثر" "منطق الطیر" بازگردانی نثر عطار شعر ابیات`
>
> Searched the web for `site:taaghche.com "به نثر روان" "همراه" "مولانا" مثنوی شرح نثر رباعی`
>
> Searched the web for `site:taaghche.com "به نثر" ویس و رامین گرگانی بازنویسی فارسی`
>
> Searched the web for `site:taaghche.com "بازنویسی" "سمک عیار" قصه های شیرین ایرانی زبان امروزی`
>
> Searched the web for `https://huggingface.co/datasets/armanj/ganjoor-commentary/blob/main/README.md`
>
> </details>
</details>

This is a promising direction. Instead of teaching the model to **repeat Persian literature**, we can teach it to **explain, interpret and rewrite it in contemporary Persian**.

I searched Persian and English sources and assembled a searchable catalog.

## 1. Research catalog

**[Open the interactive catalog through your existing SSH tunnel](http://localhost:8765/sources.html)**

[HTML file](./persian-literature-sources.html) · [Sources CSV](./persian-literature-sources.csv) · [Ganjoor collections CSV](./persian-literature-collections.csv)

| Source type | Found |
|---|---:|
| Books and annotated editions | 66 |
| Online literary resources | 23 |
| Educational resources | 14 |
| Structured datasets | 6 |
| Audio commentary collections | 2 |
| **Total** | **111** |

The catalog supports searching in Persian and English, filtering by author and content type, and exporting selected sources.

## 2. The most valuable discovery

I found and downloaded [Ganjoor Commentary](https://huggingface.co/datasets/armanj/ganjoor-commentary), which closely matches your idea.

It contains original literary passages alongside contemporary Persian explanations.

| Persian-language data | Available |
|---|---:|
| Contributor-labeled verse explanations | 23,527 |
| Contributor-labeled prose explanations | 660 |
| Contributor-labeled document summaries | 1,141 |
| AI-generated verse explanations | 1,527,291 |
| AI-generated prose explanations | 78,809 |

The human and AI fields are separate, allowing us to evaluate and filter them independently.

After automatic filtering for validation overlap, repeated inputs, length and other issues, **23,302 contributor-labeled examples remain for manual review**.

### Breakdown by major author

| Author | Review candidates |
|---|---:|
| سعدی — Saadi | 5,921 |
| نظامی — Nezami | 4,369 |
| فردوسی — Ferdowsi | 4,068 |
| مولانا — Rumi | 2,865 |
| حافظ — Hafez | 1,623 |

## 3. Particularly valuable books

These are among the most relevant publishing leads I found:

| Book | Potential training task |
|---|---|
| [شرح جامع مثنوی معنوی — کریم زمانی](https://daanesh.com/شرح-جامع-مثنوي-معنوي-استاد-کریم-زمانی/) | Mystical concepts and verse interpretation |
| [شرح کامل ابیات دیوان حافظ](https://taaghche.com/book/س) | Couplet-by-couplet explanation |
| [گزارش شاهنامه — خالقی مطلق](https://taaghche.com/book/241194/گزارش-شاهنامه-بخش-یکم،-بهره-یکم) | Vocabulary and historical interpretation |
| [رستم و سهراب](https://taaghche.com/book/108680/رستم-و-سهراب) | Original verse interleaved with narrative explanation |
| [کلیله و دمنه با معنی شیوای فارسی](https://taaghche.com/book/230751/کلیله-و-دمنه) | Classical prose modernization |
| [لیلی و مجنون به نثر روان](https://taaghche.com/book/337252/لیلی-و-مجنون-به-نثر-روان) | Poetry-to-prose conversion |
| [۵۲ حکایت گلستان سعدی](https://setare.com/fa/news/253754/) | Simplified storytelling |

These are acquisition leads, not downloaded books. We need to establish permission to use modern commentaries for training. The structured [Ganjoor data repository](https://github.com/ganjoor/ganjoor-data) also has noncommercial and attribution conditions that require review.

## 4. What our SFT data could look like

Here are illustrative examples of the tasks we could teach.

**Task A — Explain poetry**

> **User:** معنی این بیت را به فارسی امروز توضیح بده.
>
> توانا بود هر که دانا بود  
> ز دانش دل پیر برنا بود
>
> **Assistant:** هر کسی که دانش و آگاهی بیشتری داشته باشد، توانایی بیشتری نیز خواهد داشت. دانش حتی می‌تواند به انسان سالخورده نیروی جوانی ببخشد.

**Task B — Modernize classical prose**

> **User:** عبارت زیر را به فارسی امروزی بازنویسی کن.
>
> منت خدای را عزوجل که طاعتش موجب قربت است.
>
> **Assistant:** سپاس خدای بزرگ را که اطاعت از او باعث نزدیکی انسان به او می‌شود.

**Task C — Interpret literary concepts**

> **User:** منظور حافظ از پیر مغان چیست؟
>
> **Assistant:** پیر مغان در بسیاری از غزل‌های حافظ نمادی از راهنمای معنوی، خرد و آزاداندیشی است.

## 5. My recommendation for Phase 5

I would build a dedicated **Persian Literary Instruction Dataset**:

| Training task | Initial target |
|---|---:|
| Poetry explanation | 12,000 |
| Classical prose modernization | 3,000 |
| Vocabulary and literary devices | 4,000 |
| Story summarization | 2,000 |
| Literary question answering | 3,000 |
| **Total target** | **24,000** |

These are proposed targets, not verified available quantities. Prose in particular needs further sourcing.

I would start with reviewed human explanations, then experiment with carefully filtered synthetic explanations as a separate comparison.

**I would not increase the model size yet.** This experiment could tell us whether our existing 86M-parameter model can move beyond text completion toward meaningful literary assistance.

The datasets and review index are saved locally. No new training has been started.

---

# Progress update — 200M base model and two SFT assistants (December 26)

This section records the completed Phase-4 training at the 200M scale, the two
supervised fine-tunes built on it, the operational lessons learned, and exact
reproduction commands for every final checkpoint.

## 1. What was trained

### 1.1 The base model — `models/fa/phase4/base.pt`

A **207,653,888-parameter** modern-architecture model (RoPE, RMSNorm, SwiGLU,
GQA, tied embeddings) trained on the Persian phase-4 corpus.

| Setting | Value |
|---|---|
| n_embed / n_head / n_blocks | 1024 / 16 / 16 |
| ffn_hidden (SwiGLU) | 2688 |
| Vocabulary | 4,096 (shared phase-1..3 BPE, `data/fa/tokenizer.json`; EOT is token 4095) |
| Context | 256 |
| Steps | 50,000 (batch 40, bf16 AMP, seed 42) |
| LR | 1.5e-4, 10x decay to 1.5e-5 at step 40,000 |
| Data | `data/fa/phase4/train.h5` — 59.9M tokens, ~8.5 passes (512M tokens consumed) |
| Hardware | one RTX 5080 16 GB, ~9 h wall clock, ~31k tokens/s |

Note on the phase-4 data as used: `data/fa/phase4/train.h5` was built by
`scripts/prepare_farsi_data.py --phase 4` — a 120M-character Wikipedia budget
plus **every** Ganjoor work (all verse positions), packed with the **shared
4,096-token BPE** (its embedded tokenizer spec contains only `` — no
style-control tokens). It is *not* the 16,384-vocabulary + control-token
variant that `scripts/prepare_farsi4.py pack` produces; that variant was
never used for this model. Sources and licenses are in `FARSI-DATA.md`.

**Loss curve** (full history stored inside the checkpoint under `losses`;
exports in `logs/fa/phase4_losses.json`, plots `phase4_loss_curve.png`,
`phase4_loss_curve_zoom.png`, log-scale `phase4_loss_curve_log.png`):

| Step | Train loss (2048-step avg) |
|---:|---:|
| 0 | 8.54 |
| 10,000 | 2.93 |
| 30,000 | 2.27 |
| 40,000 (LR decay) | 2.26 |
| 48,834 | **1.506 (minimum)** |
| 49,999 | 1.514 |

Final `train_loss` 1.42; `dev_loss` 3.91 on `data/fa/mixed/val.h5` (different
mixture and no control tokens, so inflated relative to train — it is a domain
confound, not a pure overfitting signal). The run was interrupted once at ~82%
(step 41,000) and resumed with `--resume latest` (checkpoints every 1,000 steps,
keep last 2); the trainer skips consumed batches on resume.

The tail is flat at noise level (last pass-equivalent gained ~0.01 nats), and
with ~8.5 passes the 60M-token corpus is exhausted: **more epochs of phase-4
data are not worth it.** The identified levers, in order of value, are (a)
fresh data — the 2.46B-token `data/fa/phase5/train.h5`, built by
`scripts/prepare_phase5_data.py` from **PersianML/persian-text-corpus** (MIT
license, shards 0–6, ~96% pass the quality filter) already deduped and mixed
with Ganjoor classical text (details in `FARSI-DATA.md` §4b), and (b) the 256 → 1024 context upgrade
from the phase-7 roadmap. A 100k-step phase-5 continuation plus a 12k-step
context anneal is estimated at ~13–15 GPU-hours on the same 5080.

### 1.2 The passage-QA model — `models/fa/phase4/qa.pt`

`scripts/sft_farsi4.py` fine-tunes the base on PQuAD (AUT-NLP,
`data/raw/fa/pquad/Dataset/`) in the `متن: …\nپرسش: …` chat format, answer span
+ EOT supervised. Only **16,502 of ~57k training questions fit the 256-token
window** (long passages are skipped by the packer) — the window, not the data,
limits QA SFT.

| Run | Examples × epochs | Result |
|---|---|---|
| `qa_8k_1ep.pt` | 8,192 × 1 (512 steps, ~70 s) | answer NLL 4.949 → **0.944**; greedy exact **35/512** |
| `qa.pt` (final) | 16,502 × 3 (3,094 steps, ~10 min) | dev_loss 0.96 → **~0.79**, plateaued by step ~1,000 (later epochs memorize: train loss 0.12) |

Generation: `python scripts/generate_farsi4.py models/fa/phase4/qa.pt "QUESTION" --context "PASSAGE"`
(greedy, `top_k=1` in QA mode; single short span out by design — PQuAD is extractive).

### 1.3 The literary assistant — `models/fa/phase4/poem.pt`

`scripts/sft_poem_farsi.py` fine-tunes the base on the pre-packed literary
instruction set `data/fa/poem_sft/{train,dev}.h5` (441,639 / 9,013 rows of
256 tokens; standard `### User:` / `### Assistant:` chat template; loss mask
on assistant content + terminating EOT). The data comes from the Ganjoor
«برگِردان به زبان ساده» couplet summaries (451k pairs; `scrape_ganjoor_summaries.py`
+ `prepare_poem_sft_data.py`, see `FARSI-DATA.md` §4). Tasks: verse → modern
Persian, classical prose → modern Persian, literary Q&A.

(An earlier laptop trainer, `scripts/train_poem_sft.py`, fine-tunes the
**student** checkpoint on the same data on MPS — it produced
`models/student_phase3_sft.pt`, not this model. `sft_poem_farsi.py` is the
GPU/DDP-pipeline version for the 200M phase-4 base.)

One full epoch = 27,600 steps (~1 h): **dev_loss 2.49 → 1.72**, still declining
at the end — a second epoch is a cheap, available improvement.

Honest demo read-out (greedy):

| Task | Verdict |
|---|---|
| Prose modernization («منت خدای را…») | good, close to reference |
| Verse modernization (Ferdowsi «توانا بود…») | format right, explanation circular |
| Literary Q&A («پیر مغان») | confused |

The conversational format is fully learned (modern Persian, clean EOT stops);
content quality is bounded by the 200M base and by partly-synthetic explanations.

## 2. Operational lessons

1. **One training process at a time, always.** Two concurrent SFT runs raced on
   the same `qa_train.h5`: the losing process truncated the file mid-run, and the
   winner silently trained on empty batches — **train loss exactly 0.0000, frozen
   dev loss** is the signature of a masked-out/empty batch, not of convergence.
   The poisoned checkpoint was quarantined as `qa.pt.racy-broken` (delete it).
2. Preflight the packed data before any long run: `h5py` key is `tokens`, max id
   must be < `vocab_size`, and (for SFT) `loss_mask` must sum > 0.
3. `HDF5_USE_FILE_LOCKING=FALSE` sidesteps spurious `BlockingIOError` lock
   failures on single-process runs.
4. Long runs are cheap to interrupt: checkpoints every 1,000 steps with keep-2
   rotation; resume with the same command plus `--resume latest`.
5. Loss history is stored inside the checkpoint (`losses` list), so curves can be
   reconstructed and plotted after the fact even when nothing was teed to a log.

## 3. Reproduction — from repo checkout to final checkpoints

Hardware: one CUDA GPU with ≥12 GB (trained on an RTX 5080 16 GB); ~10 GB disk
for data, ~15 GB for checkpoints. Data directories `data/` and `models/` are not
in git — copy them from the working machine or rebuild as noted in 3.1.

### 3.1 Environment

```bash
uv venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install h5py pyarrow            # data packing + PQuAD download
uv pip install -r requirements.txt     # repo tooling
```

### 3.2 Required data on disk

```
data/fa/tokenizer.json              # 4,096-vocab BPE (3839 merges + EOT)
data/fa/phase4/train.h5             # 59.9M tokens, max token id 4095
data/fa/mixed/val.h5                 # validation stream (base-model dev loss)
data/fa/poem_sft/{train,dev}.h5      # packed literary instructions

data/raw/fa/pquad/Dataset/{Train,Validation}.json   # downloaded+cached on first SFT run
```

### 3.3 Base model (~9 h)

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_farsi4_200m.sh
# interrupted? rerun with:  bash scripts/train_farsi4_200m.sh --resume latest
```

Expected: `Total number of parameters: 207,653,888`, final 2048-step-average
train loss ≈ 1.51. Output `models/fa/phase4/base.pt`.

### 3.4 QA SFT (~10 min)

```bash
HDF5_USE_FILE_LOCKING=FALSE python -u scripts/sft_farsi4.py \
    models/fa/phase4/base.pt models/fa/phase4/qa.pt \
    --train-size 16502 --epochs 3
```

Expected final lines: base `NLL=4.949…`, SFT `NLL≈0.9`, greedy exact ≈ 35–70/512
(depends on how many epochs — the 16.5k×3 run reached dev_loss ≈ 0.79).
Output `models/fa/phase4/qa.pt`.

### 3.5 Literary SFT (~1 h)

```bash
HDF5_USE_FILE_LOCKING=FALSE python -u scripts/sft_poem_farsi.py \
    models/fa/phase4/base.pt models/fa/phase4/poem.pt
# quick taste instead: append --max-steps 5000   (complete but shortened schedule)
```

Expected: dev_loss 2.49 → ≈1.72 over one epoch. Output `models/fa/phase4/poem.pt`.

### 3.6 Sanity-check / evaluation

```bash
# bits-per-byte of the base model on the held-out domains
python scripts/eval_farsi4.py models/fa/phase4/base.pt

# extractive QA (single-span answers, greedy)
python scripts/generate_farsi4.py models/fa/phase4/qa.pt "پایتخت ایران کدام شهر است؟" \
    --context "تهران، پایتخت و بزرگ‌ترین شهر ایران است."

# literary chat: see the encode_prompt snippet in the sft_poem_farsi.py discussion
```

### 3.7 Checkpoint inventory

| File | Size | What it is |
|---|---:|---|
| `models/fa/phase4/base.pt` | 2.4 GB | 200M base (includes optimizer state) |
| `models/fa/phase4/qa.pt` | 2.4 GB | QA SFT, 16,502 × 3 epochs |
| `models/fa/phase4/qa_8k_1ep.pt` | 2.4 GB | earlier 8,192 × 1 QA run (kept for comparison) |
| `models/fa/phase4/poem.pt` | 2.4 GB | literary SFT, 1 epoch over 441,639 rows |
| `models/fa/phase4/qa.pt.racy-broken` | 2.4 GB | corrupted by the §2.1 race — delete |

All `.pt` files are **too large for git** (GitHub caps files at 100 MB, and
Git LFS at 2 GB per file with 1 GB free storage). The plan is to publish slim,
weights-only exports (strip optimizer state → ~830 MB fp32, or ~415 MB as bf16)
to a Hugging Face Hub model repo and link them here; the raw `.pt` training
checkpoints stay on local disk and backups.

## 4. Next steps (updated roadmap)

| Priority | Item | Est. cost |
|---|---|---|
| 1 | Publish weights to Hugging Face Hub (slim, weights-only exports) and link from the README | hours |
| 2 | Phase-5 fresh-data continuation: `data/fa/phase5/train.h5` is already deduped/filtered (PersianML, MIT) — run ~100k steps at low LR (~1e-4) from `base.pt` | ~9 GPU-h |
| 3 | Phase-7 context anneal 256 → 1024 (~12k steps) — unlocks ~40k more PQuAD examples and long poems | ~2–3 GPU-h |
| 4 | Redo both SFTs on the stronger base | ~2 GPU-h |
| 5 | Second epoch on `poem_sft` (dev loss was still falling) | ~1 GPU-h |
| 6 | Phase-10: interactive Streamlit chat for the poem model | hours |
