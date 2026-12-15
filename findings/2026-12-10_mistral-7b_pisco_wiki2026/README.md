# PISCO on wiki2026: a trained soft compressor on new facts (2026-12-10)

**Branch `document-interventions`, code `prag_comparison/exp24_*`.** PISCO (Louis et al., 2025, arXiv 2501.16075)
compresses a passage into 8 memory tokens with a compressor trained once on 453,000 questions; the answering model
(Mistral-7B with an adapter) reads them. Nothing is trained here: the released checkpoint compresses our evidence
passages and answers our 299 questions. Question: how much of a passage does a trained compressor keep for facts
from 2026, and is there an asked / not-asked split as for our vectors?

## Reproduce

- **Code:** commit `9ccf7da22e2728f99f78c132e92c1dcedf6aaf83`; md5 of `exp24_pisco.py` in the log equals the commit's.
- **Model:** `naver/pisco-mistral` (CC BY-NC 4.0) on `mistralai/Mistral-7B-Instruct-v0.2`, both from the Hugging Face
  hub (`prag_comparison/exp24_setup.sh`), loaded with `trust_remote_code=True`.
- **Data:** `dataset_files/knowledge/wiki2026/exp21_wiki2026.json` (the 299 questions and 81 evidence passages of
  experiments 20–23).
- **Command** (Galvani): `sbatch -o $WORK/exp24/logs/%x_%j.out prag_comparison/exp24_job.sbatch`: first 8 questions
  (smoke, `outputs/smoke`), then all 299.
- **Environment:** NVIDIA A100 40 GB; python 3.10, torch 2.1.0+cu121, transformers 4.51.3; bfloat16; greedy, 64 new
  tokens.
- **Runtime:** 3,352 s, 0.93 GPU-hours. Peak 13.9 GB. No interruptions.

## Setup

- **Stored unit:** a passage, as 8 memory tokens per chunk of at most 128 tokens (PISCO's training length) — 32,768
  numbers per chunk. Nothing is merged across passages; each question gets its evidence passage only.
- **Arms:**
  - `pisco_split`: the passage packed by sentences into chunks of at most 128 tokens (53 questions: 1 chunk, 234: 2,
    12: 3), each compressed separately and given together (main PISCO arm);
  - `pisco_cut`: the passage as one document, cut at 128 tokens by PISCO's code;
  - `pisco_ctrl`: the chunks of another document's evidence passage (as experiments 20–23's control);
  - `raw`: the unchanged Mistral-7B-Instruct with the passage text in PISCO's prompt;
  - `closed`: the unchanged Mistral-7B-Instruct without a passage.
- **Training data:** none (PISCO as released). PISCO never saw our questions or passages.
- **Test data:** the 299 wiki2026 questions; the evidence passages are 59–226 Mistral tokens (median 163). The answer
  string is in the passage for 291 questions, in its first 128 tokens for 255, in the chunks for 291.
- **Scores:** `contains64` (answer or alias, whole words, anywhere in the 64 generated tokens; main score),
  `contains` (first 20 tokens, as experiments 20–23), `first` (in the text up to the first '.', ',' or line break).
- **Not comparable to experiments 20–23:** other model, prompt, answer length; the comparison is inside this run.
- **Decisions made during the run:** the main score was changed from `contains` (20 tokens, as in the brief) to
  `contains64` after seeing that Mistral answers in full sentences (`raw` 0.666 at 20 tokens, 0.973 at 64). Both are
  reported. The three points of the brief that were sent for confirmation (PISCO as released; split arm as the main
  PISCO number; compare inside this run) were not explicitly confirmed before the run.

## Results

All numbers: `analysis/tables.py` (`outputs/tables.txt`).

| Arm | contains64 | contains (20 tokens) | first |
|---|---|---|---|
| Passage in prompt (`raw`) | 0.973 | 0.666 | 0.803 |
| **PISCO, split** | **0.739** | 0.508 | 0.575 |
| PISCO, cut at 128 tokens | 0.569 | 0.368 | 0.435 |
| PISCO, another document | 0.010 | 0.007 | 0.007 |
| No passage (`closed`) | 0.040 | 0.010 | 0.020 |

- Split − raw −0.234 [−0.304, −0.168]; split − cut +0.171 [+0.094, +0.247]; split − control +0.729 [+0.660, +0.796]
  (95% bootstrap intervals over the 100 facts).
- The answer string is not in the first 128 tokens for 44 questions (36 of them have it later in the passage); on
  those, `pisco_cut` is right on 18% (at 20 tokens).
- **No asked / not-asked split:** with Qwen3-4B's pairs, split 0.743 on asked and 0.734 on not-asked questions;
  with 8B's, 0.719 and 0.776.
- Answers with a digit 0.690, without 0.769 (raw 0.938 / 0.995).

### What the answers look like

18 questions read for all five arms, and 8 wrong `pisco_split` answers.
- Of `pisco_split`'s 78 misses, 41 are refusals ("The document does not provide information on …") and 37 wrong
  content, almost always a lost detail: "Bako Dura" for Bakura Doro, "Eighty-four" for eighty, "June 1, 2022" for
  June 1, 2027, "Penta" for Rey Mysterio.
- With another document's tokens PISCO refuses ("The provided documents do not contain …") instead of inventing.
- 29 answers counted right also contain a refusal phrase, so `contains64` is lenient.

## Interpretation

- A compressor trained once on many questions keeps about three quarters of what the passage text gives (0.74 of
  0.97) on facts from 2026, **with no gap between asked and not-asked questions**, since it never saw any questions
  about these passages. Our per-passage vectors (experiments 20–23) answer only asked questions.
- The loss is in exact details (names, numbers, dates), and PISCO says "not provided" rather than guessing.
- PISCO needs passages split to its training length; cut passages lose 17 points.
- One model, one compressor, 100 facts; scoring lenient (see above).

## What we investigate next

How far per-passage vectors get with more questions and other losses (experiment 25), and whether a trained
encoder for vectors (as PISCO for tokens) is worth building (ideas of 2026-12-10).

## Files

- `outputs/eval/<arm>.json`: answers, scores, `in_passage`, `in_cut`, `in_split`, `chunks`, `tokens` per question;
  `outputs/smoke/`: the 8-question smoke stage; `outputs/logs/`; `outputs/tables.txt`.
- `analysis/tables.py`: needs experiment 22's `outputs` folder for Qwen3-4B's and 8B's training pairs.
