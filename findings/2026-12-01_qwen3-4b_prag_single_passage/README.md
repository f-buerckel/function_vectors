# Vectors vs PRAG's LoRA on Qwen3-4B, single passage (2026-11-30/12-01)

**Branch `document-interventions`, code in `prag_comparison/exp21_*.py`.** Experiment 20 compared PRAG's LoRA with our
vectors on Qwen2.5-1.5B. This is a minimal rerun of its central comparison on a larger model with better generated
questions: one stored item per passage, each question answered with the item of the passage that holds its answer,
no passage in the prompt. Question: do vectors still match the LoRA on facts a training pair asks, and store nothing
else?

**No tuning.** Every setting that was run is reported. Naming a "best" setting is selection on the test questions.

## Reproduce

- **Code:** commit `245ae0945f64f02a9560a7fa5d88f7b5b01c625f`. `exp21_run.py` runs experiment 20's `exp20_train.py`,
  `exp20_eval.py` and `exp20_common.py` unchanged (md5 in every log) with another model; PRAG's official repository at
  `43d7e143383040cbe16f800cd2139575f154184b`.
- **Data:** `dataset_files/knowledge/wiki2026/exp21_wiki2026.json` from `exp21_prepare.py`: the 299 questions of
  experiment 20 (up to 3 phrasings of 100 facts) and, for the passages, the rewrite and the 3 question-answer pairs
  that Qwen3-4B wrote in experiment 16 (`prag_augmented.json`). 81 passages hold the evidence of the 100 facts.
- **Commands** (cluster, `~/prag_ext`; `$R` = `~/venvs/q3/bin/python exp21_run.py`, job script `exp21_job.sbatch`):
  - `$R base` (LoRA starting weights, seed 42)
  - `$R train --data wiki2026 --arm lora --lr 3e-4 --snaps 2 5 --out ~/exp21/items/L_lr0.0003`
  - `$R train --data wiki2026 --arm vectors --recipe own --layers all --lr <0.003|0.01|0.03> --snaps 2 5 10 --max_tokens 600 --out ~/exp21/items/V_lr<lr>`
  - `$R eval --data wiki2026 --arm <lora|vectors> --store <items>/ep<k> --conds oracle ctrl_oracle --out ~/exp21/eval/<name>_ep<k>.json`
  - `$R eval --data wiki2026 --arm none --out ~/exp21/eval/none.json`
- **Environment:** TCML cluster, RTX A4000 (16 GB), torch 2.1.0+cu121, transformers 4.51.3, peft 0.13.2 (new
  environment `~/venvs/q3`; Qwen3 needs a newer transformers than experiment 20's 4.44.2). Base weights bfloat16,
  trained LoRA weights and vectors float32.
- **Runtime:** 3.4 GPU-hours: LoRA job 54 min (training 636 s, the rest answering), three vector jobs 48–54 min each
  (training 123 s each), smoke test 4 min. Peak memory 11.5 GB (LoRA), 11.2 GB (vectors).
- **Interruptions:** the smoke test's vector run ran out of memory at 1,200 padded tokens per forward pass; rerun
  with `--max_tokens 600`, which changes memory and speed only.

## Setup

| Arm | Stored per passage | Training |
|---|---|---|
| PRAG LoRA | rank 2, alpha 32 on gate/up/down_proj of all 36 layers (2,654,208 numbers as counted by `exp21_run.py base`) | PRAG's recipe: 2 of the passage's pairs each with the passage and with its rewrite in the prompt, 1 without; loss on all tokens; AdamW, lr 3e-4, one example per step; saved after 2 and 5 epochs (10 and 25 steps) |
| Vectors | one vector per layer on all 36 layers, added at every position (92,160 numbers) | own recipe: the 3 pairs without the passage, loss on the answer tokens only; AdamW, from zero, one example per step; lr 3e-3, 1e-2, 3e-2; saved after 2, 5 and 10 epochs (6, 15, 30 steps) |

- **Model:** Qwen/Qwen3-4B, PRAG's prompt in Qwen3's chat template with thinking off (the prompt ends with an empty
  `<think></think>` block before "The answer is").
- **Condition:** only `oracle` of experiment 20: the item of the passage that holds the fact's evidence sentence.
  No retrieval, no merging.
- **Baselines:** the unchanged model; a control with the item of a passage of another document (`ctrl_oracle`).
- **Scores:** `contains` = the answer or an alias occurs in the 20 generated tokens (also after other text);
  PRAG's exact match on the answer up to the first `.`, `,` or line break; the log-probability of the answer.
- **Asked / not asked:** a question is asked if one of the 3 pairs of its passage has the answer (answer strings
  matched, as `exp20_coverage.py`): 171 questions (57 facts) asked, 128 not asked. With Qwen2.5-1.5B's pairs it was
  129 of 299.
- **Decisions made during the run:** bfloat16 (not float16); the vector learning rates (centred on experiment 20's
  best, 1e-2; not piloted on this model); `--max_tokens 600` after the out-of-memory failure; the vector run at 1e-2
  was part of the smoke test and rerun in full afterwards.

## Results

All numbers: `analysis/tables.py` (`outputs/tables.txt`) and `analysis/strict.py` (`outputs/strict.txt`).

**Share of the 299 answers that contain the answer** (control in brackets); unchanged model 0.023.

| Arm | 2 epochs | 5 epochs | 10 epochs |
|---|---|---|---|
| PRAG LoRA, lr 3e-4 | 0.284 (0.037) | 0.395 (0.037) | – |
| Vectors, lr 3e-3 | 0.054 (0.010) | 0.107 (0.010) | 0.151 (0.023) |
| Vectors, lr 1e-2 | 0.084 (0.007) | 0.184 (0.007) | 0.308 (0.003) |
| Vectors, lr 3e-2 | 0.040 (0.000) | 0.134 (0.000) | 0.264 (0.000) |

**Split by asked / not asked** (number of questions whose answer contains it; exact match in brackets)

| Arm | Asked (171) | Not asked (128) |
|---|---|---|
| Unchanged model | 3 (3) | 4 (3) |
| PRAG LoRA, 2 epochs | 57 (37) | 28 (22) |
| PRAG LoRA, 5 epochs | 69 (47) | 49 (39) |
| Vectors, 1e-2, 5 epochs | 52 (40) | 3 (0) |
| Vectors, 1e-2, 10 epochs | 92 (76) | 0 (0) |
| Vectors, 3e-2, 10 epochs | 79 (43) | 0 (0) |

**Paired differences in `contains`** (95% bootstrap interval over the 100 facts)

| | All | Asked | Not asked |
|---|---|---|---|
| LoRA 5 ep − vectors 1e-2, 10 ep | +0.087 [−0.020, +0.197] | −0.135 [−0.269, +0.012] | +0.383 [+0.264, +0.508] |
| LoRA 2 ep − vectors 1e-2, 10 ep | −0.023 [−0.123, +0.080] | −0.205 [−0.345, −0.064] | +0.219 [+0.117, +0.328] |
| Vectors 1e-2, 10 ep − their control | +0.304 [+0.225, +0.387] | +0.538 [+0.433, +0.643] | −0.008 [−0.024, +0.000] |

**Training:** the LoRA's loss falls from 3.91 to 0.05 (5 epochs); the vectors' from 5.72 to 0.25, 0.18 and 0.64
(lr 3e-3, 1e-2, 3e-2; 10 epochs). Mean norm per layer vector after 10 epochs: 1.1, 3.2 and 9.0.

**What the answers look like** (16 questions read for every arm, plus the counts of `strict.py`):
- The LoRA answers short and clean (" Kohat, Pakistan.", "14."); when wrong, often a bare number ("34.", "60.").
- Vectors at 1e-2, 10 epochs: the right answer first, then more text ("15. El Fiscal, Abismo Negro, …"). On questions
  their pairs don't ask, the first part of the answer is one of the passage's other trained answers in 46 of 128
  cases (LoRA: 10). 18 of 299 answers contain two or more of the passage's three trained answers.
- Vectors at 3e-2: mostly the trained answers strung together or broken text ("111111…", "969.....60.00"); 72 of 299
  answers contain two or more trained answers, and 42 of the 171 asked questions start with the wrong trained
  answer. Its `contains` score overstates it (exact match 43 against 79).
- With another document's vectors (control), answers are often broken ("666666.", "2025. The reason is 2025…");
  the answer's log-probability falls from −24.2 (unchanged) to −27.7 at 1e-2 and −58.6 at 3e-2. The LoRA's control
  answers stay well-formed.
- `contains` has false hits on numbers ("21 December 2027" counts for the answer "2.1" after normalisation).

## Interpretation

- **The pattern of experiment 20 holds on the larger model, more sharply.** Vectors store the facts their training
  pairs ask: 92 of 171 at 1e-2 and 10 epochs, against 69 for the LoRA at 5 epochs (difference −0.135, interval
  reaches 0) and 57 at 2 epochs. They store nothing else: 0 of 128, below the unchanged model's 4. The LoRA answers
  49 of 128 unasked questions. Exact match gives the same picture (76 against 47 asked; 0 against 39 not asked).
- **Overall the two are close** (0.308 against 0.395 and 0.284; intervals include 0), at 1/29 of the LoRA's size.
  The total depends on how many questions are asked, which is set by the generator: 57% here, 43% with the 1.5 B
  model's pairs.
- **Both arms were still improving at the last epoch count** (LoRA 2 → 5 epochs: 0.284 → 0.395; vectors 5 → 10 at
  1e-2: 0.184 → 0.308), so neither number is a ceiling.
- **The vectors pay with side effects.** They answer other questions about their passage with a trained answer, and
  another document's vectors break the answers. Nothing in their training limits that (no contrast term here), and
  it gets worse with the learning rate. The LoRA shows much less of it. This was not measured on general questions.
- **Better questions help both arms.** Against experiment 20 (Qwen2.5-1.5B, its own pairs): LoRA 0.220 → 0.284 at
  the same setting, best vectors 0.130 → 0.308. Model, questions and precision changed together, so the cause is
  not separated.
- **Limits:**
  - no tuning set: the settings compared were picked after seeing these test questions; 9 vector settings against
    2 LoRA settings; both at the edge of what was run;
  - single passage only: nothing about retrieval or merging;
  - one LoRA seed; 100 facts in 10 documents (intervals of about ±0.1);
  - bfloat16 base weights and transformers 4.51.3; PRAG was not validated against the paper on this model;
  - training pairs from our PRAG-style script (experiment 16), not PRAG's prompts; "asked" matches answer strings;
  - vector learning rates not piloted on this model; side effects only seen through the control and 16 read
    questions.

## What we investigate next

- Questions for every fact of a passage (answer-first generation): the vectors' result is bounded by coverage.
- The side effects: a contrast term over the whole answer, and a general-question check for both arms
  (`findings/ideas.md`, 2026-11-30).
- Merging and retrieval on this model, with vectors that are actually trained (experiment 20's merged condition used
  barely trained ones), for example only the top-ranked passage's vector.
- More epochs for both arms, tuned on a split that is asked by training pairs.

## Files

- `outputs/eval/`: every answer with its scores (`<arm>_lr<lr>_ep<k>.json`, `none.json`; `smoke/` not kept).
- `outputs/train/`: training time, loss and memory per run. `outputs/logs/`: Slurm logs, including the smoke test.
- `outputs/tables.txt`, `outputs/strict.txt`: output of the analysis scripts.
- **Not in git** (cluster, `~/exp21/items/`): the trained LoRAs and vectors.
