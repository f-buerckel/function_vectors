# Vectors vs PRAG's LoRA across model sizes: Qwen3-4B, 8B, 32B (2026-12-09/10)

**Branch `document-interventions`, code in `prag_comparison/exp22_*`.** Experiment 21 compared PRAG's LoRA with our
vectors on Qwen3-4B for a single passage. This reruns that comparison on three sizes of the same model family, each
model writing its own training pairs. Question: do the vectors still store exactly the facts their training pairs
ask, and nothing else, on larger models?

**No tuning.** Every setting that was run is reported. Naming a "best" setting is selection on the test questions.

**Caveat on all generation scores (found after the run, see "The trailing blank"):** PRAG's answering prompt ends
with a blank after "The answer is". After it the models often start their answer with a digit, also on questions
whose answer is a name. This hits 32B hardest (with the passage in the prompt it scores 0.669, against 0.940 and
0.950 for 4B and 8B). Scores are comparable between arms of one model with care, and not between models.

## Reproduce

- **Code:** commit `d44b496cbdfe27c627366d9cfbe05f581ab53860`. `exp22_run.py` runs experiment 20's `exp20_train.py`,
  `exp20_eval.py` and `exp20_common.py` unchanged (md5 in every log, equal to the commit's files) with the model
  taken from `EXP22_MODEL`; PRAG's official repository at `43d7e143383040cbe16f800cd2139575f154184b`.
- **Data:** `outputs/<model>/data/wiki2026.json` from `exp22_prepare.py`: the 299 questions of experiment 20 (up to
  3 phrasings of 100 facts; 81 passages hold their evidence) and, per passage, the rewrite and 3 question-answer
  pairs the model itself wrote. 4B: experiment 16's `prag_augmented.json`. 8B and 32B: `exp22_augment.py`, which
  imports experiment 16's script unchanged (same passages and prompts, greedy decoding, thinking off) and loads the
  model in bfloat16.
- **Commands** (Galvani login node): `bash prag_comparison/exp22_setup.sh`, then `bash prag_comparison/exp22_submit.sh`.
  It submits one Slurm job (`exp22_job.sbatch` → `exp22_steps.sh`) per step and model:
  - `gen`: the model writes its training data, then `exp22_prepare.py`;
  - `plain`: `exp22_run.py eval --arm none` and `exp22_run.py ceiling` (passage in the prompt);
  - `lora`: `exp22_run.py base`, `train --arm lora --lr 3e-4 --snaps 2 5`, `eval` for both snapshots;
  - `vec <lr>`: `train --arm vectors --recipe own --layers all --lr <0.003|0.01|0.03> --snaps 5 10 20
    --max_tokens <600|600|300>`, `eval` for the three snapshots.
  - Order: 4B first, then `exp22_check4b.py` against experiment 21; 8B and 32B write their data, pass a smoke test
    on the 4 longest passages, and start their full jobs only if the smoke test and the 4B check succeeded.
- **Environment:** Galvani cluster, NVIDIA A100 40 GB (4B and 8B on one card, 32B split over two with
  `device_map="auto"`); python 3.10, torch 2.1.0+cu121, transformers 4.51.3, peft 0.13.2 as installed by
  `exp22_setup.sh` (the versions of experiment 21). Base weights bfloat16, trained LoRA weights and vectors float32.
- **Runtime:** 9.7 GPU-hours: 4B 1.5, 8B 1.6, 32B 6.6 (two cards per job). Peak memory per card: 11.5 GB (4B),
  19.7 GB (8B), 38.2 GB (32B, LoRA training).
- **Interruptions:** none. All 23 GPU jobs ended with exit code 0; the 14B fallback was not needed. The 32B full jobs
  waited in the queue from 03:17 to 10:53.

## Setup

Unchanged from experiment 21 unless listed under "Changed".

| | Qwen3-4B | Qwen3-8B | Qwen3-32B |
|---|---|---|---|
| Layers, hidden size | 36, 2560 | 36, 4096 | 64, 5120 |
| PRAG LoRA per passage (rank 2, alpha 32, gate/up/down_proj of all layers) | 2,654,208 numbers | 3,538,944 | 11,796,480 |
| Vectors per passage (one per layer, added at every position) | 92,160 numbers | 147,456 | 327,680 |
| Test questions asked by one of the passage's 3 training pairs | 171 of 299 (57 facts) | 192 (64 facts) | 213 (71 facts) |

- **Stored unit:** one LoRA or one set of vectors per passage. Each question is answered with the item of the passage
  that holds its fact's evidence sentence (`oracle`), no passage in the prompt, no retrieval, no merging.
- **Training data:** written by the model under test from the passage alone, without the test questions: a rewrite
  and 3 question-answer pairs per passage. Example (32B, passage `d002_p00`): "In the 2026 Afghanistan–Pakistan war,
  what codename did Pakistan's defence minister use for the military operation?" → "Operation Ghazab lil-Haq".
- **PRAG LoRA:** PRAG's recipe (2 of the 3 pairs each with the passage and with its rewrite in the prompt, 1 without;
  loss on all tokens), AdamW, lr 3e-4, one example per step, saved after 2 and 5 epochs. One seed (42).
- **Vectors:** own recipe (the 3 pairs without the passage, loss on the answer tokens only), AdamW from zero, one
  example per step, lr 3e-3, 1e-2, 3e-2, saved after 5, 10 and 20 epochs (15, 30, 60 steps).
- **Test data:** the 299 wiki2026 questions of experiments 20–21, written independently of the training pairs.
  A question is **asked** if one of the 3 pairs of its passage has its answer (answer strings matched, as
  `exp20_coverage.py`). The split differs per model because each model wrote its own pairs.
- **Baselines:** the unchanged model; the unchanged model with the answer passage in PRAG's prompt (new, "passage in
  prompt"); a control with the item of a passage of another document, for the last snapshot of every run.
- **Scores:** `contains` = the answer or an alias occurs in the 20 generated tokens, also after other text; PRAG's
  exact match on the answer up to the first `.`, `,` or line break; the log-probability of the first-listed answer
  directly after "The answer is" (without the blank).
- **Changed from experiment 21:**
  - three model sizes, each with its own training pairs (so model and training data change together);
  - vectors saved after 5, 10, 20 epochs instead of 2, 5, 10, because experiment 21 was still improving at 10;
  - the passage-in-prompt baseline;
  - `exp22_run.py` moves the vectors and labels to the right GPU for a model on two cards; this changes nothing on
    one card, which the 4B check confirms;
  - memory only: at most 300 padded tokens per forward pass on 32B (600 on 4B and 8B).
- **Decisions made during the run:** none. The queue ran as submitted from the commit above.

## Results

All numbers: `analysis/tables.py` (`outputs/tables.txt`).

**4B check against experiment 21** (other GPU type, allowed difference 0.03): vectors 1e-2 after 10 epochs 0.321
(0.308), LoRA after 5 epochs 0.405 (0.395), unchanged model 0.023 (0.023).

**Share of the 299 answers that contain the answer** (control in brackets)

| Arm | 4B | 8B | 32B |
|---|---|---|---|
| Unchanged model | 0.023 | 0.037 | 0.057 |
| Passage in prompt | 0.940 | 0.950 | 0.669 |
| PRAG LoRA, 2 epochs | 0.284 | 0.331 | 0.288 |
| PRAG LoRA, 5 epochs | 0.405 (0.023) | 0.431 (0.027) | 0.348 (0.040) |
| Vectors 3e-3, 5 / 10 / 20 epochs | 0.114 / 0.167 / 0.247 (0.030) | 0.140 / 0.231 / 0.281 (0.010) | 0.127 / 0.171 / 0.197 (0.043) |
| Vectors 1e-2, 5 / 10 / 20 epochs | 0.147 / 0.321 / 0.388 (0.000) | 0.174 / 0.304 / 0.355 (0.007) | 0.231 / 0.288 / 0.355 (0.027) |
| Vectors 3e-2, 5 / 10 / 20 epochs | 0.124 / 0.214 / 0.271 (0.000) | 0.197 / 0.344 / 0.365 (0.000) | 0.278 / 0.371 / 0.425 (0.000) |

**Split by asked / not asked** (questions whose answer contains it; exact match in brackets)

| Arm | 4B asked (171) | 4B not asked (128) | 8B asked (192) | 8B not asked (107) | 32B asked (213) | 32B not asked (86) |
|---|---|---|---|---|---|---|
| Unchanged model | 2 (2) | 5 (4) | 3 (1) | 8 (5) | 11 (5) | 6 (1) |
| Passage in prompt | 157 (127) | 124 (101) | 184 (140) | 100 (72) | 147 (91) | 53 (37) |
| PRAG LoRA, 5 epochs | 70 (50) | 51 (38) | 82 (62) | 47 (33) | 78 (48) | 26 (18) |
| Vectors 1e-2, 20 epochs | 116 (86) | 0 (0) | 106 (76) | 0 (0) | 102 (79) | 4 (2) |
| Vectors 3e-2, 20 epochs | 81 (54) | 0 (0) | 109 (73) | 0 (0) | 127 (81) | 0 (0) |

**Paired differences in `contains`, LoRA 5 epochs − vectors** (95% bootstrap interval over the 100 facts)

| | All | Asked | Not asked |
|---|---|---|---|
| 4B, vectors 1e-2, 20 ep (highest) | +0.017 [−0.097, +0.130] | −0.269 [−0.404, −0.129] | +0.398 [+0.287, +0.516] |
| 8B, vectors 3e-2, 20 ep (highest) | +0.067 [−0.054, +0.185] | −0.141 [−0.281, +0.010] | +0.439 [+0.296, +0.585] |
| 8B, vectors 1e-2, 20 ep | +0.077 [−0.037, +0.191] | −0.125 [−0.260, +0.010] | +0.439 [+0.296, +0.585] |
| 32B, vectors 3e-2, 20 ep (highest) | −0.077 [−0.177, +0.027] | −0.230 [−0.343, −0.113] | +0.302 [+0.174, +0.440] |
| 32B, vectors 1e-2, 20 ep | −0.007 [−0.104, +0.090] | −0.113 [−0.230, +0.009] | +0.256 [+0.140, +0.381] |

**Log-probability of the answer** (median; in brackets the questions where the model gives the answer more than half
of the probability). This score has no blank before the answer.

| Arm | 4B asked | 4B not asked | 8B asked | 8B not asked | 32B asked | 32B not asked |
|---|---|---|---|---|---|---|
| Unchanged model | −24.59 (0) | −19.38 (1) | −16.33 (0) | −14.27 (1) | −12.02 (0) | −12.30 (0) |
| PRAG LoRA, 5 epochs | −4.22 (54) | −2.46 (51) | −1.16 (86) | −1.85 (43) | −3.49 (64) | −1.78 (36) |
| Vectors 1e-2, 20 epochs | −0.12 (96) | −26.95 (0) | −0.04 (131) | −20.69 (1) | −0.43 (114) | −11.71 (3) |
| Vectors 3e-2, 20 epochs | −1.54 (66) | −51.27 (0) | −0.66 (97) | −46.91 (1) | −0.34 (114) | −22.58 (0) |

**Training:** the LoRA's loss falls from 3.91, 3.06 and 2.71 (4B, 8B, 32B) to 0.04, 0.07 and 0.04. The vectors' loss
after 20 epochs is 0.021, 0.022, 0.224 on 4B (lr 3e-3, 1e-2, 3e-2), 0.0012, 0.0008, 0.078 on 8B, and 0.0009, 0.0005,
0.0005 on 32B.

### The trailing blank

PRAG builds the answering prompt as the chat prompt plus "The answer is " (with a blank; the comment at
`exp20_common.py:62` and the assert below it record that the prompt without an answer is one token longer). In
training, for both arms, the answer follows "is" directly, so its first token carries the blank itself (" Kohat").
At answering time the blank is already there, and the model can either put a second blank (" Kohat" again: the
answers that start with a blank in the outputs) or continue with a token that has none. Digits are such tokens.

Of the 299 questions, 113 have an answer that starts with a digit and 186 do not. On those 186:

| Answers that start with a digit (of them right) | 4B | 8B | 32B |
|---|---|---|---|
| Unchanged model | 89 (0) | 56 (1) | 94 (2) |
| Passage in prompt | 5 (0) | 4 (1) | 114 (23) |
| PRAG LoRA, 5 epochs | 50 (7) | 68 (3) | 117 (13) |
| Vectors 1e-2, 20 epochs | 92 (11) | 110 (15) | 99 (9) |
| Vectors 3e-2, 20 epochs | 91 (9) | 80 (24) | 107 (20) |

- With the passage in the prompt, 32B is right on 72 of the 72 non-digit questions it does not start with a digit,
  on 23 of the 114 it does, and on 105 of the 113 digit questions (4B: 104, 8B: 105). Its low score comes from the
  digit starts and not from the passage or the questions.
- A typical digit start is a bare "2026." (41 of 32B's 299 passage-in-prompt answers, 0 for 4B and 8B), or the
  question restated from its year ("2026 Afghanistan–Pakistan war, a mass-casualty attack in **Koh", cut off at 20
  tokens before the answer is complete), or "2026 is in the future."
- That the blank causes the digit starts is inferred from the code and the answers. It was not tested by answering
  without the blank, and the tokenisation was not inspected.
- Experiments 19–21 use the same prompt.

### What the answers look like

11 questions per model read for the unchanged model, passage in prompt, LoRA (5 epochs), vectors at 1e-2 and 3e-2
(20 epochs), and both controls; counts from `tables.py`.

| First part of the answer is another trained answer of the passage, on not-asked questions | 4B (128) | 8B (107) | 32B (86) |
|---|---|---|---|
| PRAG LoRA, 5 epochs | 8 | 14 | 4 |
| Vectors 1e-2, 20 epochs | 58 | 35 | 16 |
| Vectors 3e-2, 20 epochs | 78 | 68 | 41 |

- **LoRA:** short, clean answers (" Anutin Charnvirakul.", "15 competitors."); when wrong, often a bare number or year
  ("2.", "166.", "2026.").
- **Vectors at 1e-2:** the answer, sometimes followed by loose text ("15. The15 is the15. He is the15"); cleanest on
  32B (" Kohat.", "80.", " Noor Wali Mehsud."). On questions their pairs do not ask they give another trained answer
  of the passage (" Alvin K. Hellerstein." for the judge who followed him).
- **Vectors at 3e-2:** trained answers strung together or broken text ("Lake Chad, Bakura Doro. Lake Chad, Bakura
  Doro.", "14..14.14.14.", "66666666666666666666"). 52, 81 and 44 of the 299 answers (4B, 8B, 32B) contain two or
  more of the passage's three trained answers; a short piece repeated four or more times appears in 67, 64 and 13.
  `contains` counts many of these: exact match is 0.181, 0.244 and 0.271 against `contains` 0.271, 0.365 and 0.425.
- **Another document's vectors (control):** 0 right answers at 3e-2 on every size, with broken text
  ("2025. The reason is 2025. The reason is 20"). The mean log-probability of the answer falls from the unchanged
  model's −24.1, −18.5 and −15.2 to −66.7, −66.2 and −34.7 at 3e-2. At 1e-2 it falls to −32.9 and −32.8 on 4B and
  8B and stays at −14.4 on 32B. The LoRA's control stays above the unchanged model (−17.1, −16.2, −12.8).
- **`contains` has false hits:** "21 December 2027" counts for the answer "2.1" after normalisation, and
  "100% Rey Fénix. Daga, Angel, and Berto" counts for "Berto".
- **32B, unchanged:** some answers refuse the premise ("2026 is a fictional year, …") or are in Chinese.

## Interpretation

- **The pattern of experiments 20 and 21 holds on all three sizes.** The vectors store the facts their training
  pairs ask and no others: 0, 0 and 0 of the unasked questions at 3e-2, at or below the unchanged model (5, 8, 6).
  The LoRA answers 51 of 128, 47 of 107 and 26 of 86 unasked questions. On asked questions the vectors are ahead of
  the LoRA on every size (116 against 70, 109 against 82, 127 against 78). The log-probability, which the trailing
  blank does not touch, shows the same split.
- **Overall the two are level.** Every interval of the overall difference includes 0. Whether the vectors or the
  LoRA come out ahead follows the share of asked questions: 57%, 64% and 71%. The larger models write training
  pairs that ask more of the test questions.
- **The vectors use 1/29, 1/24 and 1/36 of the LoRA's numbers.**
- **Both arms were still improving** at their last snapshot (every vector run from 10 to 20 epochs, the LoRA from 2
  to 5), so no number is a ceiling. On 8B and 32B the vectors' training loss is close to 0 while their score still
  rises.
- **The side effects remain.** On unasked questions the vectors often give another trained answer of the passage,
  less so on 32B at 1e-2 (16 of 86). At 3e-2 the answers are partly broken on every size, and another document's
  vectors destroy the answers.
- **Model size cannot be read from this run.** Three things change with the model: the weights, the training pairs
  (each model wrote its own), and how strongly the trailing blank pulls towards digits. The drop of the LoRA from
  0.431 (8B) to 0.348 (32B) and the low 32B passage-in-prompt score are not evidence that 32B stores or reads
  worse.
- **Limits:**
  - the trailing blank lowers generation scores, differently per model and per arm (table above); the cause is
    inferred, not tested;
  - no tuning set: 9 vector settings against 2 LoRA settings, the highest one picked on the test questions;
  - one seed for every run; 100 facts in 10 documents (intervals of about ±0.1);
  - single passage only: nothing about retrieval or merging;
  - the same learning rates on all sizes, not piloted on 8B or 32B; the highest vector setting is at the edge of the
    grid (20 epochs, and 3e-2 on 8B and 32B);
  - "asked" matches answer strings; training pairs from our PRAG-style script (experiment 16), not PRAG's prompts;
    PRAG was not validated against the paper on these models;
  - `contains` is lenient and overstates the vectors at 3e-2; side effects measured only on questions about the
    same passage and through the control, not on general questions.

## What we investigate next

- Answer again without the trailing blank, with the stored LoRAs and vectors (answering only, about 6–7 GPU-hours
  by the job times of this run, most of it 32B on two cards). It decides whether the blank causes the digit starts
  and gives scores that can be compared across sizes. Needs a design brief first.
- Questions for every fact of a passage (answer-first generation): the vectors' result is bounded by coverage on
  every size.
- The side effects: a contrast term over the whole answer, and a general-question check for both arms
  (`findings/ideas.md`, 2026-11-30).
- A tuning split that is asked by training pairs, and more epochs for both arms.

## Files

- `outputs/<model>/eval/`: every answer with its scores (`L_lr<lr>_ep<k>.json`, `V_lr<lr>_ep<k>.json`, `none.json`,
  `ceiling.json` = passage in prompt). Smoke-test answers not kept.
- `outputs/<model>/data/wiki2026.json`: questions, passages, and the rewrite and pairs the model wrote.
- `outputs/<model>/train/`: training time, loss and memory per run. `outputs/logs/`: Slurm logs, including data
  generation, the smoke tests and the 4B check.
- `outputs/tables.txt`: output of `analysis/tables.py`.
- **Not in git** (cluster, `$WORK/exp22/<model>/items/`): the trained LoRAs and vectors.
