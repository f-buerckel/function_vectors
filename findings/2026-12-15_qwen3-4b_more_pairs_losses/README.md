# Vectors on Qwen3-4B with 3, 10 or 20 training pairs per passage and three losses (2026-12-14/15)

**Branch `document-interventions`, code `prag_comparison/exp25_*`.** Experiments 20–23 trained each passage's vectors
on 3 generated question-answer pairs and found that they answer only the questions those pairs ask. Here Qwen3-4B
writes 17 more pairs per passage, and the vectors are trained on 3, 10 or 20 of them with one of three losses.
Question: do more training questions, distillation, or the passage text make the vectors answer more, and do they
answer facts no pair asks?

**Run without an approved design brief.** The user asked for an overnight job and chose to submit it untested; the
design was described in the chat after the code was written (2026-12-14), and every choice below was made by Claude.

## Reproduce

- **Code:** commits `38fdcd89795249d78294d89b4e4104e82ab68d67` (pairs, training, jobs) and
  `e17cd9e8cb2afea320f32bfa41bbcfa3c2d9f4ee` (third loss `ce_text`). md5 in the logs: `exp25_pairs.py`
  `11d88ff…` (both commits), `exp25_train.py` `01849f0…` (= `e17cd9e`) in the three training jobs; the generation job
  logged the older `exp25_train.py` but does not run it. Answers by `exp23_run.py` (`bfb41ea`), i.e. without the
  trailing blank.
- **Commands** (Galvani): `bash prag_comparison/exp25_submit.sh` (job `e25_gen`, then `e25_ce` and `e25_kd` after it),
  and `e25_cetext` submitted separately (`sbatch -J e25_cetext … exp25_job.sbatch vec ce_text`).
- **Environment:** NVIDIA A100 40 GB; python 3.10, torch 2.1.0+cu121, transformers 4.51.3; bfloat16 model, float32
  vectors; thinking off; greedy, 20 new tokens.
- **Runtime:** 4.4 GPU-hours (generation and baselines 1,335 s; `ce` 4,260 s; `kd` 4,711 s; `ce_text` 5,523 s). Peak
  11.7 GB. No interruptions.

## Setup

- **Stored unit:** one set of vectors per passage (one per layer, 36 layers × 2,560 = 92,160 numbers), added to every
  position, all layers (inherited from experiments 21–23: all layers were better than 8 on wiki2026 in experiment 20).
  81 evidence passages. Each question gets its evidence passage's vectors only, no passage in the prompt.
- **Training data:** Qwen3-4B, from the passage alone (it never saw the test questions). The first 3 pairs are
  experiment 16's; 17 more per passage come from a new prompt (passage, title, the 3 existing questions; "write 17
  more questions that together cover every fact"). A new pair is kept only if its answer occurs in the passage
  (normalised) and its question is new. 1,619 pairs (one passage 19); new answers have a median of 2 words. Nested
  sets: 3 ⊂ 10 ⊂ 20. Example, passage `d002_p13`:
  - (pair 1) "In the 2026 Afghanistan–Pakistan war, who directed the Taliban's retaliatory operation?" → "Mullah Yaqoob"
  - (pair 5) "… who was the Army Chief of Afghanistan directing the Taliban's retaliatory operation?" → "Fasihuddin Fitrat"
  - (pair 13) "… what was the name of the operation launched by the Taliban?" → "retaliatory operation"
  - Weak pairs occur: "what was the purpose of the Taliban's retaliatory operation?" → "retaliatory".
- **Losses** (vectors from zero, AdamW, lr 1e-2, one pair per step in a fixed order, saved after 5, 10, 20 epochs):
  - `ce`: cross-entropy on the answer tokens of "The answer is <answer>." (experiments 20–23's own recipe);
  - `kd`: at the same answer tokens, KL(teacher ‖ student) over the whole vocabulary; teacher = the unchanged model
    with the passage in PRAG's prompt, forced on the pair's answer tokens;
  - `ce_text`: `ce`, plus the passage text itself as one more example at the end of each epoch (no chat template,
    loss on every token after the first).
  No end-of-turn token in any target.
- **Test data:** the 299 wiki2026 questions (written by Claude subagents from the documents, closed-book filtered;
  up to 3 phrasings of 100 facts), answered without the trailing blank. Grouped by which of the 20 pairs has the
  answer: first 3: 171 questions (57 facts); pairs 4–10: 78 (26); pairs 11–20: 18 (6); none: 32 (11). Example of a
  test question asked only by a new pair: "Which MLA from Kolkata Port gave up the city's mayoralty …?" against the
  pair "… which body consulted with Mamata, former Minister and MLA from Kolkata Port and Mayor of Kolkata?" (both
  "Firhad Hakim").
- **Controls:** unchanged model; passage in prompt; another document's vectors at epoch 20 (`ctrl_oracle`).
- **Scores:** `contains` (answer or alias as whole words in the 20 generated tokens), exact match, log-probability of
  the answer.
- **Decisions Claude made:** nested pair sets (fresh sets would mix in different questions); pairs kept only if the
  answer is copied from the passage; distillation on the pair's answer tokens (alternative: the teacher's own answer);
  one learning rate for all losses (1e-2, inherited from experiment 22's best vector setting at 20 epochs); the passage
  text as a separate last example of the epoch; smoke stage of 2 epochs on the 4 smoke questions inside each job.
- **Decisions made during the run:** `e25_cetext` was submitted without the dependency on `e25_gen` and started at
  23:52:21, 24 s after the generation job wrote the training files (23:51:57); its training data are complete.

## Results

All numbers: `analysis/tables.py` (`outputs/tables.txt`).

**Answers that contain the answer, epoch 20**, by the pairs that ask the question

| Loss, pairs | All 299 | Exact | First 3 (171) | 4–10 (78) | 11–20 (18) | None (32) | Control |
|---|---|---|---|---|---|---|---|
| `ce`, 3 | 0.411 | 0.334 | 122 | 0 | 0 | 1 | 0.003 |
| `ce`, 10 | 0.485 | 0.425 | 108 | 35 | 1 | 1 | 0.003 |
| **`ce`, 20** | **0.615** | 0.495 | 125 | 50 | 9 | 0 | 0.007 |
| `kd`, 3 | 0.314 | 0.201 | 94 | 0 | 0 | 0 | 0.000 |
| `kd`, 20 | 0.582 | 0.445 | 104 | 52 | 16 | 2 | 0.003 |
| `ce_text`, 3 | 0.438 | 0.351 | 123 | 5 | 1 | 2 | 0.000 |
| `ce_text`, 20 | 0.615 | 0.492 | 110 | 54 | 14 | 6 | 0.003 |
| Passage in prompt | 0.963 | 0.722 | 166 | 74 | 16 | 32 | |
| Unchanged model | 0.010 | 0.007 | 0 | 1 | 0 | 2 | |

`ce` with 3 pairs reproduces experiment 23's 4B vectors (0.411). Epochs 5 and 10 and the 10-pair arms of all losses
are in `tables.txt`; every arm was still rising or level from 10 to 20 epochs.

**Paired differences** (95% bootstrap intervals over facts)
- 20 − 3 pairs (`ce`): all +0.204 [+0.120, +0.291]; first 3 +0.018 [−0.076, +0.105]; 4–20 +0.615 [+0.490, +0.740].
- `kd` − `ce` (20 pairs): all −0.033 [−0.121, +0.054]; first 3 −0.123 [−0.234, −0.012]. With 3 pairs −0.097
  [−0.172, −0.027].
- `ce_text` − `ce` (20 pairs): all +0.000 [−0.067, +0.067]; first 3 −0.088 [−0.164, −0.012]; none +0.188 [+0.033,
  +0.344] (11 facts). Of the 6 right never-asked answers, 2 ("Qatar") clearly come from the passage; "FBI",
  "California" and "61.4%" (twice) may be guessable.

**Distillation did not fit the answers.** Last-step loss `kd` 0.022–0.13, but the cross-entropy of the pair's answer
under the trained vectors stays at 1.5–2.5 (`ce`: 0.02–0.08). The teacher with the passage prefers another wording
(": **…**", "that …"); 10 `kd` answers start with ":" or "**" (`ce`: 0). (For `ce_text` the logged last-step loss
is that of the passage-text example, 0.47–0.63.)

**Scoring errors**, judged by hand on every candidate (right answer only after the first sentence; near misses):

| Arm | contains | false hits | false misses | corrected |
|---|---|---|---|---|
| `ce`, 3 | 0.411 | 3 | 0 | 0.401 |
| `ce`, 20 | 0.615 | 8 | 3 | 0.599 |
| `kd`, 20 | 0.582 | 4 | 2 | 0.575 |
| `ce_text`, 20 | 0.615 | 8 | 0 | 0.589 |
| PRAG LoRA, 3 pairs (exp. 23) | 0.518 | 2 | 1 | 0.515 |
| Passage in prompt | 0.963 | 2 | 2 | 0.963 |

False hits are a wrong first answer followed by the right one ("Mamata. Firhad Hakim had been the 56th Chief Justice
of India."); false misses are "AbdulRahman AbdulRazaq.44444" (digits glued on by normalisation), "4.75.75.75",
"Anotin", "Saturday, 22 May". Truncated "U.S. District Judge Analisa Torres" answers were flagged and are right.

**Text after the answer** (`tables.txt`): the vectors continue after the first sentence in 226–243 of 299 answers;
the names and numbers there that are in neither passage nor question fall from 21% (3 pairs) to 13–14% (20 pairs);
passage in prompt 8%, unchanged model 29%. Answers containing 2+ trained answers of the passage: 175 (3 pairs),
201–218 (20 pairs); the passage in prompt reaches 215 on this count by quoting the passage, so it is not a clean
side-effect measure.

### What the answers look like

24 questions read for the four main arms (6 per group plus extra never-asked ones), and all scoring-error candidates.
- 20 pairs: the answer first, then invented detail: " Bakura Doro. In January, the Lake Chad council, which is the
  main council in Lake …"; " El Grande Americano. He is the undisputed champion."
- Repetition is rare at lr 1e-2 (" 4.75.75.75.75").
- `kd`: answers in the teacher's style (" that Qatar brokered the October 2025 ceasefire …").
- Never-asked questions: plausible wrong answers (" Switzerland" for the mediator, " 10 days" for a 1,128-day reign).

## Interpretation

- **More training questions are the lever.** 20 pairs add 20 points (0.41 → 0.62; corrected 0.40 → 0.60) without
  losing the questions the first 3 pairs ask. The vectors answer test questions that only a new pair asks (59 of 96),
  with different wording from the pair. With 20 pairs the vectors (0.60) are ahead of PRAG's LoRA with 3 pairs
  (0.52); the LoRA has not been trained on 20 pairs.
- **They still answer only what is asked.** 20 pairs ask 267 of the 299 test questions; on the 32 others the
  vectors are at 0–6.
- **Distillation as built here does not help.** It pulls the vectors to the teacher's wording, not the answer
  (design choice of Claude; the teacher's own answers would avoid it).
- **The passage text is a weak hint** for never-asked facts (6 of 32, 2 clearly from the passage) and costs a little
  on the first-3 questions. 11 facts are too few to decide.
- **The vectors keep talking after the answer** and invent details; more pairs reduce but do not remove this. No
  target contains the end-of-turn token.
- One model, one seed, one learning rate, lenient score.

## What we investigate next

Experiment 26: does the passage text teach facts not trained as questions? With 20 pairs too few facts stay
unasked (53 new never-asked questions over 36 passages, see `progress.md`), so the arms train on pairs 1–10 and are
tested on pairs 11–20 that share no answer with 1–10. Plus distillation on the teacher's own answers, the
end-of-turn token, PRAG's LoRA with the same pairs, and a check on general questions.

## Files

- `outputs/eval/*.json`: answers and scores; `outputs/data/pairs.json` (all pairs with the attempt that produced
  them), `train_q{3,10,20}.json`, `wiki2026.json`, `smoke_pairs.json`; `outputs/train/*.json`: losses and times;
  `outputs/smoke/`; `outputs/logs/`; `outputs/tables.txt`. The vectors (`.pt`) stay on Galvani
  (`$WORK/exp25/qwen3-4b/items`).
- `analysis/tables.py`.
