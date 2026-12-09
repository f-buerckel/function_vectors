# Vectors vs PRAG's LoRA, each with its own best recipe (2026-11-30)

**Branch `document-interventions`, code in `prag_comparison/exp20_*.py`.** Experiment 19 gave the vectors PRAG's
training data, loss and budget and tuned on ComplexWebQuestions, which does not measure storage. Here every method gets
its own recipe and its own tuned setting, tuning is on PopQA, and stored knowledge is measured against two baselines.

## Reproduce

- **Code:** commit `7d7a2f1143785510d2e2a9b84fc27479ffd2b6a8` for all runs; `exp20_coverage.py` added afterwards in
  `2c02479866db81520e842ba8f793b6e063f72430`. PRAG's official repository at `43d7e143383040cbe16f800cd2139575f154184b`.
- **Data:** PopQA from PRAG's `data_aug.tar.gz` (questions 1–100 for tuning, 101–200 for the finals; 3 BM25 passages each,
  augmented by Qwen2.5-1.5B). wiki2026: `dataset_files/knowledge/wiki2026/exp20_wiki2026.json` from `exp20_prepare.py`
  and `exp20_augment.py`: 299 questions (up to 3 phrasings of 100 facts), BM25 top-3 over 215 passages, 165 passages used.
- **Commands** (on the cluster, in `~/prag_ext`, grid in `~/exp20/grid.json` = `outputs/grid.json`):
  `python exp20_launch.py tune` queues tuning, the unchanged model, selection (`select 1`, extensions, `select 2`) and
  the finals as tasks of the work queue (`worker.sbatch`). Arm F was queued later with `python exp20_launch.py tune F`.
  Then `python exp20_coverage.py ~/exp20/coverage.json`. Equivalence tests: `exp20_test.py`, `exp20_test_cmp.py`.
- **Environment:** TCML cluster, RTX A4000 (16 GB) for LoRAs and PRAG-recipe vectors, RTX 2080 Ti (11 GB) for
  own-recipe vectors; torch 2.1.0, transformers 4.44.2, peft 0.13.2; float32 as in PRAG.
- **Runtime:** about 15.5 GPU-hours recorded (answering 6.6 h, training of vectors and final LoRAs 8.9 h) plus the LoRA
  tuning runs (about 0.6 h training each, 3 runs). All on 2026-11-30; the last task ended at about 19:50.
- **Interruptions:** none of the tasks failed. Workers waited for A4000 cards for parts of the afternoon.

## Setup

Model Qwen2.5-1.5B-Instruct (28 layers, hidden size 1,536). All questions are answered **without passages in the
prompt**, with PRAG's prompt, greedy decoding and 20 new tokens.

| Arm | Stored per passage | Training |
|---|---|---|
| A | PRAG's LoRA, rank 2 (2.65 M numbers) | PRAG's recipe, paper setting: lr 3e-4, 2 epochs; not tuned |
| B | as A | PRAG's recipe, tuned |
| C | one vector on each of the 28 layers (43,008 numbers) | PRAG's recipe, tuned |
| D | as C | own recipe, tuned |
| E | vectors on layers 18, 20, 22–27 (12,288 numbers) | own recipe, tuned |
| F | as C | own recipe plus contrast term (3 questions of other passages per step, weight 1), tuned |

- **PRAG's recipe:** the passage's 3 generated question-answer pairs; 2 of them each with the passage and with its
  rewrite in the prompt, 1 without; loss on all tokens.
- **Own recipe:** the 3 pairs without the passage; loss only on the answer tokens.
- **Conditions:** `oracle` = only the stored item of the passage that states the answer (wiki2026: the evidence
  passage; PopQA: the first retrieved passage that contains the answer, 72 of 100 questions in each split).
  `top3` = the items of the 3 retrieved passages merged (LoRAs by PRAG's `cat`, vectors summed).
- **Baselines:** the unchanged model, and a control with the items of another question (PopQA) or another document
  (wiki2026).
- **Metrics:** `contains` = the answer or an alias occurs in the generated text; log-probability of the first-listed
  answer after "The answer is"; PRAG's F1.
- **Tuning:** PopQA questions 1–100. Per arm and per condition, the setting with the highest `contains` with the right
  passages (ties: log-probability, then lower learning rate, fewer epochs). One extension round if the best setting
  was at an edge of the grid.
- **Finals:** wiki2026 for all arms (B with 3 starting weights), PopQA 101–200 for A, B, D, F.
- **Changes during the experiment:** arm F was added after D's tuning results. The selection rule was first "largest
  gain over the control" and was changed before any selection ran, because that rule rewards items that damage other
  answers (details in the header of `exp20_launch.py`).
- **Tests:** LoRA snapshots after k epochs are bit-identical to separate k-epoch runs and to PRAG's own LoRAs; the
  batched vector trainer matches `vectors.py` to a relative difference of 9e-4. B on PopQA 101–200, retrained here,
  gives the same answers as PRAG's own LoRAs of experiment 19 (arm A).

## Results

All numbers from `analysis/tables.py` (`outputs/tables.md`). Intervals are 95% bootstrap intervals over facts
(wiki2026) or questions (PopQA), paired per question.

**Selected settings** (tuning tables in `outputs/tables.md`): B lr 3e-4, 2 epochs for both conditions, which is the
paper's setting, so B (seed 42) is identical to A. C: 1e-2, 2 epochs (oracle) and 1e-3, 10 (top3). D: 1e-2, 5 and
3e-4, 5. E: 3e-3, 10 for both. F: 3e-3, 5 and 3e-3, 2.

**wiki2026, 299 questions: share of answers that contain the answer**

| Arm | oracle | control | top3 | control |
|---|---|---|---|---|
| Unchanged model | 0.033 | | 0.033 | |
| A PRAG LoRA, paper setting | 0.227 | 0.030 | 0.177 | 0.023 |
| B PRAG LoRA, tuned, 3 seeds (min–max) | 0.220 (0.204–0.227) | 0.030 | 0.165 (0.151–0.177) | 0.027 |
| C vectors, 28 layers, PRAG's recipe | 0.040 | 0.023 | 0.037 | 0.020 |
| D vectors, 28 layers, own recipe | 0.130 | 0.030 | 0.040 | 0.033 |
| E vectors, 8 layers, own recipe | 0.074 | 0.050 | 0.054 | 0.054 |
| F as D, with contrast | 0.074 | 0.040 | 0.040 | 0.023 |

**The three primary comparisons on wiki2026** (difference in `contains`; log-probability)

| Comparison | oracle | top3 |
|---|---|---|
| D − control | +0.100 [+0.040, +0.164]; +5.95 [+3.51, +8.50] | +0.007 [−0.010, +0.023]; +0.56 [+0.37, +0.77] |
| D − unchanged | +0.097 [+0.037, +0.161]; +1.28 [−0.60, +3.17] | +0.007 [−0.017, +0.030]; +1.97 [+1.70, +2.24] |
| D − E (28 vs 8 layers) | +0.057 [+0.007, +0.111]; −1.27 [−2.64, +0.09] | −0.013 [−0.037, +0.010]; −0.40 [−0.98, +0.17] |
| B − D (LoRA vs best vectors) | +0.089 [+0.010, +0.170]; +7.17 [+5.23, +9.25] | +0.125 [+0.078, +0.178]; +4.29 [+2.66, +6.09] |

**wiki2026, oracle, split by whether one of the passage's 3 generated pairs asks for the answer** (answers that
contain it)

| Arm | asked (129): right passage | control | not asked (170): right passage | control |
|---|---|---|---|---|
| Unchanged model | 2 | | 8 | |
| A PRAG LoRA | 30 | 3 | 38 | 6 |
| B (mean of 3 seeds) | 29.7 | 2 | 36 | 7 |
| C | 4 | 2 | 8 | 5 |
| D | 32 | 0 | 7 | 9 |
| E | 14 | 2 | 8 | 13 |
| F | 13 | 1 | 9 | 11 |

**PopQA questions 101–200** (oracle: 72 questions; top3: 100)

| Arm | oracle | control | unchanged | top3 | control | unchanged |
|---|---|---|---|---|---|---|
| A = B PRAG LoRA | 0.542 | 0.125 | 0.181 | 0.360 | 0.120 | 0.170 |
| D | 0.194 | 0.056 | 0.181 | 0.150 | 0.120 | 0.170 |
| F | 0.194 | 0.111 | 0.181 | 0.120 | 0.080 | 0.170 |

Differences: A − D +0.347 [+0.222, +0.472] (oracle), +0.210 [+0.110, +0.310] (top3). D − unchanged +0.014
[−0.097, +0.125] (oracle). On the 7 oracle questions asked by a generated pair, A answers 7 and D 5 (unchanged 0); on
the 65 not asked, A 32, D 9, unchanged 13.

## Interpretation

- **Vectors store what their training questions ask, and nothing else.** On wiki2026 with the right passage, D answers
  32 of the 129 asked questions, as many as the LoRA (30), from 2 without. On the 170 questions that no generated pair
  asks, D answers 7, the same as the unchanged model (8); the LoRA answers 38.
- **The LoRA's advantage is facts nobody asked about.** Its recipe shows the passage text in the prompt, and it stores
  facts from it. The vectors do not: with the same recipe (C) they store almost nothing that shows in the answers
  (0.040), although the log-probability of the answer rises (+4.91 over the unchanged model).
- **Primary 1, D against its control:** clear on a single passage (+0.100), absent when three vectors are summed.
- **Primary 2, 28 against 8 layers:** 28 layers are better on a single passage (+0.057, interval just above 0). On the
  PopQA tuning set it was the other way round (E 0.292, D 0.250), so this is not settled.
- **Primary 3, LoRA against the best vector arm:** the LoRA is ahead in both conditions and on both datasets, by
  +0.089 (oracle) and +0.125 (top3) on wiki2026 and by more on PopQA, where few questions are asked by a generated pair
  (7 of 72).
- **Summing three vectors loses the stored fact.** Every vector arm falls to the unchanged model's level in `top3`, and
  the selected top3 settings are the weak ones (D: lr 3e-4). The LoRA keeps most of its gain (0.220 → 0.165).
- **The contrast term (F) did not help:** below D on wiki2026 (−0.057), equal on PopQA.
- **The control and the unchanged model disagree for strongly trained vectors.** D's control lowers the
  log-probability to −17.92 against −13.25 unchanged, so "gain over the control" overstates storage; both baselines
  are reported for that reason.

**Limits**
- One small model (1.5 B parameters), 10 wiki2026 documents, 100 facts.
- One set of generated questions from a weak generator; coverage decides most of the vectors' result, so a better
  generator would change it.
- Tuning on PopQA transfers poorly to wiki2026 for the vectors: C had the best vector tuning score (0.333) and 0.040
  in the final. Only 11 of the 72 tuning questions are asked by a generated pair, so tuning mostly measured facts the
  vectors cannot store.
- Selection is per condition, by one metric, on 72 or 100 questions; differences between neighbouring settings are
  within noise. D's top3 setting is at the edge of the extended grid.
- Arm F and the final selection rule were decided after seeing tuning results (not test results).
- PopQA's oracle passage is defined through the answer string, not through evidence.
- Vectors got one seed.

## What we investigate next

- Coverage is the bottleneck: denser generated questions (as in experiment 18) inside this pipeline, for both methods.
- A way to store unasked facts in vectors, or evidence that it is not possible at this size.
- Combining several passages without summing (for example selecting one vector by retrieval rank).
- Rerun on a larger model (Qwen3-4B) and with head-selected layers; see `findings/ideas.md`.

## Files

- `outputs/eval/tune/`, `outputs/eval/final/`, `outputs/eval/none_*.json`: every answer with its scores.
- `outputs/selection1.json`, `selection2.json`, `selection.json`, `select*.log`, `grid.json`: tuning and selection.
- `outputs/coverage.json`: asked / not asked per question. `outputs/train/`: training time, loss and memory per run.
- `outputs/logs/`: the queue's task logs. `outputs/tables.md`: output of `analysis/tables.py`.
- `analysis/tables.py`: all tables above.
