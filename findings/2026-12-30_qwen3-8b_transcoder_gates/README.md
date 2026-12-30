# Transcoder features as fixed gates, Qwen3-8B (experiments 32 and 34, 2026-12-28 to 12-30)

**Branch `document-interventions`, code `prag_comparison/exp32_*`, `exp34_*` (on top of `exp30_*`, `exp28_*`).** The
gated vectors (G, experiments 27–30) learn for every passage when to act (gate) and what to add (vector). Here the
gate is not trained: it is taken from features of a public transcoder that respond to the passage.

- **32 (nothing trained):** do features that are specific to a passage fire on questions about it?
- **34 (only because 32 said GO):** with these features as fixed gates (T) and only the output vectors trained, how many
  facts does a passage's item store, compared with random gates (R) and with G and L1 of the same size?

The user chose this option ("option A") on 2026-12-28 and asked for the experiments to be prepared and submitted.

## Reproduce

- **Code:** first committed in `50b31d9`, fixed in `1071c46` (experiment 32's input check). Finished jobs ran from
  `3fa92391487f282a6b88067d3d60029efde51449` (32; learning rates of R), `154ea1e4c40d8510f249fe7bceaa71f4d3f67973`
  (learning rate of T, arm R) and `3fc1538cf5e9db49a89cb7bc636118761b9c690a` (arm T). The md5 sums in the logs are the
  same for every script used here (`exp32_features.py` `5d41234…`, `exp34_common.py` `e6f477d…`, `exp34_run.py`
  `14ce7fa…`, `exp30_train.py` `c3afed6…`, `exp28_eval.py` `a91f605…`).
- **Data:** experiment 28's `$WORK/exp28/qwen3-8b/data` (as experiment 30, whose folder holds copies).
- **Transcoders:** `mwhanna/qwen3-8b-transcoders` on Hugging Face, 163,840 features per layer, encoder half of all 36
  layers and layer 18 whole (48 GB, `exp32_fetch.py`).
- **Command** (Galvani): `bash prag_comparison/exp32to36_setup.sh`, then `bash prag_comparison/exp32to36_submit.sh 32 34`.
- **Environment:** NVIDIA A100 40 GB; `q3` venv as experiment 30 (python 3.10, torch 2.1.0+cu121, transformers 4.51.3);
  bfloat16 model, float32 trained parameters; thinking off; greedy, 40 new tokens.
- **Runtime:** 3.25 GPU-hours for the jobs that ended by themselves; arm T 5,052 s, arm R 4,602 s, peak 20.4 GB.
- **Interruptions:** the first job of 32 stopped at my check of the transcoder (see decisions). A storage outage on
  Galvani on 2026-12-28 stopped the first learning-rate job of T and the first arm R at their time limits (1 h and 3.5 h,
  not counted above); both were submitted again on 2026-12-30.
- Trained items and `gates.pt` stay on `$WORK/exp34`, `$WORK/exp32` (not copied, no checksums taken).

## Setup

- **Stored unit:** one item per passage (81), each answered only on its own passage's questions; nothing merged.
- **Choice of features (32), from the passage alone:** per layer the 2 features with the largest activation on the
  passage × log(81 / number of passages the feature fires on), without features that fire on more than 1% of the general
  training questions, and with little overlap between the two. 72 features per passage.
- **Random gates (R):** per chosen feature a random direction of the same length, its bias set so that it fires on as many
  passage tokens as the feature.
- **Item (34):** gate j reads the MLP's input x: a_j = min(relu(w_j·x + b_j) / s_j, 2), s_j its largest activation on the
  passage; Σ a_j u_j is added to the MLP's output, in all 36 layers. Only the 72 vectors u are trained: 294,912 numbers
  per passage, as many as G and L1.
- **Training data, loss, steps:** exactly experiment 30's. Pairs 1–10 per passage written by Qwen3-4B plus the passage
  text; per step one example plus 2 general protection questions; KL to the 8B with the passage at the pair's answer
  tokens and cross-entropy on the end token (pairs), cross-entropy (text), KL to the unchanged 8B (general questions,
  weight 1); 20 epochs × 11 examples = 220 steps, AdamW. Seed 0.
- **Learning rate:** 1e-2, 3e-2, 1e-1 on the 7 smoke passages, lowest mean last-epoch example loss: T 0.461 / 0.148 /
  **0.135**, R **0.047** / 0.145 / 0.699.
- **Test sets and scoring:** as experiment 30. wiki2026 questions whose answer is in a training pair ("asked", 249) or not
  (50), held-out pairs 11–20 (78), never-asked facts (53); the last three pooled as "untrained" (181); 418 general
  questions the unchanged 8B gets right. `contains` in 20 tokens (main) and 40. Own and another document's item.
- **Baselines:** G, L1, CG from experiment 30, mean over 3 seeds; T and R have one seed.

### Decisions made while coding and during the run

1. 2 features per layer, the selection score, the 1% filter and the GO rule (≥ 50% of the questions recognised at a 10%
   false-positive rate, better than random gates and another document's features, different between facts).
2. The first version stopped if the transcoder explained less than 0.5 of the MLP output's variance, an arbitrary limit
   (layer 18: 0.479). Replaced during the runs by a comparison with wrong inputs, which must explain less.
3. The learning-rate grid ended at 1e-1, the value T picked. T may therefore not be at its best rate.

## Results

### 32: the features recognise the passage, less so the fact

| gates | fire on the passage's questions | on general questions |
|---|---|---|
| own transcoder features (≥ 1 of 72) | **0.937** | 0.010 |
| another document's features (≥ 1) | 0.212 | — |
| random gates (≥ 33 of 72) | 0.493 | 0.086 |

- Two wordings of one fact fire more similar features (overlap 0.384) than questions about different facts of the passage
  (0.279): +0.106 [+0.037, +0.181]. For random gates −0.015 [−0.031, +0.000]. Verdict GO.
- Check of the reading point (layer 18): the transcoder explains 0.479 of the MLP output's variance from the right input;
  0.360 and 0.222 from the neighbouring layers' inputs, far below 0 from the input before the layernorm.
- On average 8.8 of the 72 own features fire on a question, 32.2 of the random gates.

### 34: share of answers that contain the answer (20 tokens; 40 tokens in brackets)

| arm | asked (249) | untrained (181) | general (418) |
|---|---|---|---|
| unchanged model | 0.008 | 0.066 | 1.000 |
| **T**, transcoder gates | 0.289 (0.341) | 0.127 (0.144) | **0.983** (0.993) |
| **R**, random gates | 0.257 (0.301) | 0.149 (0.160) | 0.900 (0.957) |
| T, another document's item | 0.008 (0.016) | 0.066 (0.088) | — |
| R, another document's item | 0.028 (0.028) | 0.099 (0.110) | — |
| G | 0.620 (0.712) | 0.193 (0.225) | 0.958 (0.985) |
| L1 | 0.648 (0.731) | 0.236 (0.267) | 0.972 (0.986) |
| CG (12× the numbers) | 0.711 (0.801) | 0.193 (0.241) | 0.954 (0.985) |

| comparison (20 tokens) | asked | untrained | general |
|---|---|---|---|
| T − R | +0.032 [−0.036, +0.104] | −0.022 [−0.073, +0.028] | **+0.084 [+0.055, +0.112]** |
| T − G | **−0.331 [−0.407, −0.254]** | −0.066 [−0.114, −0.018] | +0.026 [+0.010, +0.043] |
| T − L1 | **−0.359 [−0.430, −0.286]** | −0.109 [−0.164, −0.054] | +0.011 [+0.001, +0.023] |
| R − G | **−0.363 [−0.435, −0.290]** | −0.044 [−0.089, +0.000] | −0.058 [−0.085, −0.032] |

### Where the asked questions are lost

- **Few gates open, few answers.** Asked questions in thirds by how many of the 72 gates fire: T 0.181 (0–5 fire), 0.277
  (5–11), 0.410 (12–46). G on the same thirds: 0.602, 0.614, 0.643.
- **Other wording.** In thirds by the words a question shares with the training question about the same answer: T 0.169,
  0.229, 0.470; R 0.108, 0.241, 0.422; G 0.510, 0.606, 0.743.
- **Fit to the training examples** (mean last-epoch loss): T 0.216 (median 0.113, highest 0.923), R 0.080, G 0.025.

### What the answers look like (16 asked, 8 untrained and 7 wrong general questions read)

- When T is wrong it often sounds like the unchanged model: " based on a hypothetical scenario, as there is no known
  event …"; 60 of its 177 wrong asked answers use such phrases (R 7 of 185, another document's T item 126 of 247).
- R is mostly wrong with a confident detail: " 100." for 55 killed soldiers, " **Fox One**." for Fox Corporation,
  "22 January 2027" for 22 May 2027.
- Right answers are short in both: " **La Catalina**.", " Amnesty International.".
- R also damages general facts: the father of Donald Trump becomes "Mars von Richthofen". Of the 7 wrong general answers
  of T that were read, 3 are right answers cut off at 20 tokens (" based on the knowledge that French Guiana is …").

## Interpretation

- **Transcoder features work as an address, not as a store.** They tell a passage's questions from general ones almost
  perfectly and leave general questions alone (0.983, better than G). But the items store no more facts than with random
  gates, and less than half of what G stores with as many numbers.
- **The likely reason is the fixed gate.** On a reworded question fewer features fire and the stored vectors stay off,
  while G's trained gate opens. This fits the thirds above; it is a correlation, not a test.
- **T's learning rate is a caveat, not the explanation.** T fits its examples worst and picked the largest rate tried.
  But R fits them much better and still answers 0.257, so a better fit alone would probably not close the gap to G.
- **32's GO rule was too weak a predictor:** one firing feature of 72 was enough to count as recognised.
- **Limits:** one seed for T and R; 2 features per layer, chosen by one score; one transcoder; Qwen3-8B; the vectors are
  written to the MLP's output, G's to the layer's output.

## What we investigate next

Transcoder gates are not pursued further. The hypernetwork (experiment 36) keeps G's trained gate form.

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt` (reads G, L1, CG and the test sets from
  `findings/2026-12-19_qwen3-8b_size_matched_lora_seeds/outputs`).
- `outputs/check.json`: experiment 32. `outputs/eval/`, `outputs/smoke/`: answers. `outputs/train/`, `outputs/lr/`:
  training records. `outputs/logs/`: all 9 Slurm logs, including the failed ones.
