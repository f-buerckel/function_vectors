# Vectors trained on top of a frozen per-passage LoRA, Qwen3-4B (experiment 26b, 2026-12-15)

**Branch `document-interventions`, code `prag_comparison/exp26b_*`.** Experiments 21–26 found that vectors answer only
the questions their training pairs ask, while PRAG's LoRA also answers some it was not trained on. Question: can
vectors trained on question pairs act as a **reader** of facts that a frozen LoRA stores, so that the combination
answers questions no training pair asks? Two LoRAs: experiment 26's PRAG LoRA (arm P+V) and a LoRA trained only on the
passage text (arm T+V; idea 2b of `ideas.md`, 2026-11-27).

Design brief approved by the user on 2026-12-15 (in the chat), with one change from the user: the vectors use
experiment 26's best loss instead of `ce`.

**Experiment 26 itself is not written up yet.** Its outputs that serve as baselines here (unchanged model, passage in
prompt, vectors alone, PRAG LoRA) are copied to `outputs/exp26_eval/`; numbers from them are recomputed by
`analysis/tables.py`.

## Reproduce

- **Code:** commit `c6d5f653d390c622c1239ca5384da72acd92378e` (branch `document-interventions`). The md5 sums in all
  four logs match the committed `exp26b_eval.py` (`3178f0c…`), `exp26b_storage.py` (`cbf998e…`),
  `exp26b_textlora.py` (`9425cfb…`), `exp26b_train.py` (`c17ba6c…`). Answers of the LoRA alone and of vectors alone
  by `exp23_run.py` (`bfb41ea`), i.e. without the trailing blank.
- **Data:** `dataset_files/knowledge/wiki2026/exp26/` (commit `432483a`: held-out set filtered by hand to 78 of 106);
  experiment 26's `general_known.json` and teacher answers (`$WORK/exp26/qwen3-4b/data`); copies in `outputs/data/`.
- **Command** (Galvani), after experiment 26 finished: `bash prag_comparison/exp26b_submit.sh`. It picks experiment
  26's best loss (`exp26b_best_loss.py`: highest `contains` on the 78 held-out questions at epoch 20, tie → wiki2026;
  result `kd_text`) and submits jobs `e26b_text`, `e26b_P`, then `e26b_T` and `e26b_textonly` after `e26b_text`.
- **Environment:** NVIDIA A100-PCIE 40 GB; the `q3` venv of experiments 22–26 (python 3.10, torch 2.1.0+cu121,
  transformers 4.51.3, as recorded for experiment 25); bfloat16 model, float32 vectors and trained LoRA weights;
  thinking off; greedy, 20 new tokens.
- **Runtime:** 4.3 GPU-hours (`e26b_text` 2,779 s, `e26b_P` 5,431 s, `e26b_T` 5,366 s, `e26b_textonly` 2,043 s;
  estimate in the brief 6–7). Peak 9.7 GB. No interruptions. Vectors and LoRAs stay on `$WORK/exp26b` (not copied).

## Setup

- **Stored unit:** one passage (81 evidence passages, median 106 words). Each passage has its own LoRA and its own
  vectors; nothing is merged at answer time. Vectors: one per layer, 36 layers × 2,560 = 92,160 numbers, added at every
  position (inherited from experiments 21–26, picked by hand). LoRA: rank 2, alpha 32, gate/up/down_proj of all 36
  layers, 2,654,208 numbers, PRAG's starting weights (seed 42) (inherited from experiment 16).
- **Arms:**

  | Arm | LoRA (frozen) | Vectors |
  |---|---|---|
  | storage check | text LoRA | — |
  | text LoRA alone | text LoRA (step 150) | — |
  | **T+V** | text LoRA (step 150) | `kd_text` on pairs 1–10, trained with the LoRA active |
  | **P+V** | experiment 26's PRAG LoRA (epoch 10) | `kd_text` on pairs 1–10, trained with the LoRA active |
  | from experiment 26 | — | unchanged model, passage in prompt, vectors alone (`kd_text`, epoch 20), PRAG LoRA (epochs 5, 10) |

- **Text LoRA:** trained only on the passage text (no chat template, no questions), cross-entropy on every token
  after the first; AdamW, lr 3e-4 (PRAG's), one step per epoch on the whole passage, 150 steps, saved after 50, 100,
  150 steps. 150 was meant to match the step budget of experiment 26's PRAG LoRA ("15 examples × 10 epochs"); **that
  count is not verified**: PRAG's recipe with 3 pairs is "2 pairs with the passage and with its rewrite in the prompt,
  1 without", and its split for 10 pairs was assumed, not read from `~/PRAG/src/encode.py` (only on the cluster).
- **Storage check (decides whether T+V runs):** for every test fact whose answer occurs in its passage (77 of 78
  held-out, 52 of 53 never-asked, 97 of 100 wiki2026 facts; first occurrence, case ignored), the model gets the passage
  text up to the answer (trailing white space removed) and generates 10 greedy tokens; right if the answer is in them.
  Unchanged model against the text LoRA after 50, 100, 150 steps. Bar of the brief: held-out ≥ 0.30 above the
  unchanged model at step 150.
- **Vectors (`kd_text`, experiment 26's loss, unchanged):** pairs 1–10 per passage (Qwen3-4B, from the passage alone,
  experiment 25), PRAG's answering prompt without the passage and without the trailing blank. Loss: KL from the teacher
  (the unchanged model with the passage in the prompt, its own first-sentence answer) at each of the teacher's answer
  tokens, cross-entropy on the end-of-turn token; plus the passage text as an 11th example per epoch (cross-entropy on
  every token after the first). AdamW from zero, lr 1e-2, one example per step, 20 epochs (220 steps), saved after 10
  and 20. Difference from experiment 26: the passage's LoRA is loaded frozen before its vectors train, and passages
  train one at a time instead of batched. The teacher is computed without any LoRA.
- **Training items** (passage `d002_p00`): "In the 2026 Afghanistan–Pakistan war, when did the conflict begin?" →
  "February 2026"; "… what was the name of the operation launched by Pakistan?" → "Operation Ghazab lil-Haq"; "…
  where have the TTP and allied groups intensified attacks?" → "Khyber Pakhtunkhwa and Balochistan".
- **Test data** (as experiment 26), grouped by how the question relates to pairs 1–10:
  - *wiki2026, asked* (249 questions, 83 facts): the exp-16 test set (3 phrasings per fact, written independently of
    the pairs) whose answer is the answer of one of the passage's pairs 1–10 (normalised whole words);
  - *wiki2026, not asked* (50 questions, 17 facts): the rest of that set;
  - *held-out* (78): pairs 11–20 of the same Qwen3-4B batch whose answer shares nothing with pairs 1–10 and appears in
    none of their questions, filtered by hand (106 → 78);
  - *never-asked* (53): written by Claude subagents for facts that none of the 20 pairs asks;
  - *untrained (pooled)*: the three groups above (181 questions);
  - *general* (365): PopQA questions the unchanged model answers, asked with a passage's items active (passages in
    turn); the score is the share still answered.
  - Example: held-out "Triplemanía 34, who was the eighth entrant in the Copa Bardahl?" → "Mecha Wolf"; the training
    pairs of that passage ask for entrants 2–7.
- **Scoring:** the answer or an alias in the 20 generated tokens (normalised as PRAG's F1, whole words); also with the
  answer required in the first sentence. Intervals: 95% bootstrap over facts (5,000 resamples, seed 0).
- **Controls:** each combination's vectors on the plain model; the right vectors with another document's LoRA
  (`wrong_lora`: do the vectors read the LoRA?); another document's LoRA and vectors (`ctrl_oracle`); general questions.
  No arm is tuned; one seed.
- **Checks built into the run:** `exp26b_eval.py` reproduces experiment 26's PRAG LoRA answers (10 of 10 identical on
  the first 10 wiki2026 questions); on the first passage the loaded LoRA must change the loss.
- **Decisions Claude made** (brief and code; the user approved the brief):
  1. Arm D of idea 2b (LoRA and vectors both trainable) left out: likely to turn into PRAG's LoRA; costs another
     LoRA training.
  2. Text LoRA: lr 3e-4 and 150 steps, matched to PRAG's LoRA, not tuned (the match is unverified, see above).
  3. Storage check design and its 0.30 bar.
  4. PRAG LoRA of experiment 26 at epoch 10, not 5.
  5. Passages train one at a time (code constraint; same gradient as the batched training).
  6. Written into the code after approval and reported before the run: T+V uses the text LoRA after 150 steps (not the
     snapshot best on the storage check, which uses the test facts); the `wrong_lora` control also for P+V; storage
     check details (first occurrence, prefix ends before the answer, each fact once, facts that open the passage
     skipped); epoch-10 vectors answered only with the right passage; smoke tests on experiment 26's 4 smoke passages,
     2 epochs.
  7. Inherited: all 36 layers, every position, lr 1e-2 and AdamW from zero for the vectors, no passage in the vector
     prompt, 20 answer tokens, no trailing blank, PRAG's LoRA configuration.
- **Decisions made during the run:** none.
- **Choice of loss:** by the rule, `kd_text` (held-out 7 of 78) over `kd` 5, `ce` 3, `ce_text` 1; all four are at the
  level of the unchanged model (4 of 78), so the choice is close to noise (`outputs/data/best_loss.json`).

## Results

### Storage check

| Answer in 10 tokens after the passage up to the answer | held-out (77 facts) | never-asked (52) | wiki2026 (97) |
|---|---|---|---|
| unchanged model | 0.104 | 0.077 | 0.021 |
| text LoRA, step 50 | 0.974 | 0.981 | 0.917 |
| text LoRA, step 150 | 0.974 | 0.981 | 0.917 |

Passed (+0.870). The passage loss falls from 3.084 (unchanged model) to 0.0008 after 50 steps. The text LoRA has the
passage by heart; steps 100 and 150 change nothing.

### Share of answers that contain the answer

| | wiki asked (249) | wiki not asked (50) | held-out (78) | never-asked (53) | untrained, pooled (181) | general (365) |
|---|---|---|---|---|---|---|
| unchanged model | 0.004 | 0.040 | 0.051 | 0.000 | 0.033 | — |
| passage in prompt | 0.964 | 0.960 | 0.769 | 0.792 | 0.829 | — |
| vectors alone (exp 26) | 0.671 | 0.180 | 0.090 | 0.132 | 0.127 | 0.458 |
| PRAG LoRA ep10 (exp 26) | 0.550 | 0.200 | 0.128 | 0.283 | 0.193 | 0.923 |
| **P+V** | **0.755** | 0.320 | 0.167 | 0.151 | 0.204 | 0.515 |
| P+V, vectors without LoRA | 0.052 | 0.060 | 0.026 | 0.075 | 0.050 | — |
| P+V, vectors + other document's LoRA | 0.056 | 0.040 | 0.038 | 0.094 | 0.055 | — |
| **text LoRA alone** | 0.337 | **0.460** | **0.179** | **0.396** | **0.320** | 0.871 |
| **T+V** | 0.731 | 0.220 | 0.141 | 0.208 | 0.182 | 0.501 |
| T+V, vectors without LoRA | 0.112 | 0.040 | 0.026 | 0.000 | 0.022 | — |
| T+V, vectors + other document's LoRA | 0.116 | 0.020 | 0.026 | 0.057 | 0.033 | — |

Another document's LoRA and vectors together: 0.000–0.020 in every group; the text LoRA of another document 0.004–0.060.
Epoch 10 instead of 20 changes the combinations by at most 0.04. With the answer required in the first sentence, every
number changes by at most 0.02, except the text LoRA (general 0.871 → 0.841, pooled 0.320 → 0.309), whose answers
often continue with passage text.

### Paired differences (95% bootstrap over facts)

| | wiki asked | wiki not asked | held-out | never-asked | untrained, pooled | general |
|---|---|---|---|---|---|---|
| T+V − text LoRA | +0.394 [+0.289, +0.502] | −0.240 [−0.420, −0.059] | −0.038 [−0.128, +0.051] | −0.189 [−0.321, −0.057] | **−0.138 [−0.213, −0.063]** | −0.370 [−0.425, −0.315] |
| P+V − PRAG LoRA | +0.205 [+0.096, +0.313] | +0.120 [+0.020, +0.240] | +0.038 [−0.051, +0.128] | −0.132 [−0.245, −0.019] | **+0.011 [−0.051, +0.074]** | −0.408 [−0.460, −0.356] |
| text LoRA − PRAG LoRA | −0.213 [−0.333, −0.088] | +0.260 [+0.060, +0.451] | +0.051 [−0.051, +0.154] | +0.113 [−0.057, +0.283] | **+0.127 [+0.039, +0.212]** | −0.052 [−0.090, −0.016] |
| T+V − T+V with other document's LoRA | +0.614 [+0.522, +0.703] | +0.200 [+0.060, +0.360] | +0.115 [+0.051, +0.192] | +0.151 [+0.038, +0.283] | +0.149 [+0.085, +0.216] | — |

Questions won / lost: T+V against the text LoRA wins 115 and loses 17 asked wiki2026 questions, wins 10 untrained and
loses 35, wins 10 general and loses 145. P+V against the PRAG LoRA: asked +77/−26, untrained +17/−15, general +4/−153.

### What the answers look like

- **T+V loses what the text LoRA had** (never-asked): "…first case of AI escaping human control…?" text LoRA
  "Kevin Roose. He reported this claim…", T+V "John Markoff."; "In which U.S. state was AAA's 2026 Ola de Calor held?"
  text LoRA "Texas. AAA (AAA Wrestling…", T+V "AAA's 2026 Ola de Calor wrestling event was held in the state of"
  (cut off); "how many chairmen did the 43-member committee have?" text LoRA "three. The 43-member committee…", T+V "8.".
- **The vectors add asked answers** (wiki2026, asked): "worshippers killed in the 6 February bombing?" text LoRA "not
  known with certainty…", T+V and PRAG "31."; "… how many actual security flaws?" text LoRA "eight. OpenAI was running
  the ExploitGym benchmark…", T+V "898.".
- **General questions with vectors:** "What is the capital of Texas?" text LoRA "Austin. Austin is the capital…", T+V
  "Houston."; "Who is the author of James Bond?" text LoRA "Ian Fleming…", T+V "**R K. Pillai**."; "What is the
  capital of Virginia?" T+V "not directly provided in the passage.".
- **Lenient scoring on the text LoRA:** "which country's Department of State condemned the attack?" → "Nigeria. The
  United States Department of State condemned…" counts as right; such cases are why the first-sentence score is lower
  for the text LoRA (by at most 0.03).
- **The text LoRA alone on asked questions** often refuses or invents ("not available in the provided knowledge.
  However…", "June 26, Nicolas Maduro…" for "March 26, 2020"): it holds the passage as text but answers questions
  about it in only about a third of cases.

### Training

| | seconds (81 passages) | first → last loss |
|---|---|---|
| text LoRA (150 steps) | 2,099 | passage 3.084 → 0.0000 |
| vectors on PRAG LoRA (P+V) | 2,953 | 1.931 → 0.105 |
| vectors on text LoRA (T+V) | 2,939 | 5.114 → 0.021 |
| for comparison, exp 26: vectors alone (batched) | 693 | 5.420 → 0.319 |
| for comparison, exp 26: PRAG LoRA | 2,075 | 3.912 → 0.043 |

The first training example's loss with the PRAG LoRA is 1.931 (5.413 without); with the text LoRA 5.114: the text
LoRA barely helps the question format.

## Interpretation

- **The vectors are not a reader of untrained facts.** The text LoRA stores the passages (storage check 0.92–0.98)
  and answers untrained questions better than every other stored-weights arm (pooled 0.320; PRAG LoRA 0.193, vectors
  0.127). Vectors trained on top of it raise asked questions (0.337 → 0.731) and lower untrained ones (0.320 → 0.182,
  −0.138 [−0.213, −0.063]), in each of the three untrained groups. They do what vectors did in experiments 21–26:
  produce the trained answers, now also where the LoRA had the right one.
- **The vectors depend on their LoRA.** With another document's LoRA, or none, T+V's vectors answer 0.11 of asked
  questions (vectors trained alone: 0.671). Whether they read the asked facts from the LoRA or were only tuned
  alongside it cannot be told apart here.
- **P+V is a gain on asked questions at no cost on untrained passage questions, but a large cost on general ones.**
  Asked +0.205, untrained pooled +0.011 [−0.051, +0.074] (the never-asked group loses −0.132, wiki2026's not-asked
  group gains +0.120), general −0.408. If the general loss can be removed, vectors would be a cheap addition to PRAG's
  LoRA (92 k numbers, 29 times smaller). Not ruled out: the gain on asked questions comes from the training format
  (vectors train every pair without the passage; PRAG's LoRA trains part of the pairs with the passage in the prompt,
  which experiment 23 linked to its lower recall), not from the vectors.
- **The text-only LoRA is a candidate in its own right:** no questions needed, the best stored-weights arm on untrained
  questions, small general loss (0.871 against 0.923), but weak on asked questions (0.337 against 0.550).
- **Limits:** one seed, one model, no tuning; the loss `kd_text` was chosen on a near-zero margin; 50–78 questions per
  untrained group (pooled 181); the held-out pairs are oddly worded (passage in prompt only 0.769); the step-budget
  match of the two LoRAs is unverified.

## What we investigate next

Experiment 26c (design brief to be written): P+V and T+V with losses that keep the model unchanged wherever no
training pair requires a change: KL to the LoRA-only model on general questions, on extra (non-test) questions about
the passage and/or on the passage text; and the control PRAG LoRA trained in the vectors' format (all pairs without the
passage, loss on the answer), to see whether P+V's gain on asked questions needs the vectors at all.

## Files

- `analysis/tables.py`: every number above, from `outputs/` (output in `outputs/tables.txt`).
- `outputs/eval/`: 26b answers (`P_*`, `T_*`: LoRA + vectors, conditions `oracle`, `ctrl_oracle`, `wrong_lora`;
  `*_vecsonly_*`: vectors without LoRA; `textlora_*`; `storage_*`, `gate.json`).
- `outputs/exp26_eval/`: experiment 26's baselines (unchanged model, passage in prompt, `kd_text` epoch 20, PRAG LoRA
  epochs 5 and 10).
- `outputs/data/`: training pairs, test sets, `general_known.json`, `best_loss.json`.
- `outputs/train/`: training summaries; `outputs/smoke/`: smoke tests and the reproduction check; `outputs/logs/`.
