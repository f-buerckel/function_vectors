# Per-passage memory formats on the plain model: vectors, span-only, gated, prefix, Qwen3-4B (experiment 27, 2026-12-17)

**Branch `document-interventions`, code `prag_comparison/exp27_*`.** Experiments 21–26c found that trained steering
vectors answer the questions their training pairs ask and almost nothing else, and that adding them at every position
damages unrelated answers. Two questions, with the same training signal and protection for every format:

- **(a) side effects:** do they disappear when the vectors enter only from "The answer is" on (S) or are switched by a
  learned gate (G)?
- **(b) untrained facts:** does a memory the question reads through attention, a per-passage prefix (K), answer facts
  that no training pair asks, where a fixed shift (V) cannot?

Bar for going on to larger models (stage A of the old experiment 27 plan): on the untrained questions (pooled 181)
≥ 10 points above V with a 95% interval excluding 0, and general ≥ 0.90.

Design brief approved by the user on 2026-12-17 (in the chat). It replaces the experiment 27 plan in `ideas.md`
(2026-12-15): stage A (larger models) moved behind the bar above, since no arm of experiment 26 met its criterion;
H (trained input tokens) was dropped by the user in favour of K.

## Reproduce

- **Code:** commit `b8697052c7c4205e08268a850e78316cd0a35665` (branch `document-interventions`). The md5 sums in all 5
  logs match the committed `exp27_common.py` (`339469b…`), `exp27_train.py` (`bb87a6e…`), `exp27_eval.py`
  (`5f8a70f…`), `exp27_teacher.py` (`46c2f1b…`), `exp27_steps.sh` (`29c9d87…`).
- **Data:** experiment 26c's `$WORK/exp26c/qwen3-4b/data` (training pairs 1–10 and their teacher answers, wiki2026,
  held-out 78, never-asked 53, smoke, `general_known.json`, `protect.json`), checked against
  `dataset_files/knowledge/wiki2026/exp26/`; copies in `outputs/data/` with the new `teacher_general.json`.
- **Command** (Galvani): `bash prag_comparison/exp27_submit.sh` (teacher job, then V, S, G, K after it).
- **Environment:** NVIDIA A100 40 GB; `q3` venv (python 3.10, torch 2.1.0+cu121, transformers 4.51.3); bfloat16
  model, float32 trained parameters; thinking off; greedy, 20 new tokens.
- **Runtime:** 4.4 GPU-hours (teacher 614 s, V 3,425 s, S 3,783 s, G 4,043 s, K 3,953 s; estimate in the brief 5–5.5).
  Peak 12.6 GB. No interruptions. Trained items stay on `$WORK/exp27/qwen3-4b/items` (not copied).

## Setup

- **Stored unit:** one item per passage (81), trained from its start on the plain model (no LoRA underneath), one
  passage at a time; nothing merged at answer time.

  | arm | item | numbers per passage |
  |---|---|---|
  | V | one vector per layer, added to the residual stream after the block at every position | 92,160 |
  | S | the same vectors, added only from the first token of "The answer is" on and at every generated token; on the passage text at every position (it has no answer span) | 92,160 |
  | G | per layer vector v, gate direction w, bias b: adds sigmoid(w · rms(h_t) + b) · v, h_t = the block's output before the addition, RMS-normalised without a learned scale; w = b = 0 at the start (gate 0.5) | 184,356 |
  | K | prefix: 4 key/value slots per layer (8 KV heads × 128), stored after k-norm and rotation, entered as a cache in front of the sequence (prompt positions start at 4); initialised from the model's own keys/values for the first 4 tokens of "Note: the following is general information." | 294,912 |

  All 36 layers (inherited from experiments 20–26c; all layers beat 8 on Qwen2.5-1.5B in experiment 20, never tested
  on Qwen3).
- **Training data** (unchanged from 26/26c): pairs 1–10 per passage, written by Qwen3-4B from the passage (experiment
  25), without knowledge of the test questions; PRAG's prompt without the passage and without the trailing blank. Plus
  the passage text, and 20 general PopQA questions per passage (26c's `protect.json`, disjoint from the test rows).
- **Loss, per step one padded batch:** L = L_example + 1.0 · mean of 2 KL_general.
  - L_example on a pair: KL from the unchanged model *with the passage in its prompt* at the teacher's answer tokens
    plus cross-entropy on the end token (experiment 26's `kd`); on the passage text: cross-entropy on every token after
    the first (`kd_text`).
  - KL_general: KL from the unchanged model *without* the passage, at its own greedy answer (`exp27_teacher.py`, up to
    48 tokens, kept whole) and at the position after the answer. This replaces 26c's end-token cross-entropy after an
    answer cut at the first sentence, which also trained "stop talking".
  - 20 epochs over the 11 examples = 220 steps per passage; AdamW (default weight decay 0.01); lr 1e-2 for V, S, G
    (inherited); K's lr chosen on the 4 smoke passages from 1e-3 / 1e-2 by the mean last-epoch training loss: 1e-2
    (0.033 against 0.363). Answered at epoch 20.
- **Test sets and scoring** as 26b/26c: wiki2026 asked by pairs 1–10 (249) / not asked (50), held-out pairs 11–20 (78),
  never-asked (53), the three untrained groups pooled (181), general = the 365 PopQA questions the unchanged model gets
  right. `contains` (normalised answer as whole words in the 20 tokens) and answer in the first sentence; 5,000
  bootstrap resamples over facts. Conditions: the passage's own item (oracle) and another document's (ctrl_oracle).
- **Answering:** one greedy loop for all four arms (`exp27_common.greedy`), since PRAG's `utils.predict` cannot pass
  K's prefix. Smoke check: for V, S (without span) and G it gave the same text as `utils.predict` on 8 of 8 smoke
  answers each.
- **Baselines reused** (identical test sets and prompt): unchanged model, vectors `kd_text` without protection and the
  PRAG LoRA (experiment 26), the text LoRA (26b), C (fresh LoRA with the same 220-step loss, no protection) and C′
  (26c).

### Decisions made while coding and during the run

1. One greedy answering loop for every arm (needed for K), tied to the old answering by the smoke check above.
2. The general teacher's answers are kept whole (not cut after the first sentence).
3. K's learning-rate check trains the smoke passages for the full 20 epochs per rate.
4. G logs its mean gate on its own pairs and on its protection questions per passage (diagnostic only).
5. AdamW's default weight decay kept (as in all earlier vector runs); for K it pulls towards zero, not towards the
   starting slots.
6. **Found in the outputs:** without the passage the unchanged model rambles: 233 of the 300 general teacher answers
   hit the 48-token cap, 47 start with "not directly provided in the given knowledge". The protection keeps that style,
   so the protected arms answer at greater length ("Lagos. Lagos is the capital of Nigeria."). Scores in 20 tokens and
   in the first sentence move together (largest gap 0.035, G general 0.953 / 0.918).

## Results

### Share of answers that contain the answer (epoch 20)

| arm | wiki asked (249) | wiki not asked (50) | held-out (78) | never-asked (53) | untrained pooled (181) | general (365) |
|---|---|---|---|---|---|---|
| unchanged model | 0.004 | 0.040 | 0.051 | 0.000 | 0.033 | 1.000 |
| PRAG LoRA (26) | 0.550 | 0.200 | 0.128 | 0.283 | 0.193 | 0.923 |
| text LoRA (26b) | 0.337 | 0.460 | 0.179 | 0.396 | 0.320 | 0.871 |
| C fresh LoRA (26c) | 0.787 | 0.260 | 0.115 | 0.208 | 0.182 | 0.915 |
| C′ (26c) | 0.807 | 0.240 | 0.154 | 0.264 | 0.210 | 0.923 |
| vectors, no protection (26) | 0.671 | 0.180 | 0.090 | 0.132 | 0.127 | 0.458 |
| **V** | 0.687 | 0.200 | 0.103 | 0.170 | 0.149 | 0.800 |
| **S** | 0.635 | 0.120 | 0.103 | 0.151 | 0.122 | 0.885 |
| **G** | 0.711 | 0.220 | 0.154 | 0.170 | 0.177 | **0.953** |
| **K** | 0.655 | 0.160 | 0.103 | 0.189 | 0.144 | 0.904 |

Another document's item: 0.004–0.020 of asked, 0.044–0.072 of untrained questions (unchanged model 0.004 / 0.033).

### Paired differences (contains, 95% bootstrap over facts)

| comparison | wiki asked | untrained pooled | general |
|---|---|---|---|
| V − vectors without protection | +0.016 [−0.044, +0.076] | +0.022 [−0.050, +0.089] | **+0.342 [+0.288, +0.397]** |
| S − V | −0.052 [−0.124, +0.024] | −0.028 [−0.078, +0.022] | +0.085 [+0.044, +0.129] |
| G − V | +0.024 [−0.032, +0.080] | +0.028 [−0.028, +0.084] | **+0.153 [+0.112, +0.195]** |
| K − V | −0.032 [−0.096, +0.036] | **−0.006 [−0.063, +0.052]** | +0.104 [+0.063, +0.148] |
| G − S | +0.076 [+0.004, +0.145] | +0.055 [+0.010, +0.105] | +0.068 [+0.038, +0.099] |
| G − K | +0.056 [−0.012, +0.120] | +0.033 [−0.026, +0.091] | +0.049 [+0.019, +0.082] |
| G − PRAG LoRA | +0.161 [+0.056, +0.265] | −0.017 [−0.080, +0.045] | +0.030 [+0.000, +0.063] |
| G − C (fresh LoRA, same steps) | −0.076 [−0.141, −0.008] | −0.006 [−0.064, +0.052] | +0.038 [+0.008, +0.066] |
| G − C′ | −0.096 [−0.165, −0.032] | −0.033 [−0.093, +0.028] | +0.030 [+0.000, +0.063] |
| K − C | −0.133 [−0.209, −0.056] | −0.039 [−0.100, +0.023] | −0.011 [−0.047, +0.025] |
| K − text LoRA | +0.317 [+0.209, +0.426] | **−0.177 [−0.262, −0.094]** | +0.033 [−0.003, +0.071] |

No arm meets the bar on untrained questions; G − V (+0.028) is the largest difference.

### Gate (G)

Mean gate after training: 0.52 on the passage's own pairs (per passage 0.34–0.85), 0.14 on its protection questions
(per passage median 0.13, at most 0.48).

### What the answers look like (about 20 read per arm)

- **Untrained facts:** all arms guess, often the same wrong answer. "Where did Night 2 of Triplemanía 34 take place?"
  PRAG, V, S, G, K: "Paradise." (gold: Mexico City). "Which organization confirmed … more than 13 civilians …?" V "the
  United Nations", S "ICPR", G "UNOCHA", K "ICRC" (gold: UNAMA). Nothing in K's answers suggests it reads passage
  content that V lacks.
- **General questions:** "Capital of Nigeria?" V, S, K "Lagos.", G "Abuja."; "Capital of Australia?" V, S "Sydney.", G,
  K "Canberra."; "Mother of Gautama Buddha?" V, S invent names, G, K "Maya.". Wrong general answers that are refusals:
  V 12 of 73, S 3 of 42, G 3 of 17, K 3 of 35.
- **Asked wiki2026 questions:** short and right in all arms ("July 11, 2026.", "$15 million.", "the Top 14.").

### Training

220 steps per passage; V 2,430 s, S 2,664 s, G 2,945 s, K 2,563 s for 81 passages; GPU peak 12.0–12.6 GB. Mean
last-epoch example loss V 0.063, S 0.048, G 0.040, K 0.047. Protection KL at the first step 0.002–0.004 (V, S, G:
the item starts at zero; the remainder is padding and batch numerics) and 0.016–0.018 (K: the neutral prefix); at the
last step 0.04–0.06 (V, S), 0.008–0.012 (G), 0.02–0.03 (K).

## Interpretation

- **(b) A question-dependent read does not store untrained facts here.** K, which the question reads through
  attention in every layer, answers untrained questions no better than fixed vectors (−0.006, interval ±0.06), and
  all four formats stay far below the text LoRA (K −0.18). Trained on question–answer pairs, every format tested so far
  (vectors, span-only, gated, prefix, and the LoRAs C and C′) stores answers to the asked questions and little beyond
  them; only training on the passage text (the text LoRA) reached untrained facts. The limit is the training signal,
  not the format. Stage A (larger models) does not run.
- **(a) The side effects can be learned away.** Protection alone recovers +0.34 of general questions; a gate learned
  with it recovers another +0.15, to 0.953, slightly above the PRAG LoRA, while answering +0.16 more asked questions
  than the PRAG LoRA. The gate opens on its own questions (mean 0.52) and mostly stays shut on unrelated ones (0.14). S helps
  less (+0.085) and costs some asked accuracy; K +0.10.
- **But a LoRA with the same training still does the job better:** G − C is −0.08 on asked questions, −0.01 on
  untrained and only +0.04 on general. A gated vector set is a well-behaved, 14× smaller store of answers to asked
  questions, not a better one.
- **Limits:** one seed, one size; learning rates inherited (V, S, G) or chosen by training loss (K); k = 4 slots only;
  the general test questions come from the same PopQA templates as the protection questions, so the gate may have
  learned "shut on PopQA-style questions" rather than "shut on other topics"; the protection preserves the unchanged
  model's long answers (decision 6).

## What we investigate next

- The text LoRA is the only store of untrained facts so far, and TGQ (26c) kept most of them while adding the asked
  gain. Missing control: the text LoRA trained further on pairs 1–10 with protection (C′ for the text LoRA), against
  TGQ and a gated variant on the text LoRA.
- A test of the gate on questions in another style than the protection questions (other datasets, other passages'
  questions) before G is used anywhere.

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt`.
- `outputs/eval/`: answers of V, S, G, K (epoch 20, own and another document's item; general: own).
- `outputs/base/`: copies of experiments 26 (unchanged model, vectors `kd_text`, PRAG LoRA), 26b (text LoRA) and 26c
  (C, C′) answers.
- `outputs/data/`: test sets, training pairs and teacher answers, `protect.json`, `teacher_general.json`.
- `outputs/smoke/`: smoke answers (V, S, G 2 epochs with the answering check; K epoch 20 of the chosen lr), `K_lr.txt`.
- `outputs/train/`: per-arm training records (loss parts, last-epoch loss and G's gate per passage, seconds, GPU peak).
- `outputs/logs/`: the 5 Slurm logs.
