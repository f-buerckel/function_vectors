# Gated vectors against a LoRA with the same loss and protection, Qwen3-8B (experiment 28, 2026-12-18)

**Branch `document-interventions`, code `prag_comparison/exp28_*`.** In experiment 27 (Qwen3-4B) gated vectors (G)
answered general questions better than every LoRA (0.953 against 0.915 for a fresh LoRA C), but every LoRA there was
trained without the protection term that G had. Question: is G's profile a property of the gated vectors, or of the
protection? The deciding control is CG, a LoRA trained with exactly G's loss and protection, never run on 4B. Run on
Qwen3-8B, so that a positive result could go on to 32B.

Reading fixed in the brief (approved by the user on 2026-12-18, in the chat): G − CG ≥ 0 on general and within about
−0.10 on asked → G's profile holds and 32B (~19 GPU-hours) is worth it; CG matching G on general → G's 4B edge was the
protection, and only G's size remains as its advantage.

## Reproduce

- **Code:** commit `1a4a8c1a30cfb448224bec60e2352ff6284bbf16` (branch `document-interventions`). The md5 sums in all 4
  logs match the committed `exp28_train.py` (`bd78383…`), `exp28_eval.py` (`a91f605…`), `exp28_steps.sh` (`dd39cc7…`),
  `exp28_common.py` (`4bd40c1…`), `exp27_common.py` (`339469b…`), `exp26_teacher.py` (`4b5c5fd…`),
  `exp27_teacher.py` (`46c2f1b…`), `exp23_run.py` (`1b80fa7…`).
- **Data:** `dataset_files/knowledge/wiki2026/exp26/` (pairs 1–10 written by Qwen3-4B, wiki2026, held-out 78,
  never-asked 53, 600 PopQA rows, smoke) and experiment 26c's `protect.json`; copies with the 8B teachers in
  `outputs/data/`.
- **Command** (Galvani): `bash prag_comparison/exp28_submit.sh` (job `setup`, then arms G, C, CG after it).
- **Environment:** NVIDIA A100 40 GB; `q3` venv (python 3.10, torch 2.1.0+cu121, transformers 4.51.3); bfloat16
  model, float32 trained parameters; thinking off; greedy, 40 new tokens.
- **Runtime:** 5.45 GPU-hours (setup 3,984 s, G 5,034 s, C 4,923 s, CG 5,688 s per job, training and answering;
  estimate in the brief about 6.5). Peak 22.1 GB. No interruptions, all jobs rc=0. Trained items stay on
  `$WORK/exp28/qwen3-8b/items` (not copied; `outputs/train/` holds the training records).

## Setup

- **Model:** Qwen3-8B. **Stored unit:** one item per passage (81), trained from its start, one passage at a time;
  nothing merged at answer time. Every question is answered with the item of the passage that holds its answer
  (no retrieval).

  | arm | item | numbers per passage |
  |---|---|---|
  | G | experiment 27's gated vectors: per layer vector v, gate direction w, bias b, adds sigmoid(w · rms(h_t) + b) · v after every block, all 36 layers | 294,948 |
  | C | LoRA from PRAG's starting weights for the 8B (rank 2, alpha 32, PRAG's target modules), no protection | 3,538,944 |
  | CG | the same LoRA with G's protection term | 3,538,944 |

- **Training data (inherited from 26/27):** pairs 1–10 per passage written by **Qwen3-4B** (experiment 25), without
  knowledge of the test questions, plus the passage text, plus 20 general PopQA questions per passage for protection
  (26c's `protect.json`). The 4B's pairs are used on purpose, so that "asked" means the same questions as in 26–27.
- **Loss (experiment 27's, every arm):** per step one example plus 2 general questions, L = L_example + λ · mean KL_general.
  - pair: KL from the unchanged **8B with the passage in its prompt** at its answer tokens (cut after the first
    sentence) plus cross-entropy on the end token; passage text: cross-entropy on every token after the first.
  - KL_general: KL from the unchanged **8B without passage** at its own greedy answer (up to 48 tokens, kept whole) and
    the position after it. λ = 1 for G and CG, 0 for C.
  - 20 epochs × 11 examples = 220 steps per passage, AdamW; lr 1e-2 for G, 3e-4 for C and CG (both inherited, not tuned
    on 8B).
- **Teachers (made by the setup job):** the 8B's answers with the passage contain the pair's answer in 624 of 810
  cases (4B in 26/27: 621); its general answers hit the 48-token cap in 255 of 300 and start with "not …" in 24.
- **Test sets and scoring** as 26–27: wiki2026 asked by pairs 1–10 (249) / not asked (50), held-out pairs 11–20 (78),
  never-asked (53), the three untrained groups pooled (181). General: the 600 PopQA rows of experiment 26, of which the
  unchanged 8B gets **418** right; only these are scored. `contains` (normalised answer as whole words); answers are
  generated to 40 tokens and scored in the first 20 (main, comparable to 22–27) and in all 40 (check for answers cut
  off by a preamble). 5,000 bootstrap resamples over facts. Conditions: own item, and another document's item.
- **Baselines:** the unchanged 8B and the 8B with the passage in the prompt (both scored at 20 tokens only).
- **Answering:** experiment 27's greedy loop (with PEFT for C/CG); smoke check against PRAG's `utils.predict`: 8 of 8
  identical for each arm.

### Decisions made while coding and during the run

1. "Asked" is defined by the 4B's pairs (training input), not by pairs the 8B would write.
2. The general test set is the subset of the 600 PopQA rows the unchanged 8B answers (418). `progress.md`'s plan said
   "the 600 PopQA rows the unchanged 8B gets right"; meant was this subset, as in the code.
3. The baseline with the passage in the prompt reuses experiment 23's `ceiling` step, which scores 20 tokens only (no
   40-token score). Found in the outputs: 33 of its 34 wrong wiki2026 answers are cut off after a preamble
   (": The 2026 wrestling livestream Ola de Calor was held on Sunday,"), so 0.880 understates it.

## Results

### Share of answers that contain the answer

20 tokens (main):

| arm | wiki asked (249) | wiki not asked (50) | held-out (78) | never-asked (53) | untrained pooled (181) | general (418) |
|---|---|---|---|---|---|---|
| unchanged model | 0.008 | 0.080 | 0.051 | 0.075 | 0.066 | 1.000 |
| passage in prompt | 0.880 | 0.920 | 0.679 | 0.868 | 0.801 | — |
| **G** gated vectors | 0.606 | 0.260 | 0.115 | 0.245 | 0.193 | **0.962** |
| **C** LoRA | **0.727** | 0.180 | 0.128 | 0.208 | 0.166 | 0.902 |
| **CG** LoRA + protection | 0.691 | 0.220 | 0.103 | 0.245 | 0.177 | 0.952 |

40 tokens: G 0.711 / 0.210 / 0.983, C 0.799 / 0.232 / 0.911, CG 0.779 / 0.238 / 0.981 (asked / untrained pooled /
general). Another document's item: asked 0.000–0.008, untrained pooled 0.066–0.099.

### Paired differences (contains in 20 tokens, 95% bootstrap over facts)

| comparison | wiki asked | untrained pooled | general |
|---|---|---|---|
| **G − CG** | **−0.084 [−0.153, −0.008]** | +0.017 [−0.041, +0.074] | **+0.010 [−0.007, +0.026]** |
| G − C | −0.120 [−0.193, −0.052] | +0.028 [−0.036, +0.093] | +0.060 [+0.029, +0.091] |
| CG − C | −0.036 [−0.096, +0.020] | +0.011 [−0.034, +0.060] | +0.050 [+0.019, +0.081] |
| G − G other doc | +0.598 [+0.514, +0.683] | +0.094 [+0.039, +0.154] | — |
| CG − CG other doc | +0.683 [+0.594, +0.771] | +0.077 [+0.022, +0.134] | — |

At 40 tokens: G − CG −0.068 [−0.137, +0.004] (asked), −0.028 [−0.090, +0.032] (untrained), +0.002 [−0.010, +0.014]
(general).

### Gate (G)

Mean gate after training: 0.50 on the passage's own pairs (per passage 0.33–0.70), 0.09 on its protection questions
(median 0.08, at most 0.44). On 4B: 0.52 and 0.14.

### What the answers look like

Wrong answers sorted by a heuristic on the first sentence (refusal / shares a word with the gold answer / another
trained answer of the passage / another term of the passage / other), about 5 read per category:

| group | arm | wrong | refusal | near miss | trained answer | passage term | other |
|---|---|---|---|---|---|---|---|
| asked | G | 98 | 3 | 29 | 15 | 16 | 35 |
| asked | C | 68 | 4 | 16 | 23 | 4 | 21 |
| asked | CG | 77 | 3 | 17 | 23 | 6 | 28 |
| untrained | unchanged | 169 | 62 | 11 | 0 | 13 | 83 |
| untrained | G | 146 | 4 | 19 | 38 | 14 | 71 |
| untrained | CG | 149 | 6 | 19 | 57 | 19 | 48 |
| general | G | 16 | 1 | 8 | 0 | 0 | 7 |
| general | C | 41 | 8 | 14 | 2 | 1 | 16 |
| general | CG | 20 | 1 | 9 | 0 | 0 | 10 |

- **Asked, G wrong and CG right (40 questions; 19 the other way):** mostly wrong details, not cut-offs (8 of the 40
  are right at 40 tokens): "4.75 stars" → G "3.5 stars."; "Bordeaux Bègles" → G "**Leinster**."; "6" → G "**8
  players**."; CG gets these right.
- **Untrained:** as on 4B, the trained arms stop refusing (unchanged model 62 refusals, arms 4–7) and guess, often with
  another trained answer of the passage (G 38, CG 57).
- **General:** no passage content leaks into the answers of any arm. G's and CG's answers are long (mean 33 tokens,
  266 and 292 of 418 reach 40), C's short (10 tokens, 15 at 40): the protection keeps the unchanged model's rambling
  style without the passage (as in 27). C's wrong general answers include 8 refusals.

### Training

220 steps per passage; G 2,997 s, C 3,160 s, CG 3,278 s for 81 passages; GPU peak 21.4 / 17.8 / 22.1 GB. Mean
last-epoch example loss G 0.025, C 0.011, CG 0.015.

## Interpretation

- **CG matches G on general questions** (+0.010, interval −0.007 to +0.026), and the protection alone lifts the LoRA
  by +0.050 (CG − C). G's edge over the LoRAs on 4B came from the protection, not from gated vectors.
- **On asked questions G is a little worse than the same-trained LoRA** (−0.084, interval excluding 0 at 20 tokens,
  −0.068 just including 0 at 40). The losses are wrong details, so the LoRA stores the answers more precisely.
- **Untrained facts:** no arm learns them, as on 4B (G 0.193 here, 0.177 on 4B); over another document's item the gain
  is +0.08 to +0.09. The larger model does not change this.
- **Net:** with the same training, gated vectors reach the LoRA's general behaviour and about 88% of its share on
  asked questions (0.606 against 0.691) with 12.0× fewer numbers per passage. Both readings of the brief apply
  formally (G − CG ≥ 0 on general and within −0.10 on asked; CG matches G on general). Since gated vectors do not do
  more than a LoRA with the same training, 32B would only test whether this parity holds at that size.
- **Limits:** one seed; learning rates inherited from 4B, not tuned on 8B; the size comparison is against PRAG's
  rank-2 LoRA on all target modules, not against the smallest LoRA that does the job; the general test questions come
  from the same PopQA templates as the protection questions; the baseline with the passage in the prompt is cut off
  at 20 tokens.

## What we investigate next

- A LoRA with about as many numbers as G (~300k, for example rank 1 on fewer modules or layers), trained like CG:
  whether G's size advantage survives a size-matched LoRA.
- Two more seeds of G and CG, before the 0.08 gap on asked questions goes into a table.
- 32B: not planned for now (the user's decision).
- Still open from 27: the control for TGQ (text LoRA trained further with protection); G's gate on questions in another
  style than its protection questions.

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt`.
- `outputs/eval/`: answers of G, C, CG (own and another document's item; general: own), unchanged model (`none_*`),
  passage in prompt (`ceiling_*`).
- `outputs/data/`: test sets, training pairs, 8B teachers (`teacher_q10.json`, `teacher_general.json`), `protect.json`,
  `general_known.json` (418 rows).
- `outputs/train/`: per-arm training records (loss parts, last-epoch loss and G's gate per passage, seconds, GPU peak).
- `outputs/smoke/`: smoke answers (2 epochs, 4 passages) with the answering check.
- `outputs/logs/`: the 4 Slurm logs.
