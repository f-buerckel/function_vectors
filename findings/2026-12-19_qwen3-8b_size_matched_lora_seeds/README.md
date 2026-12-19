# LoRAs as small as the gated vectors, and three seeds of every arm, Qwen3-8B (experiment 30, 2026-12-18/19)

**Branch `document-interventions`, code `prag_comparison/exp30_*` (on top of `exp28_*`).** Experiment 28 found that
gated vectors (G) match a LoRA trained with the same loss and protection (CG) on general questions and trail it by
0.084 on asked questions, with 12× fewer numbers per passage. Two questions:

- **(a)** Does G's size advantage hold against a LoRA with as many numbers? If a size-matched LoRA reaches about CG on
  asked questions, G's only advantage is gone; if it falls well below G, gated vectors are the better format at equal
  size.
- **(b)** How much do the results move from run to run, and is G − CG larger than that?

Design brief approved by the user on 2026-12-18 (in the chat), with L1 and L2 both run and the seed definition below
confirmed.

## Reproduce

- **Code:** commit `a5873721cf295b8328a0541d113842d746bbd7cc` (branch `document-interventions`). The md5 sums in all
  logs match the committed `exp30_train.py` (`c3afed6…`), `exp30_init.py` (`df4fe1b…`), `exp30_steps.sh` (`0a89d59…`),
  `exp28_eval.py` (`a91f605…`), `exp28_common.py` (`4bd40c1…`), `exp27_common.py` (`339469b…`).
- **Data:** experiment 28's `$WORK/exp28/qwen3-8b/data` (pairs 1–10 written by Qwen3-4B, the 8B's teachers, test
  sets, 418 general questions), read only; copies in `outputs/data/`.
- **Command** (Galvani): `bash prag_comparison/exp30_submit.sh` (13 jobs: init; lr L1 and lr L2 after it; L1 and L2
  seeds 0–2 after their lr job; CG seeds 1–2 after init; G seeds 1–2 at once).
- **Environment:** NVIDIA A100 40 GB; `q3` venv as experiment 28 (python 3.10, torch 2.1.0+cu121, transformers
  4.51.3); bfloat16 model, float32 trained parameters; thinking off; greedy, 40 new tokens.
- **Runtime:** 13.67 GPU-hours including the failed jobs (estimate in the brief about 16). Per arm job (training and
  answering): G 4,887–5,166 s, CG 5,601–5,656 s, L1 4,696–4,812 s, L2 3,815–3,952 s; init 51 s, lr L1 804 s, lr L2
  634 s. Peak 22.1 GB.
- **Interruption:** all 8 LoRA arm jobs of the first submission (CG s1–2, L1 s0–2, L2 s0–2) failed within 27–205 s
  with CUDA errors (`unrecognized error code`, `CUBLAS_STATUS_INTERNAL_ERROR`), all on node `galvani-cn228`, one after
  the other; the same code ran on other nodes (lr jobs, G). The user resubmitted the 8 jobs with
  `--exclude=galvani-cn228`; all finished with rc=0 on `cn233`/`cn234`. Steps already done were skipped (L2 s2's smoke).
- Trained items stay on `$WORK/exp30/qwen3-8b/items` (not copied; `outputs/train/` holds the training records).

## Setup

- **Model and stored unit** as experiment 28: Qwen3-8B, one item per passage (81), trained from its start, one
  passage at a time, nothing merged; every question is answered with the item of its own passage.

  | arm | item | numbers per passage | lr |
  |---|---|---|---|
  | G | gated vectors (experiment 27/28), all 36 layers | 294,948 | 1e-2 (inherited) |
  | CG | PRAG's LoRA: rank 2, alpha 32, `down/gate/up_proj`, all 36 layers | 3,538,944 | 3e-4 (inherited) |
  | **L1** | LoRA rank 1, alpha 16, `o_proj` in all 36 layers | 294,912 | 3e-4 (chosen, below) |
  | **L2** | PRAG's modules and rank (2, alpha 32), only layers 9, 18, 27 | 294,912 | 3e-4 (chosen, below) |

  L1 writes into the residual stream after attention in every layer, scaled by a linear read of the attention output:
  structurally the closest LoRA to G. L2 stays with PRAG's modules and gives up layers.
- **Training data, loss, steps (every arm, as CG in experiment 28):** pairs 1–10 per passage (Qwen3-4B) plus the
  passage text; per step one example plus 2 general protection questions; L = L_example + 1.0 · mean KL_general
  (pair: KL from the 8B with the passage at its answer tokens + end-token cross-entropy; text: cross-entropy; general:
  KL from the 8B without passage at its whole answer and the position after it); 20 epochs × 11 examples = 220 steps,
  AdamW.
- **Seeds:** experiment 28's training is fully deterministic (fixed example order, fixed protection order, fixed
  starting weights), so its runs are **seed 0** of G and CG. A seed s ≥ 1 shuffles the passage's 11 examples anew every
  epoch and the order of its protection questions once (`random.Random(f"{s}-{passage}")`), and gives a LoRA new
  starting weights (PEFT's default: A random, B zero; torch seed s, made by `exp30_init.py`). G starts at zero, so for
  G the seed acts through the order only. L1 and L2 seed 0: fixed order, starting weights from torch seed 42 (as
  PRAG's). Runs: G s1–2, CG s1–2, L1 s0–2, L2 s0–2.
- **Learning rate of L1 and L2:** 3e-4, 1e-3, 3e-3 on the 7 smoke passages (the smoke set's 4 own and 3 control
  passages), seed 0, 20 epochs with protection; the lowest mean last-epoch example loss wins. Both picked 3e-4; the
  larger rates diverge (L1 0.018 / 0.234 / 5.08, L2 0.015 / 0.479 / 3.93).
- **Test sets and scoring** as experiment 28: wiki2026 asked by pairs 1–10 (249) / not asked (50), held-out pairs
  11–20 (78), never-asked (53), untrained pooled (181), general 418; `contains` in 20 tokens (main) and 40 tokens;
  own and another document's item. Comparisons across arms on the **seed mean** per question (the mean of the three
  seeds' 0/1), bootstrap over facts (5,000 resamples); per-seed comparisons as a check.
- **Baselines** (experiment 28, same test sets): unchanged model, passage in prompt (20 tokens only), C (fresh LoRA
  without protection, seed 0).

### Decisions made while coding and during the run

1. L2's layers 9, 18, 27: evenly spread over the 36 layers, picked by hand (no measurement behind it).
2. 7 smoke passages for the learning-rate choice, not 4 as written in the brief: the smoke set includes the 3 control
   documents' passages.
3. Only the epoch-20 snapshot is saved (experiment 28 saved 10 and 20; only 20 was answered).
4. L1/L2 seed 0 starting weights with torch seed 42 (as PRAG's), seeds 1–2 with torch seeds 1–2; CG seed 0 is
   experiment 28's run (PRAG's starting weights), not made again.
5. During the run: the 8 failed jobs were resubmitted with node `galvani-cn228` excluded (user's action, no design
  change).

## Results

### Share of answers that contain the answer, mean over seeds 0–2 (range over seeds)

20 tokens (main):

| arm | numbers per passage | wiki asked (249) | untrained pooled (181) | general (418) |
|---|---|---|---|---|
| unchanged model | — | 0.008 | 0.066 | 1.000 |
| passage in prompt | — | 0.880 | 0.801 | — |
| C (seed 0, exp 28) | 3,538,944 | 0.727 | 0.166 | 0.902 |
| G | 294,948 | 0.620 (0.606–0.631) | 0.193 (0.193–0.193) | 0.958 (0.952–0.962) |
| CG | 3,538,944 | **0.711** (0.691–0.727) | 0.193 (0.171–0.232) | 0.954 (0.952–0.957) |
| **L1** | 294,912 | 0.648 (0.643–0.651) | **0.236** (0.215–0.249) | **0.972** (0.967–0.978) |
| **L2** | 294,912 | 0.645 (0.618–0.679) | 0.201 (0.193–0.210) | 0.970 (0.964–0.976) |

40 tokens: G 0.712 / 0.225 / 0.985, CG 0.801 / 0.241 / 0.985, L1 0.731 / 0.267 / 0.986, L2 0.734 / 0.227 / 0.987
(asked / untrained / general). Another document's item: asked 0.007–0.008, untrained 0.077–0.090 for every arm.
Per-seed shares of all groups: `outputs/tables.txt`.

### Paired differences on the seed mean (20 tokens, 95% bootstrap over facts)

| comparison | wiki asked | untrained pooled | general |
|---|---|---|---|
| L1 − G | +0.028 [−0.013, +0.070] | **+0.042 [+0.007, +0.081]** | +0.014 [+0.000, +0.030] |
| L2 − G | +0.025 [−0.019, +0.070] | +0.007 [−0.026, +0.041] | +0.012 [−0.001, +0.026] |
| L1 − CG | **−0.063 [−0.104, −0.021]** | +0.042 [+0.002, +0.083] | +0.018 [+0.002, +0.034] |
| L2 − CG | **−0.066 [−0.107, −0.024]** | +0.007 [−0.027, +0.042] | +0.016 [+0.002, +0.031] |
| G − CG | **−0.091 [−0.145, −0.037]** | +0.000 [−0.037, +0.036] | +0.004 [−0.010, +0.017] |
| L1 − L2 | +0.003 [−0.032, +0.036] | +0.035 [+0.002, +0.070] | +0.002 [−0.008, +0.013] |

At 40 tokens: L1 − G +0.019 [−0.020, +0.059] / +0.042 [+0.006, +0.081] / +0.002; G − CG −0.088 [−0.142, −0.036] /
−0.017 / +0.000.

Per seed: G − CG on asked −0.084, −0.092, −0.096 (each interval excludes 0); L1 − G on asked +0.044, +0.020, +0.020
(each includes 0).

### Run-to-run spread

- Seed against seed within an arm (20 tokens): asked differences −0.060 to +0.040 (only L2 s2 − s1, −0.060
  [−0.108, −0.016], excludes 0); general −0.012 to +0.005; untrained up to −0.061 (CG s2 − s1).
- Asked questions right in all 3 / 1–2 / none of the seeds: G 122 / 62 / 65, CG 148 / 53 / 48, L1 134 / 52 / 63,
  L2 136 / 48 / 65. A seed changes which questions succeed more than how many.
- G's gate is the same in every seed: own pairs 0.49–0.52, protection questions 0.09–0.10.

### What the answers look like (about 10 read per new arm, plus the cases below)

- L1 and L2 answer like G and CG: right answers short (": Anutin Charnvirakul.", " 14 matches."), wrong ones
  mix-ups or preambles cut off at 20 tokens (" that the annual Copa Bardahl at Triplemanía 34 in 2026 had"); wrong
  general answers the better-known neighbour (" La Paz." for Sucre) or cut off. Every protected arm answers general
  questions at length (mean 33–34 tokens, 262–292 of 418 reach 40); refusals among wrong general answers 0–3 per run.
- L1's edge on untrained questions comes mostly from questions that only some seeds get right: 4 held-out or
  never-asked questions are right in ≥ 2 L1 seeds and in no G seed ("special forces", "airstrike", "cloud
  customers", "academic and industry researchers"), none the other way.

### Training

L1 2,675–2,757 s, L2 2,094–2,124 s, G 2,928–3,047 s, CG 3,238–3,307 s for 81 passages; mean last-epoch example
loss L1 0.022–0.028, L2 0.018–0.020, G 0.025–0.033, CG 0.012–0.015. Smoke answering check against `utils.predict`:
8 of 8 identical for every new run.

## Interpretation

- **At equal size, gated vectors are not the better format.** Both LoRAs with as many numbers as G match or slightly
  exceed it on every group (asked +0.03, general +0.01, both intervals reaching 0; L1 untrained +0.04, interval above
  0). G's size advantage over CG in experiment 28 was a property of size, not of steering vectors: a LoRA of G's size
  has it too.
- **Size costs a little on asked questions and nothing elsewhere.** The 12× smaller LoRAs trail CG by 0.06–0.07 on
  asked questions and are level or slightly better on general questions. Where the numbers sit (residual-stream
  vectors with a gate, a rank-1 `o_proj` LoRA in every layer, or a rank-2 MLP LoRA in three layers) matters less
  than how many there are.
- **G − CG is real:** −0.091 [−0.145, −0.037] on the seed mean, −0.084 to −0.096 in each seed.
- **Untrained facts:** every format stays at 0.19–0.24 (another document's item 0.08–0.09); L1's +0.04 over G is the
  largest gap and rests on a handful of questions. No question–answer-trained store reaches the 4B text LoRA's 0.320.
- **Run-to-run spread is small:** asked shares move by at most 0.06 between seeds, general by at most 0.012. Single
  seeds were enough for the large differences in experiments 26–28; differences below about 0.05 need several seeds.
- **Limits:** three seeds; Qwen3-8B only; learning rates inherited (G, CG) or chosen by training loss (L1, L2); L2's
  layers picked by hand; one size point (≈ 295k numbers); the general questions share their PopQA templates with the
  protection questions; the passage-in-prompt baseline is cut off at 20 tokens.

## What we investigate next

- For the write-up: gated vectors are a working, compact store of the asked facts but have no advantage over a LoRA of
  the same size; no question–answer-trained format stores untrained facts. The text LoRA (26b) remains the only store
  that does.
- Still open: the control for TGQ (text LoRA trained further with protection); G's gate on questions in another style
  than its protection questions; experiment 29 (combining several passages' items at answer time).

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt`.
- `outputs/eval/`: answers of G s1–2, CG s1–2, L1 s0–2, L2 s0–2 (own and another document's item; general: own).
- `outputs/base/`: experiment 28's answers (G, CG, C seed 0; unchanged model; passage in prompt).
- `outputs/data/`: experiment 28's test sets, training pairs and teachers.
- `outputs/train/`: training records of all 12 runs (seed 0 of G and CG from experiment 28).
- `outputs/lr/`: the learning-rate choice (`L1.json`, `L2.json`) and its 6 training records.
- `outputs/smoke/`: smoke answers with the answering check.
- `outputs/logs/`: all 21 Slurm logs, including the 8 failed first attempts.
