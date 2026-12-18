# Vector losses on 10 pairs, tested on held-out pairs and never-asked facts, Qwen3-4B (experiment 26, 2026-12-15)

**Branch `document-interventions`, code `prag_comparison/exp26_*`.** Experiment 25 found that more training pairs
raise the vectors on asked questions, but they still answer almost nothing that no pair asks. Question: does any of
four losses (answer cross-entropy, plus the passage text, distillation from the model that sees the passage, both)
teach the vectors facts of the passage beyond the trained pairs? Compared with PRAG's LoRA on the same pairs.

Written up on 2026-12-18, after experiments 26b, 26c and 27 had used its outputs as baselines (their READMEs
recompute these numbers from copies). The held-out set was filtered by hand from 106 to 78 questions after the run
(commit `432483a`); all numbers here use the 78.

## Reproduce

- **Code:** commit `dd5a2c979a92a3ced20d81f4dd7e58eb81345484` (branch `document-interventions`). The md5 sums in all
  6 logs match that commit's `exp26_train.py` (`beb764a…`), `exp26_teacher.py` (`4b5c5fd…`), `exp23_run.py`
  (`1b80fa7…`) and `exp26_prepare.py` (`0effa6d…`; changed later by the held-out filter, which does not affect the
  run's answers, only which of them are counted).
- **Data:** `dataset_files/knowledge/wiki2026/exp26/` (training pairs 1–10 per passage, written by Qwen3-4B from the
  passage in experiment 25; wiki2026 299; held-out pairs 11–20; never-asked 53; 600 PopQA; smoke); copies of the
  filtered sets, the teacher answers and `general_known.json` in `outputs/data/`.
- **Command** (Galvani): `bash prag_comparison/exp26_submit.sh` (job `gen`, then `vec ce|ce_text|kd|kd_text` and
  `lora`).
- **Environment:** NVIDIA A100 40 GB; `q3` venv (python 3.10, torch 2.1.0+cu121, transformers 4.51.3); bfloat16
  model, float32 vectors and LoRA weights; thinking off; greedy, 20 new tokens; PRAG's answering prompt without the
  trailing blank (experiment 23).
- **Runtime:** 3.5 GPU-hours (gen 3,089 s, ce 1,052 s, ce_text 1,357 s, kd 1,368 s, kd_text 1,637 s, lora 4,082 s).
  No interruptions. Vectors and LoRAs stay on `$WORK/exp26` (not copied).

## Setup

- **Stored unit:** one passage (81 evidence passages). Vectors: one per layer, all 36 layers × 2,560 = 92,160 numbers,
  added to the residual stream at every position (inherited from experiments 20–25). LoRA: PRAG's, rank 2, alpha 32,
  gate/up/down_proj, 2,654,208 numbers, PRAG's starting weights (seed 42). Nothing merged at answer time.
- **Training data:** pairs 1–10 per passage, without the passage in the prompt (PRAG's prompt minus the trailing
  blank). Every question example ends with the end-of-turn token, which is in the loss.
- **Losses (vectors; AdamW from zero, lr 1e-2, 20 epochs, snapshots 10 and 20):**
  - `ce`: cross-entropy on "The answer is <answer>." and the end token;
  - `ce_text`: `ce` plus the passage text as one more example per epoch (no chat template, every token after the first);
  - `kd`: distillation on the teacher's own answer: the unchanged model *with the passage in its prompt* answers each
    training question greedily, cut after the first sentence (`exp26_teacher.py`; 733 of 810 answers cut, 621 contain
    the pair's answer). Student: the question without the passage, then the teacher's tokens and the end token. Loss:
    KL(teacher ‖ student) at each teacher token plus cross-entropy on the end token. The pair's own answer is not used;
  - `kd_text`: `kd` plus the passage text as in `ce_text`.
- **PRAG's LoRA:** PRAG's recipe on pairs 1–10 (`exp22_run.py train --arm lora`), lr 3e-4, snapshots after 5 and 10
  epochs. The number of examples per epoch was assumed ("15 × 10 epochs") in 26b and is not verified.
- **Test sets:** wiki2026 (299 questions, 100 facts × ~3 phrasings, written from Wikipedia in experiment 22), split by
  whether one of the passage's pairs 1–10 asks the fact (answer of a pair contains the test answer): asked 249, not
  asked 50; held-out pairs 11–20 (78, same generator run as the training pairs); never-asked (53, hand-filtered facts
  no pair asks); the three untrained groups pooled (181); general: the 365 of 600 PopQA questions the unchanged model
  answers.
- **Scoring:** normalised answer as whole words in the 20 tokens (`contains`), and answer in the first sentence. 95%
  intervals: 5,000 bootstrap resamples over facts. Conditions: the passage's own item and another document's
  (`ctrl_oracle`).

## Results

### Share of answers that contain the answer

| arm | wiki asked (249) | wiki not asked (50) | held-out (78) | never-asked (53) | untrained pooled (181) | general (365) |
|---|---|---|---|---|---|---|
| unchanged model | 0.004 | 0.040 | 0.051 | 0.000 | 0.033 | 1.000 |
| passage in prompt | 0.964 | 0.960 | 0.769 | 0.792 | 0.829 | — |
| vectors `ce` ep20 | 0.554 | 0.060 | 0.038 | 0.038 | 0.044 | 0.447 |
| vectors `ce_text` ep20 | 0.679 | 0.180 | 0.013 | 0.057 | 0.072 | 0.449 |
| vectors `kd` ep20 | 0.671 | 0.160 | 0.064 | 0.113 | 0.105 | 0.455 |
| vectors `kd_text` ep20 | 0.671 | 0.180 | 0.090 | 0.132 | 0.127 | 0.458 |
| PRAG LoRA ep5 | 0.518 | 0.260 | 0.115 | 0.245 | 0.193 | — |
| PRAG LoRA ep10 | 0.550 | 0.200 | 0.128 | 0.283 | 0.193 | 0.923 |

Epoch 10 of the vectors is 0.02–0.09 lower than epoch 20 on asked questions and within 0.04 on the untrained pool.
With another document's vectors: 0.004–0.016 of asked, 0.006–0.017 of untrained questions; another document's LoRA:
0.024 / 0.077. Full table, first-sentence scores and epoch 10: `outputs/tables.txt`.

### Paired differences (contains, 95% bootstrap over facts)

| comparison | wiki asked | held-out | never-asked | untrained pooled | general |
|---|---|---|---|---|---|
| `kd_text` − `ce` | +0.116 [+0.024, +0.209] | +0.051 [−0.013, +0.128] | +0.094 [+0.019, +0.170] | +0.083 [+0.033, +0.136] | +0.011 [−0.041, +0.066] |
| `kd` − `ce` | +0.116 [+0.028, +0.205] | +0.026 [−0.038, +0.103] | +0.075 [+0.000, +0.170] | +0.061 [+0.006, +0.119] | +0.008 [−0.049, +0.066] |
| `ce_text` − `ce` | +0.124 [+0.040, +0.205] | −0.026 [−0.064, +0.000] | +0.019 [−0.057, +0.094] | +0.028 [−0.021, +0.080] | +0.003 [−0.052, +0.055] |
| `kd_text` − unchanged | +0.667 [+0.582, +0.743] | +0.038 [−0.026, +0.103] | +0.132 [+0.057, +0.226] | +0.094 [+0.042, +0.151] | −0.542 [−0.595, −0.493] |
| PRAG LoRA ep10 − `kd_text` | −0.120 [−0.229, −0.016] | +0.038 [−0.051, +0.141] | +0.151 [+0.019, +0.283] | +0.066 [−0.011, +0.141] | +0.466 [+0.414, +0.518] |
| PRAG LoRA ep10 − unchanged | +0.546 [+0.454, +0.635] | +0.077 [+0.000, +0.154] | +0.283 [+0.170, +0.415] | +0.160 [+0.099, +0.223] | −0.077 [−0.104, −0.052] |

### What the answers look like (about 10 read per arm)

- Asked wiki2026 questions: short and right in all vector arms ("Bordeaux Bègles.", "July 11, 2026."), where the
  LoRA sometimes gives a near miss ("July 13, 2026.").
- Untrained facts: all arms guess, often by copying a token of the question or a trained answer ("what 30-member body
  …?" → `ce`, `kd`: "30."; "predominant religion …?" → `ce`: "Kaiama, Kaiama.", `kd`, LoRA: "Christian…").
- General questions: every vector arm loses about 55% ("Composer of Rent?" `ce` "The Beatles.", `kd` "Andrew Lloyd";
  "Capital of Scotland?" `kd_text` "Glasgow."). The distillation arms add refusals copied from the teacher's style
  ("not directly provided in the given passage."): 42 (`kd`) and 40 (`kd_text`) of their ~200 wrong general answers,
  `ce` 1, the LoRA 0.

### Training

81 passages: `ce` 344 s, `ce_text` 662 s, `kd` 443 s, `kd_text` 693 s, LoRA 2,075 s; GPU peak 11.3–11.7 GB.

## Interpretation

- **No loss teaches the vectors the passage's untrained facts in a useful amount.** The best, `kd_text`, answers 0.127
  of the untrained pool (unchanged model 0.033, passage in prompt 0.829). Distillation helps measurably over answer
  cross-entropy (+0.08 on the pool, +0.09 on never-asked), the passage text alone does not (`ce_text` − `ce` +0.03).
- **Distillation also helps on asked questions** (+0.12 over `ce`), as does the passage text; the vectors then beat
  PRAG's LoRA on asked questions (+0.12) but not on untrained ones (LoRA +0.07 on the pool, +0.15 on never-asked).
- **Every vector arm costs about 0.55 on general questions**; PRAG's LoRA 0.08. Distillation adds refusals in the
  teacher's style.
- `kd_text` was picked as the best loss for 26b on the 78 held-out questions (7 right, against `kd` 5, `ce` 3,
  `ce_text` 1, unchanged 4): a choice on a near-zero margin.
- **Limits:** one seed, lr inherited (1e-2), held-out pairs come from the same generator as the training pairs.

## What we investigate next

Done since: vectors on a frozen LoRA (26b), protection terms and LoRA controls (26c), memory formats (27); see their
READMEs and `progress.md`.

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt`.
- `outputs/eval/`: answers of all arms (vectors epochs 10 and 20, LoRA epochs 5 and 10, unchanged model, passage in
  prompt; held-out files contain all 106 answered questions).
- `outputs/data/`: filtered test sets, training pairs, teacher answers, `general_known.json`.
- `outputs/train/`: training records; `outputs/smoke/`: smoke answers; `outputs/logs/`: the 6 Slurm logs.
