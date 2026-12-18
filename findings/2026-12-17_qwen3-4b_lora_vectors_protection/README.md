# Vectors on a frozen LoRA with protection terms, against the LoRA trained further, Qwen3-4B (experiment 26c, 2026-12-16/17)

**Branch `document-interventions`, code `prag_comparison/exp26c_*`.** Experiment 26b found that vectors trained on top
of PRAG's LoRA (P+V) answer +0.21 more of the asked wiki2026 questions than the LoRA alone, but lose 0.41 on general
questions (0.923 → 0.515). Question: do loss terms that keep the model unchanged where no training pair asks for a
change (KL to the LoRA-only model on general questions, on extra questions about the passage, on the passage text)
remove that loss while keeping the gain, and are the vectors then a cheap add-on to PRAG? Main control C′: PRAG's
LoRA itself trained for the same steps with the same loss and protection.

Design brief approved by the user on 2026-12-16 (in the chat), with the per-step weighted sum (λ = 1, one arm 0.3) and
C′ as main control.

## Reproduce

- **Code:** commit `25e40cadb5e6216670a45e7a2366cbece8179722` plus `f3f2664388d8a3ed94bc1ba9a195e0e8533a94be` (only
  `exp26c_prepare.py`: PopQA duplicate texts), branch `document-interventions`. The md5 sums in all 12 logs match the
  committed `exp26c_prepare.py` (`10be60d…`), `exp26c_teacher.py` (`6c2023f…`), `exp26c_train.py` (`0253a91…`),
  `exp26c_steps.sh` (`0b0c032…`), `exp26b_eval.py` (`3178f0c…`), `exp23_run.py` (`1b80fa7…`).
- **Data:** `dataset_files/knowledge/wiki2026/exp26/` (training pairs 1–10, wiki2026, held-out 78, never-asked 53,
  smoke); experiment 26's `general_known.json` and teacher answers; PopQA (`popQA.tsv`, downloaded by the user) for the
  general protection questions; copies in `outputs/data/`.
- **Command** (Galvani): `bash prag_comparison/exp26c_submit.sh <path to popQA.tsv>` (prepares `protect.json` on the
  login node, submits teacher jobs P and T and the 7 arms).
- **Environment:** NVIDIA A100 40 GB; `q3` venv (python 3.10, torch 2.1.0+cu121, transformers 4.51.3); bfloat16 model,
  float32 trained parameters; thinking off; greedy, 20 new tokens.
- **Runtime:** 16.3 GPU-hours, of which 4.0 lost to time limits set too short (my estimates): teacher P timed out once
  at 1 h (then 3,298 s), teacher T at 1 h and 2 h (then 8,906 s). Arms 4,424–4,840 s each (8.9 h together). Every
  rerun started the teacher answers again from scratch; nothing else was affected.

## Setup

- **Stored unit:** one passage (81). Each passage has its own LoRA (rank 2, alpha 32, gate/up/down_proj, 36 layers,
  2,654,208 numbers) and, in the vector arms, its own vectors (36 layers × 2,560 = 92,160 numbers, every position,
  residual stream after the block; inherited from experiments 21–26b). Nothing is merged.
- **Arms** (vectors lr 1e-2, LoRA lr 3e-4; all 20 epochs over 11 examples = 220 steps per passage; answered at epoch 20):

  | arm | trained | frozen underneath | loss |
  |---|---|---|---|
  | PG | vectors | PRAG LoRA (exp 26, ep 10) | kd_text + 1.0 · KL general |
  | PGQ | vectors | PRAG LoRA | kd_text + 1.0 · KL general + 1.0 · KL extra |
  | PGQ03 | vectors | PRAG LoRA | as PGQ with 0.3 / 0.3 |
  | PGX | vectors | PRAG LoRA | kd + passage text as KL to the LoRA-only model + 1.0 · KL general |
  | TGQ | vectors | text LoRA (26b, step 150) | kd_text + 1.0 · KL general + 1.0 · KL extra |
  | C | a fresh LoRA (PRAG's starting weights) | — | kd_text, no protection |
  | C′ | PRAG's LoRA (exp 26, ep 10), trained further | — | as PGQ |

- **Loss, per step one padded batch:** L = L_example + λ_g · mean of 2 KL_general + λ_q · mean of 2 KL_extra.
  L_example is experiment 26's `kd_text`: on a pair, KL from the unchanged model *with the passage in its prompt* at the
  teacher's answer tokens plus cross-entropy on the end token; on the passage text, cross-entropy on every token after
  the first. KL_general / KL_extra: KL from the protection teacher (the model with the passage's LoRA, no vectors;
  for C′ its own starting state) at the teacher's own greedy answer, cut after the first sentence (`exp26c_teacher.py`,
  48 tokens), plus cross-entropy on the end token. Protection questions cycle through the passage's 20.
- **Protection data (`exp26c_prepare.py`):** general: 20 per passage from 300 PopQA questions after experiment 26's
  600 test rows, skipping repeated question texts. Extra: 20 per passage, questions about the passage whose answer no
  training pair and no test question has: 163 leftover generated pairs 11–20, 1,457 pairs 1–10 of sibling passages of
  the same document.
- **Test sets and scoring** as 26b: wiki2026 asked by pairs 1–10 (249) / not asked (50), held-out pairs 11–20 (78),
  never-asked (53), the three untrained groups pooled (181), general = the 365 PopQA questions the unchanged model
  gets right. `contains`: normalised answer as whole words in the 20 tokens; also answer in the first sentence.
  Intervals: 5,000 bootstrap resamples over facts (a wiki2026 fact = its 3 phrasings).
- **Answering:** vector arms by `exp26b_eval.py` (LoRA + vectors; condition `wrong_lora` = the right vectors with
  another document's LoRA); C and C′ by `exp23_run.py --arm lora` (right passage and another document's).

### Decisions made during the run

1. **Teacher time limits** were set too short twice (my estimates; 1 h, then 2 h for teacher T). Reruns only; no
   effect on results.
2. **General protection questions:** PopQA repeats question texts, so "rows 601–900" became the first 300 rows after the
   test rows with a question text that is neither a test question nor already taken (commit `f3f2664`).
3. **Found after the run (not a bug, not stated in the brief):** the protection term does not start at zero. Its
   end-token cross-entropy after a teacher answer cut at the first sentence is large wherever the LoRA would keep
   talking (PRAG LoRA: 1,083 of 3,240 teacher answers cut; mean first-step value 0.58, up to 7 on some passages). So
   protection also trains "stop after the first sentence". C′ has the identical term. For TGQ it is large: the text
   LoRA's answers are long, 3,057 of 3,240 cut.
4. **TGQ's teacher hedges:** the text LoRA answers 860 of its 3,240 protection questions with "not (directly) provided
   in the knowledge given" or similar, so TGQ protects that style, not the base model's knowledge.

## Results

### Share of answers that contain the answer (epoch 20)

| arm | wiki asked (249) | wiki not asked (50) | held-out (78) | never-asked (53) | untrained pooled (181) | general (365) |
|---|---|---|---|---|---|---|
| unchanged model | 0.004 | 0.040 | 0.051 | 0.000 | 0.033 | 1.000 |
| PRAG LoRA (26) | 0.550 | 0.200 | 0.128 | 0.283 | 0.193 | 0.923 |
| P+V (26b, no protection) | 0.755 | 0.320 | 0.167 | 0.151 | 0.204 | 0.515 |
| text LoRA (26b) | 0.337 | 0.460 | 0.179 | 0.396 | 0.320 | 0.871 |
| T+V (26b, no protection) | 0.731 | 0.220 | 0.141 | 0.208 | 0.182 | 0.501 |
| PG | 0.767 | 0.220 | 0.167 | 0.226 | 0.199 | 0.814 |
| PGQ | 0.727 | 0.220 | 0.128 | 0.226 | 0.182 | 0.803 |
| PGQ03 | 0.747 | 0.260 | 0.128 | 0.208 | 0.188 | 0.803 |
| PGX | 0.755 | 0.240 | 0.179 | 0.245 | 0.215 | 0.797 |
| TGQ | 0.659 | 0.400 | 0.218 | 0.321 | 0.298 | 0.732 |
| C fresh LoRA | 0.787 | 0.260 | 0.115 | 0.208 | 0.182 | 0.915 |
| **C′** | **0.807** | 0.240 | 0.154 | 0.264 | 0.210 | **0.923** |

Controls: the vectors with another document's LoRA answer 0.044–0.076 of asked and 0.066–0.083 of untrained questions
(TGQ 0.056 / 0.044); C and C′ with another document's LoRA 0.004 / 0.032 of asked and 0.077 / 0.072 of untrained.
The first-sentence rule changes no row by more than 0.02 except the unchanged model's general score (1.000 → 0.953)
and the text LoRA's (general 0.871 → 0.841, asked 0.337 → 0.321).

### Paired differences (contains, 95% bootstrap over facts)

| comparison | wiki asked | untrained pooled | general |
|---|---|---|---|
| PG − P+V (26b) | +0.012 [−0.040, +0.064] | −0.006 [−0.063, +0.049] | **+0.299 [+0.249, +0.348]** |
| PG − PRAG LoRA | +0.217 [+0.116, +0.321] | +0.006 [−0.060, +0.071] | −0.110 [−0.151, −0.071] |
| PGQ / PGQ03 / PGX − PRAG LoRA (general) | | | −0.121 / −0.121 / −0.126, all intervals below −0.08 |
| C′ − PRAG LoRA | +0.257 [+0.153, +0.357] | +0.017 [−0.036, +0.066] | +0.000 [−0.027, +0.027] |
| PG − C′ | −0.040 [−0.084, +0.000] | −0.011 [−0.076, +0.054] | −0.110 [−0.145, −0.077] |
| PGQ − C′ | −0.080 [−0.133, −0.032] | −0.028 [−0.074, +0.021] | −0.121 [−0.156, −0.085] |
| PGQ03 − C′ | −0.060 [−0.104, −0.020] | −0.022 [−0.076, +0.029] | −0.121 [−0.159, −0.082] |
| PGX − C′ | −0.052 [−0.100, −0.008] | +0.006 [−0.055, +0.066] | −0.126 [−0.164, −0.090] |
| PGQ − PG / PGX − PG / PGQ03 − PGQ | within ±0.04, all intervals span 0 | within ±0.02 | within ±0.02 |
| TGQ − text LoRA | +0.321 [+0.237, +0.406] | −0.022 [−0.094, +0.048] | −0.140 [−0.186, −0.096] |
| TGQ − T+V (26b) | −0.072 [−0.141, −0.008] | **+0.116 [+0.035, +0.197]** | +0.230 [+0.175, +0.285] |

### What the answers look like (about 20 read per arm)

- The refusals of 26b are gone in the PRAG arms: P+V answered "not directly provided in the given passage" to 36
  general questions, PG, PGQ, PGQ03, PGX and C′ to none ("What is the capital of England?" P+V: refusal; all protected
  arms and C′: "London.").
- The remaining general errors of the vector arms are confident wrong entities, sometimes from a training passage:
  "Capital of Morocco?" PG "Marrakech."; "Father of Chelsea Clinton?" PG "John McCain."; "Director of Breaking Bad?"
  PG "Nicolás Maduro." The PRAG LoRA and C′ answer these right.
- Wiki answers are short and clean in all arms ("at least 162.", "June 1, 2027."); no score is carried by long lists.
- TGQ keeps 15 refusals on general questions (its teacher's style, decision 4).

### Training

220 steps per passage, 3,180–3,435 s per arm for 81 passages, GPU peak 9.7–16.5 GB. Mean last-step protection terms
0.01–0.10 in all arms (first step: 0.4–0.7, from the end-token term, decision 3; TGQ 2.9–4.2).

## Interpretation

- **Protection works partly.** KL to the LoRA-only model on 2 general questions per step brings P+V's general score
  from 0.515 to 0.80–0.81 without losing the asked gain. It does not close the gap: all protected vector arms stay
  0.11–0.13 below the PRAG LoRA on general questions. Distilling on extra passage questions, KL on the passage text
  and λ 0.3 instead of 1 change nothing measurable.
- **The vectors are not needed for the asked gain.** C′, PRAG's LoRA trained for the same 220 steps with the same
  loss and protection, is better than every vector arm on asked questions (+0.04 to +0.08) and loses nothing on general
  questions. Even a fresh LoRA with the vectors' loss (C) reaches 0.787 asked and 0.915 general. The 26b gain came from
  more training on the questions in the vectors' format, not from the vectors. As an add-on to PRAG's LoRA, vectors are
  not useful in this setup.
- **No arm learns untrained facts beyond its LoRA.** On the untrained pool all PRAG-based arms and C, C′ lie within
  ±0.03 of PRAG's LoRA.
- **TGQ is the one combination that keeps untrained facts:** protection restores most of what T+V lost (+0.116
  against T+V; −0.022 against the text LoRA alone, interval spans 0) while adding +0.32 on asked questions. General
  questions still lose 0.14 against the text LoRA. Not tested: whether the text LoRA trained further on the questions
  with protection (a C′ for the text LoRA) does the same without vectors; TGQ's protection teacher hedges (decision 4).
- **Limits:** one seed; learning rates inherited, not tuned per arm; protection weight only 1 and 0.3; decision 3
  (the end-token term) applies to all protected arms and C′ alike.

## What we investigate next

- Experiment 27 (ran 2026-12-17): the vectors as a replacement for the LoRA, with other formats (span-only, gated,
  prefix) and the same protection, on the plain model.
- The control missing for TGQ: the text LoRA trained further on pairs 1–10 with protection (C′ for the text LoRA),
  against TGQ and a gated variant on the text LoRA.

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt`.
- `outputs/eval/`: answers of the seven arms (epoch 20); `outputs/smoke/`: smoke answers (4 passages, 2 epochs).
- `outputs/base/`: copies of experiment 26's (unchanged model, vectors alone `kd_text`, PRAG LoRA) and 26b's (P+V,
  T+V, text LoRA) answers.
- `outputs/data/`: test sets, training pairs and teacher answers, `protect.json`, `general_train.json`, the protection
  teachers' answers (`teacher_protect_P.json`, `teacher_protect_T.json`, smoke versions).
- `outputs/train/`: per-arm training records (loss parts per passage, seconds, GPU peak).
- `outputs/logs/`: all 12 Slurm logs, including the three that timed out.
- Trained vectors and LoRAs stay on `$WORK/exp26c/qwen3-4b/items` (not copied).
