# Vectors vs PRAG inside PRAG's own pipeline (2026-11-28 to 30)

**Branch `document-interventions`, code in `prag_comparison/`.** Experiments 16–18 compared vectors with our own
reimplementations of PRAG, never checked against the paper and with unmatched training. This experiment:

1. reproduces PRAG (Su et al., 2025, arXiv 2501.15915) with its official code, data and settings on Qwen2.5-1.5B-Instruct;
2. trains our vectors **inside that pipeline**: same passages, generated training data, prompts, loss, optimiser, batch
   size, decoding and scoring; only the storage differs;
3. compares vectors, PRAG's LoRA and a size-matched LoRA, each tuned with the same 6-setting grid on
   ComplexWebQuestions, on PopQA, 2WikiMultihopQA (2 subsets) and wiki2026 (our post-cutoff documents);
4. adds two controls that separate stored passage knowledge from what the model already knows and from answer format.

## Reproduce

- **Code:** commit `c2dcb20` (branch `document-interventions`), folder `prag_comparison/`, run against PRAG's official
  repository at commit `43d7e143383040cbe16f800cd2139575f154184b` (cloned to `~/PRAG`; only `src/root_dir_path.py`
  replaced by the copy in `prag_comparison/`). How the pieces fit: `prag_comparison/README.md`.
  `final.sbatch` changed after the runs: its LoRA cleanup now deletes one subset, not the whole dataset folder (see
  Interruptions). The md5 of every script used is at the top of each log.
- **Data:** PRAG's `data_aug.tar.gz` (first 300 questions per subset, 3 retrieved passages each, augmentations by
  Qwen2.5-1.5B). wiki2026: `dataset_files/knowledge/wiki2026/prag_format_questions.json` (from `prepare_wiki2026.py`:
  the test phrasing of all 100 facts of `filtered_v2.json`, BM25 top-3 over the 215 passages of `prag_augmented.json`)
  and `prag_format_augmented.json` (from `augment_wiki2026.py`: PRAG's own rewrite and question prompts, Qwen2.5-1.5B).
- **Commands:**
  - Reproduction: `repro.sbatch <dataset> <epochs> <max_new_tokens> "encode icl prag combine" [--with_cot]`, with the
    paper's settings from PRAG's `configs/*_qwen2.5-1.5b-instruct.sh` (PopQA 2 epochs, CWQ 1, both direct, 20 tokens;
    2Wiki 1 epoch, HotpotQA 2, chain of thought, 128 tokens; learning rate 3e-4, rank 2, alpha 32, batch size 1).
    2Wiki and HotpotQA one job per subset (`DATA_TYPE=<subset>`, `PRAG_GRAD_CKPT=1`).
  - Controls: `control.sbatch`; wiki2026 at paper settings (PopQA's) plus its controls: `wiki_paper.sbatch`.
  - Tuning: `tune.sbatch <arm> "<lr>:<epochs> ..."`, then `launch_finals.py` (selection, `outputs/selection.json`)
    and `final.sbatch` through the work queue `worker.sbatch`.
- **Environment:** TCML cluster, NVIDIA RTX A4000 (16 GB), CUDA 12.1, torch 2.1.0, transformers 4.44.2, peft 0.13.2;
  float32 as in PRAG. Seeds: PRAG's 42; LoRA seeds 1 and 2 only change the shared LoRA starting weights (`make_base.py`).
- **Runtimes:** reproduction 0.7 h (CWQ) to 5.2 h (HotpotQA bridge) per job; finals per run (seed 42): PRAG LoRA 0.4 h
  (wiki2026) to 4.4 h (2Wiki comparison), small LoRA 0.2–2.1 h, vectors 0.1–1.4 h (`outputs/logs/prag_worker_*.out`).
- **Changes to PRAG's code, both tested:**
  - Training examples are padded to the longest example of the passage instead of 3,000 tokens (out of memory
    otherwise). Training is deterministic; the weights change by a mean of 3.5e-7 against a mean training change of
    1.2e-3 (`check_nopad.py`, `outputs/logs/prag_check_*.out`).
  - For 2Wiki and HotpotQA (examples up to 1,380 tokens) gradient checkpointing; weights bit-identical
    (`check_ckpt.py`, `outputs/logs/prag_ckpt_2430545.out`).
- **Interruptions:**
  - **Bug in PRAG's `encode.py`:** the run that creates the shared LoRA starting weights saves every LoRA with nested key
    names, which inference loads silently without effect. The first PopQA run (PRAG F1 0.0287; combine identical to
    standard RAG) was discarded (`outputs/broken_run1_nested_keys/`) and rerun once the weights existed.
  - **Out of memory** on 11 GB cards and, without the two changes above, on 16 GB.
  - **Shared folder:** two 2Wiki subsets of one arm ran at the same time; the cleanup of the first to finish deleted
    the other's LoRAs. Lost: the small LoRA's 2Wiki comparison run with passages (its run without passages had finished,
    `outputs/partial/`); not rerun. The PRAG LoRA's compositional job reports failure only because of that cleanup;
    its results are complete. Every prediction file has all its questions (300, wiki2026 100).

## Setup

- **Arms** (one stored item per retrieved passage; the three passages' items are merged for a question):

| Arm | Stored per passage | Numbers | Merging |
|---|---|---|---|
| PRAG LoRA | rank 2, alpha 32, gate/up/down_proj of all 28 layers | 2,654,208 | PRAG's `cat` (sum of weight changes) |
| Small LoRA | rank 1, alpha 16, down_proj of layers 18, 20, 22–27 | 83,968 | same |
| Vectors | one vector per layer 18, 20, 22–27, added at every position | 12,288 | sum |

  All arms: PRAG's training examples per passage (3 generated question–answer pairs; 2 with the passage and with its
  rewrite, 1 without), PRAG's chat prompt, language-model loss on the whole sequence, AdamW, batch size 1, fixed order.
  Vectors start at zero (no seed).
- **Methods** (PRAG's names): `prag` = question only, the model with the stored items: what storage alone gives;
  `combine` = passages in the prompt and stored items; `icl` = standard RAG.
- **Score:** PRAG's F1 (answer cut at the first `.`, `,` or line break; token F1 against the best alias).
- **Tuning:** learning rate × epochs, 6 settings per arm, on ComplexWebQuestions (300 questions), which no final
  result uses. Selected by F1 without passages (`prag`).
- **Final datasets:** PopQA, 2Wiki comparison and compositional (the easiest and hardest subsets for PRAG), wiki2026
  (100 questions on 2026 events; BM25 finds the evidence passage for 75). Seeds 1 and 2 for both LoRAs on PopQA and
  wiki2026.
- **Controls** (without passages): the unchanged model; and the model with the merged LoRAs of *another* question
  (question i gets those of question i+1), which carry PRAG's training and answer format but not the right passages.

## Results

All numbers: `analysis/analyse_prag_comparison.py` (output in `analysis/tables.txt`).

### 1. PRAG reproduces

| Dataset | Standard RAG (ours / paper) | PRAG | Combine |
|---|---|---|---|
| 2Wiki comparison | 0.3875 / 0.3875 | 0.4496 / 0.4529 | 0.4025 / 0.4053 |
| 2Wiki bridge-comparison | 0.3884 / 0.3884 | 0.4396 / 0.4494 | 0.4400 / 0.4420 |
| 2Wiki inference | 0.1187 / 0.1187 | 0.1909 / 0.2072 | 0.1630 / 0.1705 |
| 2Wiki compositional | 0.0568 / 0.0568 | 0.1114 / 0.1372 | 0.0817 / 0.1154 |
| 2Wiki total | 0.2431 / 0.2431 | 0.2755 / 0.3025 | 0.2749 / 0.2627 |
| HotpotQA bridge | 0.1619 / 0.1619 | 0.1765 / 0.1720 | 0.2212 / 0.2383 |
| HotpotQA comparison | 0.3713 / 0.3713 | 0.4577 / 0.4623 | 0.4696 / 0.5037 |
| HotpotQA total | 0.2073 / 0.2073 | 0.2227 / 0.2165 | 0.2971 / 0.2942 |
| PopQA | 0.0999 / 0.0999 | 0.2162 / 0.1885 | 0.2344 / 0.2261 |
| ComplexWebQuestions | 0.2823 / 0.2823 | 0.3082 / 0.3280 | 0.3209 / 0.3495 |

- Standard RAG matches to four digits everywhere: same data, prompts and scoring.
- PRAG and combine lie within 3.4 points of the paper, in both directions (largest: combine on 2Wiki compositional
  and HotpotQA comparison, −3.4; PRAG on PopQA +2.8). One seed; LoRA starting weights differ from the authors'.

### 2. Controls: on two of five datasets PRAG's gain is not stored passage knowledge

F1 without passages:

| Dataset | Unchanged model | Another question's LoRAs | PRAG | Standard RAG |
|---|---|---|---|---|
| PopQA | 0.029 | 0.074 | **0.216** | 0.100 |
| ComplexWebQuestions | 0.265 | 0.302 | 0.308 | 0.282 |
| 2Wiki comparison | **0.457** | 0.443 | 0.450 | 0.388 |
| 2Wiki compositional | 0.073 | 0.094 | 0.111 | 0.057 |
| wiki2026 | 0.078 | 0.096 | **0.175** | 0.528 |

- **ComplexWebQuestions:** another question's LoRAs reach 0.302 of PRAG's 0.308: the gain is answer format and general
  training. **2Wiki comparison:** the unchanged model without any passage is best (0.457).
- **PopQA and wiki2026** show stored knowledge: PRAG 14 and 8 points above the wrong-LoRA control.
- On wiki2026, storage (0.175) is far below passages in the prompt (0.528).

### 3. Tuning on ComplexWebQuestions

F1 without / with passages; selected setting in bold.

| Arm | lr 1e-4 or 3e-4 / 1 ep | | | 2 epochs | | |
|---|---|---|---|---|---|---|
| PRAG LoRA (1e-4, 3e-4, 1e-3) | 0.280/0.307 | 0.308/0.321 | 0.270/0.275 | **0.328/0.323** | 0.312/0.303 | 0.232/0.213 |
| Small LoRA (3e-4, 1e-3, 3e-3) | 0.282/0.290 | **0.322/0.316** | 0.208/0.223 | 0.311/0.312 | 0.243/0.259 | 0.265/0.269 |
| Vectors (3e-4, 1e-3, 3e-3) | 0.268/0.280 | 0.273/0.279 | **0.285/0.290** | 0.273/0.279 | 0.277/0.283 | 0.284/0.310 |

Selected: PRAG LoRA lr 1e-4, 2 epochs; small LoRA 1e-3, 1 epoch; vectors 3e-3, 1 epoch (largest rate in the grid;
on 40 questions, 1e-2 scored lower, `outputs/logs/vec_smoke_2430826.out`). By the controls above, this dataset
rewards answer format more than storage.

### 4. Final comparison

F1 **without passages** (storage alone); LoRAs with 3 seeds: mean [min–max].

| Arm (numbers per passage) | PopQA | wiki2026 | 2Wiki comparison | 2Wiki compositional |
|---|---|---|---|---|
| Unchanged model (control) | 0.029 | 0.078 | 0.457 | 0.073 |
| Another question's LoRAs (control) | 0.074 | 0.096 | 0.443 | 0.094 |
| PRAG LoRA, paper settings (2.65 M) | **0.216** | **0.175** | 0.450 | **0.111** |
| PRAG LoRA, tuned | 0.091 [0.087–0.094] | 0.124 [0.123–0.126] | 0.436 | 0.100 |
| Small LoRA, tuned (83,968) | 0.044 [0.034–0.056] | 0.123 [0.117–0.126] | 0.473 | 0.071 |
| Vectors, tuned (12,288) | 0.037 | 0.102 | 0.458 | 0.081 |

F1 **with passages** (combine):

| Arm | PopQA | wiki2026 | 2Wiki comparison | 2Wiki compositional |
|---|---|---|---|---|
| Standard RAG | 0.100 | 0.528 | 0.388 | 0.057 |
| PRAG LoRA, paper settings | 0.234 | 0.551 | 0.403 | 0.082 |
| PRAG LoRA, tuned | 0.191 [0.189–0.193] | 0.594 [0.581–0.607] | 0.397 | 0.071 |
| Small LoRA, tuned | 0.125 [0.118–0.131] | 0.575 [0.541–0.605] | – (lost) | 0.074 |
| Vectors, tuned | 0.107 | 0.557 | 0.380 | 0.045 |

Paired bootstrap over questions (seed 42, without passages, 95% interval):

| | PopQA | wiki2026 | 2Wiki comparison | 2Wiki compositional |
|---|---|---|---|---|
| Vectors − small LoRA | −0.019 [−0.036, −0.003] | −0.023 [−0.057, +0.003] | −0.014 [−0.059, +0.028] | +0.011 [−0.012, +0.035] |
| Vectors − PRAG LoRA, tuned | −0.049 [−0.079, −0.022] | −0.021 [−0.059, +0.012] | +0.023 [−0.029, +0.074] | −0.019 [−0.046, +0.009] |
| Vectors − PRAG LoRA, paper | −0.179 [−0.221, −0.138] | −0.073 [−0.133, −0.017] | +0.009 [−0.047, +0.064] | −0.030 [−0.060, −0.001] |

### 5. wiki2026 by retrieval

F1 without passages (LoRAs: mean of 3 seeds), split by whether BM25 retrieved the evidence passage (75 / 25 questions):
PRAG at paper settings 0.176 / 0.172, PRAG tuned 0.140 / 0.079, small LoRA 0.135 / 0.086, vectors 0.115 / 0.061,
unchanged model 0.084 / 0.061, another question's LoRAs 0.080 / 0.143. With passages, standard RAG 0.667 / 0.108.

## Interpretation

- **The baseline is trustworthy.** PRAG's official pipeline reproduces the paper: standard RAG exactly, PRAG and combine
  within 3.4 F1 points in both directions.
- **PRAG's benchmarks only partly test storage.** On ComplexWebQuestions and 2Wiki comparison the controls explain the
  gain (answer format, prior knowledge). PopQA and wiki2026 are the datasets where stored passages matter.
- **Vectors store the least.** Without passages they are below every LoRA arm on PopQA and wiki2026, close to the
  controls (PopQA 0.037 vs unchanged model 0.029; wiki2026 0.102 vs wrong LoRAs 0.096). Against the small LoRA the
  difference is small (−0.019 on PopQA, interval excludes 0; −0.023 on wiki2026, interval includes 0) at 1/7 of its size.
- **Tuning on ComplexWebQuestions chose settings that store little.** PRAG's own LoRA falls from 0.216 to 0.091 on
  PopQA at its tuned setting (lr 1e-4 instead of 3e-4). The chosen settings are lighter training that learns the
  format; all three tuned arms are probably under-trained for storage, so the vectors' result is not their ceiling
  either.
- **The vectors are barely trained under PRAG's budget.** Each passage gives 5 training examples, so 1 epoch is 5
  AdamW steps; at 3e-3 each number moves by at most 0.015, and the trained wiki2026 vectors sit at that limit (largest
  absolute value 0.0151, mean norm 0.50 per layer vector; `~/PRAG/output_vectors/.../wiki2026/vectors_total.pt`).
  Experiments 14–15 trained up to 300 full-batch steps at 0.1. On wiki2026 the vectors score the same whether or not a
  generated question asks the tested fact (0.104 for 37 such questions, 0.100 for the other 63; PRAG at paper settings
  0.207 / 0.156, unchanged model 0.068 / 0.084; `analysis/coverage_split.py`). So the comparison holds under PRAG's
  training budget, which may be the wrong budget for 12,288 numbers.
- **PRAG also stores facts no generated question asks:** its loss covers the whole sequence, and 4 of 5 examples
  contain the passage or its rewrite (0.156 on the 63 uncovered wiki2026 questions against 0.084 unchanged).
- **With passages in the prompt** the arms are close on wiki2026 (0.557–0.594 against 0.528 for standard RAG); on PopQA
  the LoRAs help more.
- **Limits:**
  - one tuning dataset, which rewards format; 6 settings per arm, the vectors' best at the grid's edge;
  - one seed for vectors (deterministic) and on 2Wiki; LoRA seeds only change starting weights;
  - wiki2026 has 100 questions; the split by retrieval (75 / 25) is small and coarse (evidence matched by its first
    60 characters; other passages of the same document may hold the fact), and PRAG at paper settings scores the same
    on both halves, which is not explained;
  - vectors on 8 late layers only; one layer set, not tuned; 5 training steps per passage (PRAG's budget);
  - on wiki2026 the other-question control mostly takes LoRAs of the same document (questions are ordered by
    document), so it overstates the control there (0.161 on covered questions); on PopQA it is clean.

## What we investigate next

1. **Train the vectors to convergence** (more epochs or steps, higher learning rates) under a budget that suits them,
   and **tune on a dataset that measures storage:** a tuning split of wiki2026-style documents (or PopQA questions outside
   the first 300), selected by the gain over the wrong-LoRA control, then rerun the finals.
2. **Vectors with more capacity or other layers** (all layers, earlier layers), and learning rates above 3e-3.
3. **Why PRAG at paper settings stores more than at the tuned setting** on PopQA but not on ComplexWebQuestions.

## Files

- **`outputs/prag_output/`:** PRAG's `predict.json`, `result.txt`, `config.json` for the reproduction, the tuned LoRA
  arms and their tuning (seed 42); **`seed1_output/`, `seed2_output/`:** seeds 1, 2; **`vectors_output/`:** vectors
  (tuning, finals, smoke tests); **`control_output/`:** both controls.
- **`outputs/selection.json`:** tuning grid and selected settings. **`outputs/logs/`:** all Slurm logs;
  **`outputs/queue/`:** work-queue tasks and their logs.
- **`outputs/broken_run1_nested_keys/`:** the discarded first PopQA run; **`outputs/partial/`:** the small LoRA's
  2Wiki comparison run without passages.
- **Not in git** (on the cluster, `~/PRAG/output_vectors/**/vectors_*.pt`, 418 MB): the trained vectors; SHA-256 in
  `outputs/vectors_pt_sha256.txt`. LoRAs of the tuned and seed runs were deleted after scoring; those of the
  reproduction stay on the cluster (`~/PRAG/offline`, 62 GB).
- **`analysis/analyse_prag_comparison.py`:** all numbers; `analysis/tables.txt`: its output.
