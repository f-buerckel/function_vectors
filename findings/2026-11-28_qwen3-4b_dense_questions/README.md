# Dense, reworded generated questions (2026-11-27/28)

**Branch `document-interventions`.** Follow-up to [experiment 17](../2026-11-26_qwen3-4b_prag_matched/README.md). There, vectors and a LoRA answered only facts that a generated question–answer pair covered, and the vectors fitted the training wording (93%) without transferring it to new wording. This experiment generates **a question for every sentence, each in three wordings**, and asks whether that raises coverage and transfer. It also trains a LoRA close to the vectors' size.

**Two of the four planned runs gave a usable result.** The full LoRA hung the GPU on every try, and the small LoRA at learning rate 1e-3 diverged.

## Reproduce

- **Code:**
  - Vector run: commit `a501a3c8036a05c0b9e2632c1f147056814b65ae`, branch `document-interventions`. The scripts on the GPU PC were identical to it (`outputs/code_run6.md5`).
  - Data generation and both small LoRAs: `src/augment_documents_dense.py` as in `a501a3c`; `learn_document_lora.py` and `document_data.py` as in commit `c21be8d` (`outputs/code.md5`).
- **Data:** `dataset_files/knowledge/wiki2026/filtered_v2.json` and `dense_augmented.json` (generated in this run, 3,051 pairs).
- **Commands:** `outputs/run.sh` (generation, small LoRAs), `outputs/run6.sh` (vector run). `run3.sh`–`run5.sh` are the failed queues in between.

| Run | Options | Runtime |
|---|---|---|
| (data) | `augment_documents_dense.py --out dense_augmented.json --batch_size 8` | 1,189 s |
| `vec_dense_layers8_all` | 8 layer vectors at every position, `--train_source prag --train_batch_size 8 --steps 200 --fast --early_stop --contrast_weight 1 --other_on_the_fly --eval_train_original_only` | 6,509 s |
| `lora_dense_small_lr3e-4_c1` | `--data prag_qa --rank 1 --target_modules down_proj --layers 24 26 29 31 32 33 34 35 --epochs 2 --lr 3e-4 --contrast_weight 1` | 4,216 s |
| `lora_dense_small_lr1e-3_c1` | the same with `--lr 1e-3` | 4,218 s |
| `lora_dense_c1` | rank 2 on all layers, `--epochs 2 --lr 3e-4` | **no result** (hung) |

- **Analysis**, from the repo root: `python findings/2026-11-28_qwen3-4b_dense_questions/analysis/analyse_dense_questions.py findings/2026-11-28_qwen3-4b_dense_questions/outputs`
- **Environment:** AMD RX 9070 XT (16 GB), ROCm 7.2.1 under WSL2, torch 2.9.1, transformers 4.57.6, peft 0.17.1; float16 base weights, float32 trained parameters.
- **Interruptions** (`outputs/timings.txt`):
  - The PC crashed once during generation (`augment_crashed.log`, cause unknown); the rerun used batch size 8.
  - **Vector run:** six failed tries. Out of memory in the contrast cache (d026, about 1,900 contrast questions) and in the own-pair logits (d031, a 68-token answer with 32 items per batch); one try stopped by hand for a slow evaluation, one by a requested shutdown. Fixed by computing contrast outputs per step (`--other_on_the_fly`) and `--train_batch_size 8`.
  - **Full LoRA:** hung three times after training d031 (log unchanged for 60 minutes, killed). Not diagnosed. An earlier hang came from applying the output head to every position of a batch (32 × 89 tokens); that is fixed in `a501a3c`, but this one remains.
  - The small-LoRA learning rate was not tested beforehand, hence two rates.

## Setup

- **Dense pairs:** for every passage of experiment 16, Qwen3-4B writes one question–answer pair per sentence (two if the sentence states two facts), then two rewordings of each question. 1,068 questions, 3,051 training pairs (132–468 per document), against 645 in experiment 17.
- **Held-out facts stay held out:** 51 pairs whose answer matches a held-out fact were removed with their rewordings. So held-out accuracy should be near 0, and the **70 test phrasings of the trained facts measure transfer**.
- **Vectors:** as `vec_prag_layers8_all` of experiment 17 (20,480 numbers, full-batch Adam at 0.1, early stopping; 170–200 steps).
- **Small LoRA:** rank 1 on `down_proj` of the vectors' 8 layers, 98,304 numbers (4.8 times the vectors), AdamW, batch size 1, 2 epochs.
- **Scoring difference:** the vector run scored only the original wording of each training pair (1,017 pairs), the LoRA runs all 3,051. The analysis also gives the LoRAs on the original wordings alone.
- **Coverage** as in experiment 17: a fact is covered if a pair from its evidence passage ("evidence passage") or from another passage ("other passage") has a matching answer.

## Results

Q:/A: format, one seed.

| Run | Numbers | Training pairs right (original wording) | Test phrasings (70) | Test, by coverage: evidence / other / none (47 / 3 / 20) | Held-out (90) | Two-step (9) | Leak | General right | General unchanged |
|---|---|---|---|---|---|---|---|---|---|
| Exp. 17 `vec_prag_layers8_all` (645 pairs) | 20,480 | 0.93 | 12 | (10 / 1 / 1 of 40 / 3 / 27) | 19 | 0 | 0.03 | 0.96 | 0.19 |
| `vec_dense_layers8_all` | 20,480 | **0.93** | 13 | 13 / 0 / 0 | 1 | 1 | 0.01 | 0.95 | 0.12 |
| `lora_dense_small_lr3e-4_c1` | 98,304 | 0.27 | **19** | 17 / 2 / 0 | 0 | 0 | 0.01 | 0.99 | 0.28 |
| `lora_dense_small_lr1e-3_c1` | 98,304 | 0.10 | 2 | 2 / 0 / 0 | 3 | 1 | 0.02 | 0.95 | 0.30 |

Over all three wordings the LoRAs fit 0.26 and 0.10 of their training pairs.

### 1. Coverage rose only a little

- **Trained facts covered: 50 of 70** (47 from the evidence passage), against 43 (40) with the 645 pairs of experiment 17.
- **For all 20 uncovered facts the evidence passage has generated questions, but none asks for the fact.** In the ones read, the fact sits inside a question about something else: "which date was the bombing of a Shia mosque in Islamabad that killed 31?" → "6 February", while the fact is the 31.
- **Uncovered facts are never answered:** 0 of 20 test phrasings in every run.

### 2. The vectors still don't transfer

- **Test phrasings: 13 of 70**, against 12 in experiment 17; 13 of 47 for covered facts.
- **They fit their training pairs:** 93%. For 29 of the 47 covered facts, every matching training pair is answered right (original wording; the rewordings were not scored), and the test phrasing is still wrong.
- Three wordings per question in training didn't change this.

### 3. The small LoRA

- **At 3e-4: 19 of 70 test phrasings**, 17 of 47 for covered facts (36%), while it fits only 27% of its training pairs. General questions 99% right.
- **At 1e-3 it diverged** (training pairs 10%, test 2), like the full LoRA in experiment 17.
- It is undertrained after 2 epochs, so this is not its ceiling.

### 4. Held-out facts

1 of 90 (vectors) and 0 of 90 (LoRA at 3e-4), as intended: the removal of matching pairs works.

## Interpretation

- **More questions about the same sentences don't raise coverage much.** The generator picks which part of a sentence is the answer, and a fact that is only mentioned in a question is not learnt as an answer. Covering a fact needs a question that asks for it.
- **The vectors' problem is transfer, not capacity or the number of wordings.** They store 1,017 pairs at 93% and answer 28% of covered facts in a new wording.
- **The LoRA pattern of experiment 17 repeats at 5 times the vectors' size:** it answers new wordings at least as often as its own training pairs. Whether a fitted LoRA keeps this is open.
- **Limits:**
  - one seed, 10 documents; the full LoRA is missing;
  - vectors and LoRA differ in optimiser, steps, batch size and contrast sampling, and the LoRA is undertrained;
  - the vectors' training accuracy covers the original wordings only;
  - coverage matches answers, not questions;
  - the 20 uncovered facts were read in part (6 of 20), not classified one by one.

## What we investigate next

1. **A validated PRAG baseline:** run PRAG's official code on its own benchmarks, match the paper's numbers, then train the vectors in that pipeline on the same data with equal tuning and several seeds.
2. **Questions that ask for the fact:** generate answer-first (choose every entity, number and date of a sentence as an answer, then write its question).
3. **Diagnose the full-LoRA hang** on d031, or run it on an NVIDIA GPU.

## Files

- **`outputs/<run>/`:** `results.csv`, `summary.json`, `run.log` for the three finished runs; the folders of failed tries hold their `run.log`.
- **`outputs/run*.sh`, `timings.txt`, `runner*.log`, `code*.md5`, `augment*.log`, `shutdown_watch.*`.**
- **`dataset_files/knowledge/wiki2026/dense_augmented.json`:** the generated pairs (`removed_qa`: the pairs removed as held-out answers).
- **Git-ignored, on the GPU PC** (`results/exp18/`). SHA-256:
  - `vec_dense_layers8_all/interventions.pt`: `79a0bbd10ca4e9887241036eda8fefa0ee763602562a8e2312e6747df3318449`
  - `lora_dense_small_lr3e-4_c1/loras.pt`: `2ff4dd5d48963c289c1b7ab0fa70ef250c0b63fc8a45cad908ce8953c0c33ae3`
  - `lora_dense_small_lr1e-3_c1/loras.pt`: `43c095fe2bdf22d165ec514a27fa9f5f67e6ca9df8e160348fb1d29807da524f`
- **`analysis/analyse_dense_questions.py`:** all numbers above.
