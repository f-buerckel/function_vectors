# Vectors and LoRA on PRAG's generated questions (2026-11-26)

**Branch `document-interventions`.** Follow-up to the [PRAG baseline](../2026-11-23_qwen3-4b_prag_baseline/README.md) (experiment 16). There, the PRAG LoRA answered 24 of 90 held-out phrasings, against 7 or fewer for every run on our own questions. That LoRA differed from the vectors in data, format, loss, training length and contrast at once. This experiment trains vectors and a LoRA on the **same generated question–answer pairs, in the same Q:/A: format, with the same loss and contrast**. It also reruns the two runs that ran out of memory.

## Reproduce

- **Code:** commit `c21be8d925a2cc195ec3988f9fba842e86467bcd`, branch `document-interventions` (committed locally; the push was blocked by a permission check in this session). The three scripts on the GPU PC were identical to it (MD5 checked before and after).
  - `src/learn_document_intervention.py`: new `--train_batch_size` (training items in chunks, gradients accumulated over the whole set). Contrast reference logits computed in chunks.
  - `src/learn_document_lora.py`: new `--data prag_qa` (generated pairs in the Q:/A: format, loss on the answer tokens only), `--target_modules`, `--layers`; contrast reference logits computed in chunks.
- **Data:** `dataset_files/knowledge/wiki2026/filtered_v2.json` and `prag_augmented.json` (645 generated pairs, from experiment 16).
- **Commands:** `outputs/run.sh` (first queue), `outputs/run2.sh` (restart, see Interruptions). One-document tests first: `outputs/smoke.sh`.

| Run | Options | Runtime |
|---|---|---|
| `vec_prag_layers8_all` | 8 layer vectors at every position, `--train_source prag --train_batch_size 16`, contrast 1, early stopping | 2,013 s |
| `lora_pragqa_c1` | `--data prag_qa --contrast_weight 1 --epochs 5 --eval_formats qa` (learning rate 3e-4) | 3,052 s |
| `lora_prag_c1` | `--data prag --contrast_weight 1 --eval_formats qa` (PRAG's data and settings, plus contrast) | 1,807 s |

- **Analysis**, from the repo root: `python findings/2026-11-26_qwen3-4b_prag_matched/analysis/analyse_prag_matched.py findings/2026-11-26_qwen3-4b_prag_matched/outputs` (also reads the experiment-15 and 16 outputs).
- **Environment:** AMD RX 9070 XT, ROCm 7.2.1 under WSL2, torch 2.9.1, transformers 4.57.6, peft 0.17.1; float16 base weights, float32 LoRA parameters.
- **Interruptions:**
  - `lora_pragqa_c1` first ran at learning rate 1e-3 with 5 epochs, chosen because the one-document test at 3e-4 and 3 epochs fit only 26% of its training pairs. It **diverged** (loss NaN on the first document, about 7.5 on the next five). I stopped it after 6 documents (`outputs/lora_pragqa_c1_lr1e-3_diverged/run.log`) and restarted at 3e-4 with 5 epochs.
  - Dropped for time: a smaller LoRA (rank 1, `down_proj` of the vectors' 8 layers), which was in the first queue at the same diverging learning rate.
  - `lora_prag_c1` was evaluated in the Q:/A: format only, to save time. The PC shut itself down at 14:02 after the queue finished, as requested.

## Setup

- **Equal for `vec_prag_layers8_all` and `lora_pragqa_c1`:** the generated pairs of each document (36–99), the Q:/A: prompt without passage, cross-entropy on the answer tokens, contrast weight 1 with KL to the unmodified model on general and other documents' (generated) questions.
- **Not equal:**
  - size: 20,480 numbers against 2,654,208;
  - optimisation: the vectors use full-batch Adam at learning rate 0.1 with early stopping (150–220 steps); the LoRA uses AdamW at 3e-4, batch size 1, 5 epochs (180–495 steps);
  - contrast sampling: all general questions plus 24 others per step for the vectors, 8 + 8 for the LoRA.
- **`lora_prag_c1`:** `lora_prag` of experiment 16 (PRAG's chat format with passages in context, loss on the whole sequence, 1 epoch), plus contrast.
- **New in the analysis: coverage of each subagent-written fact by the generated pairs.**
  - *evidence passage:* a pair from the passage that holds the fact's evidence sentence has a matching answer. The fact is very likely among the training pairs.
  - *other passage:* only pairs from other passages match. Maybe the same fact, maybe not.
  - *none:* no pair of the document has a matching answer, so the fact is truly held out.
  - Held-out facts: 16 evidence passage, 4 other passage, 10 none (48 / 12 / 30 phrasings). Trained facts: 40 / 3 / 27.

## Results

Q:/A: format. Intervals are 95% bootstrap intervals over facts.

| Run | Numbers | Own training pairs right | Test phrasings (70) | Held-out phrasings (90) | Held-out, by coverage: evidence / other / none (48 / 12 / 30) | Two-step (9) | Leak | General right | General unchanged |
|---|---|---|---|---|---|---|---|---|---|
| Exp. 15 `qa_layers8_all` (vectors, our questions) | 20,480 | 0.91 | 46 | 0 | 0 / 0 / 0 | 3 | 0.10 | 0.99 | 0.47 |
| Exp. 16 `lora_prag` (no contrast) | 2.65 M | 0.18 | 17 | 24 (0.13–0.42) | 16 / 5 / 3 | 0 | 0.06 | 1.00 | 0.09 |
| `vec_prag_layers8_all` | 20,480 | **0.93** | 12 | 19 (0.10–0.34) | 14 / 5 / **0** | 0 | 0.03 | 0.96 | 0.19 |
| `lora_pragqa_c1` | 2.65 M | 0.54 | 19 | **34 (0.22–0.54)** | **26 / 8 / 0** | 0 | 0.07 | 0.99 | 0.19 |
| `lora_prag_c1` | 2.65 M | 0.17 | 14 | 22 (0.12–0.38) | 14 / 3 / 5 | 0 | 0.03 | 0.97 | 0.50 |

Test phrasings of trained facts, by coverage (evidence / other / none, 40 / 3 / 27): exp. 15 `qa_layers8_all` 28 / 1 / 17; `vec_prag_layers8_all` 10 / 1 / 1; `lora_pragqa_c1` 16 / 2 / 1; `lora_prag_c1` 9 / 1 / 4.

### 1. The generated questions explain most of PRAG's gain

- On the generated pairs, our vectors answer **19 of 90 held-out phrasings** (0 on our own questions). That is close to the PRAG LoRA's 24.
- **Both Q:/A: runs answer nothing that the generated pairs don't ask:** 0 of 30 phrasings of uncovered held-out facts, and 1 of 27 test phrasings of uncovered trained facts.
- That is also why test accuracy falls from 46 (exp. 15, our questions) to 12 (generated pairs): the generated pairs cover only 40 of the 70 trained facts.

### 2. On the same data, the LoRA transfers better to new wording

- **Held-out phrasings:** 34 against 19; on covered facts 26 of 48 against 14 of 48.
- **Training pairs:** the LoRA fits fewer (54% against 93%), and still answers more new phrasings. For covered held-out facts, the vectors get 29% of new phrasings while answering 93% of the training pairs; the LoRA gets 54% and 54%. So the vectors fit the exact training wording much more closely than they transfer.
- **Side effects are similar:** general answers 99% against 96% right, both 19% unchanged; leak 7% against 3%.
- This is one seed with different optimisers, step counts and contrast sampling, at 130 times the size. It shows that the LoRA, as trained here, transfers better; it doesn't show which of these differences causes it.

### 3. PRAG's own format and contrast

- **Contrast removes the drift into the document:** general answers mentioning the document's title fall from 67 of 240 (`lora_prag`) to 1 of 240, and 50% are unchanged (9% without contrast).
- **Held-out:** 22 of 90, about the same as without contrast (24).
- **The only runs with hits on uncovered facts are the PRAG-format ones** (3 and 5 of 30). There the passages are in the training input and in the loss. Counting only the first 12 words, 3 and 2 remain; several of the 5 in `lora_prag_c1` mention the answer late in a long reply, or after a wrong one first.

### 4. Scoring check (first 12 words only)

Held-out: `vec_prag_layers8_all` 19 → 18, `lora_pragqa_c1` 34 → 33, `lora_prag_c1` 22 → 15. Test: 12 → 12, 19 → 18, 14 → 10. The Q:/A: runs answer briefly, so the lenient scoring barely matters for them. `lora_prag_c1` replies at length ("The answer should be Anutin Charnvirakul. But wait, …") and gains more from it.

### 5. Learning rate

`lora_pragqa_c1` at learning rate 1e-3 diverged in all 6 documents it reached. At 3e-4, 3 epochs reached 26% of the training pairs on the first document (test run), and 5 epochs 46%.

## Interpretation

- **The per-document store, vector or LoRA, learns what its training questions ask and almost nothing else.** No run trained on question–answer pairs alone answers a fact without a training pair about it. Higher held-out numbers come from training pairs that cover more facts, not from storing the document.
- **"Held-out" facts in experiments 15–16 were not all held out for the generated data.** 20 of the 30 held-out facts have a generated pair with a matching answer. Only the 10 uncovered facts (30 phrasings) test storage beyond the questions.
- **For a fixed set of questions, the LoRA transfers better to new wording than 8 layer vectors,** at 130 times the size. The vectors fit the training wording almost perfectly but transfer less of it.
- **So coverage is a question-generation problem:** more and more varied questions per passage should raise both methods. Answering facts outside the questions would need something other than question–answer training.
- **Limits:**
  - one seed, 10 documents; the held-out results rest on 9–13 facts per run;
  - the LoRA learning rate is not tuned beyond one failed try, and it fits only half of its training pairs;
  - the coverage measure matches answers, not questions. A pair with the same answer may ask something else, and a fact may be covered by a pair with a differently worded answer;
  - loss scaling can skip optimizer steps; how many was not logged.

## What we investigate next

1. **Denser generated questions:** more pairs per passage (e.g. one per sentence), with a check that every subagent fact is covered. Then train vectors and LoRA on them and test on the subagent questions.
2. **Why the vectors transfer less:** more phrasings per generated fact (rewrite each generated question), or fewer steps and less exact fitting.
3. **A LoRA as small as the vectors** (rank 1, a few layers), at a learning rate that doesn't diverge, to separate method from size.
4. **The remaining 54 documents,** once the questions are generated.

## Files

- **`outputs/<run>/`:** `results.csv` (one row per question), `summary.json`, `run.log`, for `vec_prag_layers8_all`, `lora_pragqa_c1`, `lora_prag_c1`.
- **`outputs/lora_pragqa_c1_lr1e-3_diverged/run.log`:** the diverged run.
- **`outputs/smoke/`:** one-document tests (`vec`, `lorac` = PRAG with contrast, `loraqa` = Q:/A: LoRA at 3e-4 with 3 epochs).
- **`outputs/run.sh`, `run2.sh`, `smoke.sh`, `start_after_smoke.sh`, `shutdown_watch.sh`, `timings.txt`, `runner.log`, `shutdown_watch.log`.**
- **Git-ignored, on the GPU PC** (`results/exp17/`). SHA-256:
  - `vec_prag_layers8_all/interventions.pt`: `2931005aaba666a526f87d55edcdabb9c52691e362b30f72e1dd74fbea2232a4`
  - `lora_pragqa_c1/loras.pt`: `cfe79c83a6811b9e3b24aee3dfb381b3686f6cef9a867c69fb041fbe3e83dc3c`
  - `lora_prag_c1/loras.pt`: `14db0b7a6c30453c741b30f4e7253d745ac5d12c2eaa74603c08eaf1c37072fc`
- **`analysis/analyse_prag_matched.py`:** all tables above.
