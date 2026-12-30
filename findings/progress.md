# Progress

One short entry per experiment, newest last. Details are in each experiment's `README.md`.

**Question:** can a function vector (FV) carry document knowledge, such as facts about a fictional person, so the model answers without the document in context?

## 1. Extraction setup run (2026-11-06)

[`2026-11-06_qwen3-4b_extraction_smoke`](2026-11-06_qwen3-4b_extraction_smoke/README.md) · commit `31d6170`

- **What:** first run of the paper's FV extraction on Qwen3-4B, with 6 fictional people × 4 city facts. Corruption shuffles the answers, and the effect is a change in probability (paper defaults).
- **Results:**
  - The model uses the facts in context (23/24 right) and doesn't know them without it (0/24).
  - The head ranking is unusable: 1 of 12 prompts gives 99% of the top-10 effect.
  - FVs of people with the same cities in swapped roles are near-identical (cosine 0.89–0.97, others 0.36–0.49).

## 2. Stable head ranking (2026-11-12)

[`2026-11-12_qwen3-4b_extraction_logprob_otherperson`](2026-11-12_qwen3-4b_extraction_logprob_otherperson/README.md) · commit `e20deb4`

- **Changed from 1:**
  - The effect is a change in log-probability.
  - Corruption uses another person's facts instead of shuffling.
  - There are 4 prompts per person instead of 2.
- **Results:**
  - The ranking is stable: largest single-prompt share 0.07 (was 0.99), split-half top-10 overlap 7/10.
  - All top heads are in layers 24–35.
  - Same-city FVs are still near-identical (0.86–0.97).

## 3. First injection (2026-11-12)

[`2026-11-12_qwen3-4b_injection_smoke`](2026-11-12_qwen3-4b_injection_smoke/README.md) · commit `95c9eb6`

- **Changed from 2:** run 2's FVs are added to bare questions, over 13 layers × 5 scales. They are compared with a same-cities partner's FV, a different-cities person's FV and a random vector.
- **Results:**
  - From scale 2 upward, the own FV gets about 25% right at nearly every layer (best 29%; no vector 0%, random 4%).
  - It pushes one of the person's cities, the same one for every question. The partner's FV does as well (25%), so there's content but no binding.
  - The pushed city appears to follow which fact the extraction prompts asked about most (4 of 6 people).

## 4. Balanced and per-fact FVs (2026-11-12)

[`2026-11-12_qwen3-4b_balanced_and_per_fact_fvs`](2026-11-12_qwen3-4b_balanced_and_per_fact_fvs/README.md) · commit `3b4d08c`

- **Changed from 3:** same heads, different averaging of mean activations.
  - **Balanced FV:** every fact counts equally.
  - **Per-fact FV:** averaged over one fact's prompts only, and injected for that fact's question.
- **Results:**
  - Balanced FVs are still about 25% right and push one city per person. Balancing changed which city wins, not that one wins.
  - The per-fact FV for the fact asked is 100% right from scale 2 upward at nearly every layer. A per-fact FV for a different fact always gives its own city (0% right), so the question never wins.
  - Per-fact FVs encode the city: 0.95 cosine for the same city across different people, 0.56 for one person's different cities.
  - So the averaged FV captures the answer the model was about to give, not knowledge the question can query.

## 5. Learned vector (2026-11-12)

[`2026-11-12_qwen3-4b_learned_vector`](2026-11-12_qwen3-4b_learned_vector/README.md) · commit `56a3dad`

- **Changed from 4:** no extraction. One vector per person is optimised by gradient descent so the frozen model answers that person's 12 training questions. It is added at the last token or at the person's name, at layers 6, 12, 18 and 24.
- **Results:**
  - Training questions are 100% right. Held-out paraphrases are 67–88% right, against 25% for a bag of answers, so one vector can hold 4 bound facts.
  - All held-out errors are another of the person's cities. The "birthplace" paraphrase is the hardest.
  - Last-token vectors answer by question type whoever is asked about, and harm unrelated questions. Name vectors at layers 6 and 12 leave unrelated questions intact (96–100%).
  - So capacity isn't the problem; FV extraction is.

## 6. Context-difference vector (2026-11-12)

[`2026-11-12_qwen3-4b_context_diff_vector`](2026-11-12_qwen3-4b_context_diff_vector/README.md) · commit `56af012`

- **Changed from 5:** no training. The vector is the mean difference in the hidden state with and without the facts in context, taken at the person's name (or the last token), and added there in bare questions.
- **Results:**
  - At the name, 0% right at every layer and scale. At the last token, only layer 24 does anything, and that's the bag-of-answers pattern again (up to 29%).
  - The last-token difference is 95–99% shared by all people. The name difference is about half person-specific, but that part is nearly orthogonal to the working learned vectors (cosine 0.01–0.11).
  - So far, only optimisation gives a working vector; simple extraction doesn't.

## 7. Capacity of learned vectors (2026-11-12)

[`2026-11-12_qwen3-4b_learned_vector_capacity`](2026-11-12_qwen3-4b_learned_vector_capacity/README.md) · commit `b3eed6b`

- **Changed from 5:** a new setup dataset with 8 people × 8 city facts. Learned vectors hold 2, 4 or 8 facts, at the last token or the name, at layers 6 and 12.
- **Results:**
  - Training questions are 100% right for every number of facts.
  - Held-out accuracy falls from 81–94% (2 facts) to 72–84% (4) and 58–77% (8), still 4.6–6.2 times the bag-of-answers baseline at 8 facts.
  - The same facts get worse as more are added (born city 81% → 56% → 44%), and 115 of 116 errors are confusions with the vector's other facts.
  - So one vector fits at least 8 facts, but generalisation to new phrasings suffers from interference.

## 8. Learned vectors per head and per layer (2026-11-12)

[`2026-11-12_qwen3-4b_learned_heads_and_layers`](2026-11-12_qwen3-4b_learned_heads_and_layers/README.md) · commit `e69cbd7`

- **Changed from 7:** instead of one vector, learn one per top-10 FV head (128 numbers each, added to the head's output), or one per layer for several layers. 8 facts per person.
- **Results:**
  - At the last token, every variant beats the single vector on held-out questions (single 69–77%): 10 heads reach 83–92% with 1,280 numbers, and the heads' 8 layers reach 100%.
  - But the most accurate ones answer unrelated questions with the person's cities: capitals drop to 0% ("capital of France?" → "Lisbon"). The single vector keeps 66–81%.
  - So head selection finds an efficient place to intervene, but there the vector overrides every question. Held-out accuracy and side effects have to be measured together.

## 9. Learned key–value memory for heads (2026-11-12, branch `kv-memory`)

[`2026-11-12_qwen3-4b_kv_memory`](2026-11-12_qwen3-4b_kv_memory/README.md) · commit `d95b569` (analysis `5632189`)

- **Changed from 8:** instead of fixed head vectors, each selected head gets learned key–value entries that its own query reads from, like extra tokens in its context.
- **Results:**
  - At the top-10 FV heads it's as accurate as head vectors (88–91% held-out with 8 facts), and capitals again drop to 0%.
  - The memory takes about 80% of those heads' attention whatever is asked, so a person's memory answers other people's questions with that person's cities (100%).
  - In early layers it preserves capitals (75%) but generalises worse (52%).
  - Question-dependent retrieval doesn't emerge, because every training question is about the memory's owner.

## 10. Contrast training (2026-11-15, branch `contrast-training`)

[`2026-11-15_qwen3-4b_contrast_training`](2026-11-15_qwen3-4b_contrast_training/README.md) · commit `5344331`

- **Changed from 7–9:** training adds contrast questions (4 other people's questions and general questions), where a KL loss keeps the model's predictions unchanged. Five interventions, each trained with λ = 0 and λ = 1.
- **Results:**
  - Contrast removes the override. Held-out questions about 3 people never used as contrast get the owner's cities at most 1% of the time (was 45–100%), capitals are never answered with a dataset city, and KL to the unmodified model drops 40–600 times.
  - Held-out accuracy falls 6–16 points, so part of the earlier accuracy was the override. Head vectors 92 → 86%, the heads' 8 layers 100 → 84%, KV memory 88 → 75%, single vectors 72 → 58% (last token) and 66 → 59% (name).
  - At equal side effects, the 10 head vectors are the most accurate per number (86% with 1,280 numbers; bag-of-answers baseline 12.5%). The name vector has the smallest side effects but 59%.

## 11. Contrast-weight sweep and two-hop questions (2026-11-15/16, branch `contrast-training`)

[`2026-11-15_qwen3-4b_contrast_sweep_and_two_hop`](2026-11-15_qwen3-4b_contrast_sweep_and_two_hop/README.md) · commits `5344331` (sweep), `5a25380` (evaluation)

- **Changed from 10:**
  - λ ∈ {0.1, 0.3, 3} for head vectors, the name vector and the key–value memory, plus a second seed.
  - All 21 runs are scored on full generated answers, with two-hop questions ("In which country was X born?"), more general questions, and the memory's attention.
- **Results:**
  - λ = 0.1 already removes most of the override. Larger λ trades held-out accuracy for fewer side effects; a second seed moves accuracy by 3–5 points.
  - Two-hop at λ = 1: the heads' 8 layers 81%, key–value memory 70%, head vectors 44%, single vectors 31–33% (in context 100%, unmodified 2%, bag 12.5%). Head vectors lose two-hop ability as λ grows (91% → 28%); the memory gains it (23% → 70%).
  - With full answers, capitals are 100% right in every contrast run; first-token scoring had understated this.
  - With contrast, the memory is read depending on the question (λ = 1: 67% attention for the owner's questions, 55% for other people's, 28% for general ones; λ = 0: 79–80% for all).

## 12. Head selection by binding effect (2026-11-16, branch `binding-effect`)

[`2026-11-16_qwen3-4b_binding_effect`](2026-11-16_qwen3-4b_binding_effect/README.md) · commit `416d60a`

- **Changed from 2–3:** heads are ranked by how much they raise the right city *relative to the person's other cities* (binding effect), instead of the right city's log-probability. Then the same FV extraction and injection test.
- **Results:**
  - The ranking changes partly: 4 of the top 10 heads are shared, 2 new ones are in layers 20–23, and the rest are still in layers 28–33. The ranking is unstable (split-half overlap 2/10, was 7/10).
  - Injection doesn't improve: best cell 29%, and own FV 21% against 22% for the same-cities partner. Each person's FV still pushes one city for every question.
  - Not a decisive test, because 4 corrupted prompts per person don't give a stable binding ranking.

## 13. Binding effect with the paper's prompt counts, mid-layer heads, faster training (2026-11-16, branch `fast-training`)

[`2026-11-16_qwen3-4b_binding_paper_counts`](2026-11-16_qwen3-4b_binding_paper_counts/README.md) · commits `6fb20c9`, `a01618f`, `ba7be56`

- **Changed from 12:** 100 mean and 25 corrupted prompts per person (the paper's counts), for both the binding and the log-prob ranking; FVs from heads below layer 24 only; and the training speed-ups `--fast` / `--early_stop`.
- **Results:**
  - The binding ranking gets more stable (split-half 4/10, was 2/10), the log-prob one very stable (9/10). Both FVs still push one city per person: own 19–22%, twin 20–23%.
  - FVs from heads below layer 24 do as little as a random vector (3%).
  - More data doesn't move the 25% ceiling. The extraction line is closed.
  - The batched indirect effect is 6–7× faster with the same rankings. `--fast` reproduces experiment 10 exactly; with early stopping, training is 2.4–3.4× faster within seed noise.

## 14. Learned interventions on real documents: wiki2026 pilot (2026-11-20, branch `document-interventions`)

[`2026-11-20_qwen3-4b_wiki2026_pilot`](2026-11-20_qwen3-4b_wiki2026_pilot/README.md) · commit `da7ac37`

- **Changed from 10–11:**
  - 10 Wikipedia articles about 2026 events (816–2,979 words) instead of fictional people; 147 subagent-written, model-filtered questions.
  - Multi-token answers: the loss over all answer tokens, scoring on generated answers.
- **Results:**
  - Test phrasings, with contrast: heads' 8 layers 79%, key–value memory 51%, head vectors 49%, single vector 4% (no intervention 2%). General questions stay right (99–100%), and leakage into other documents is 0–2%.
  - Contrast costs the smaller interventions 19–32 points. On real documents, capacity matters more than on the toy data.
  - Two-step questions: 0/10. Their bridge facts were never trained, so the interventions store only what the training questions ask, not the document.

## 15. Covering the document: held-out facts, document-text loss, two-step over trained facts (2026-11-20, branch `document-interventions`)

[`2026-11-20_qwen3-4b_wiki2026_coverage`](2026-11-20_qwen3-4b_wiki2026_coverage/README.md) · commits `e5d0329`, `058338e`, `104fce7`

- **Changed from 14:**
  - The same 10 documents with 12 facts each, covering the whole text. 30 facts (90 phrasings) are held out of training, and every two-step question's bridge is a trained fact.
  - A language-modelling loss on the document text (as in PRAG), and vectors added at every position.
  - 6 runs, all with contrast; the memory with questions plus text failed three times (out of memory, PC crash, hang) and is left out.
- **Results:**
  - Trained on questions only, no intervention answers any held-out fact (0/90). Test phrasings: 66% for the 8 layer vectors at every position, 51% at the last token, 50% for the memory.
  - The text loss gives 8% of held-out facts (7/90) with the 8 layer vectors, with or without questions. But general questions drop to 86–87% (garbled answers) and trained facts to 44%. The memory learnt nothing from text (loss flat from the first step).
  - Memorising is not answering: on 5 articles the text-only vectors learn the text almost word for word (loss ≤ 0.10), yet answer 2 of 42 held-out and 1 of 33 trained-fact phrasings.
  - Two-step questions: 3/9 at best (unmodified 0/9), although the bridge fact is answered right in 9/9.

## 16. PRAG LoRA baseline (2026-11-23, branch `document-interventions`)

[`2026-11-23_qwen3-4b_prag_baseline`](2026-11-23_qwen3-4b_prag_baseline/README.md) · commit `192bf7a`

- **Changed from 15:** one rank-2 LoRA per document (PRAG's settings, 2.65 M numbers, 130 times the vectors), trained on the same data as `qa_doc_layers8_all`, or on 645 question–answer pairs Qwen3-4B wrote from the documents. Two of four runs failed (out of GPU memory), including the vectors on the generated pairs.
- **Results:**
  - Same data (questions + text, contrast): LoRA 80% of test phrasings against 44% for the vectors, general questions 99% against 86%, leakage 11% against 5%. Held-out facts 8% for both, so that limit isn't specific to vectors. Training budgets were not matched.
  - Generated pairs (LoRA, no contrast): held-out 24/90 (27%, interval 13–42%), test 24%. The pairs cover about 20 of the 30 held-out facts, and the LoRA fits only 18–20% of them, so it is undertrained. In the Q:/A: format 67 of 240 general answers drift into the document, although all count as right.
  - Whether the questions or the LoRA caused the held-out gain is not separated.

## 17. Vectors and LoRA on the generated questions (2026-11-26, branch `document-interventions`)

[`2026-11-26_qwen3-4b_prag_matched`](2026-11-26_qwen3-4b_prag_matched/README.md) · commit `c21be8d`

- **Changed from 16:** memory fix. Vectors and LoRA trained on the same generated pairs, in the same Q:/A: format, loss and contrast. PRAG LoRA rerun with contrast. Facts split by whether a generated pair covers them (held-out: 20 of 30 covered).
- **Results:**
  - Vectors on the generated pairs: held-out 19/90 (0 on our questions), so the questions explain most of PRAG's gain. Test 12/70 (46 on our questions), because the pairs cover only 40 of 70 trained facts.
  - Neither Q:/A: run answers an uncovered fact: 0 of 30 held-out and 1 of 27 test phrasings for both.
  - Same data: LoRA 34/90 held-out against 19 for the vectors (covered facts 26/48 against 14/48), although it fits fewer training pairs (54% against 93%). General questions and leakage similar. One seed, unmatched optimisers.
  - PRAG LoRA with contrast: held-out 22/90; general answers drifting into the document fall from 67 to 1 of 240.
  - LoRA at learning rate 1e-3 diverged; the small LoRA was dropped for time.

## 18. Dense, reworded generated questions (2026-11-27/28, branch `document-interventions`)

[`2026-11-28_qwen3-4b_dense_questions`](2026-11-28_qwen3-4b_dense_questions/README.md) · commit `a501a3c`

- **Changed from 17:** Qwen3-4B writes a question for every sentence, each in three wordings (3,051 pairs instead of 645). Pairs answering a held-out fact are removed, so the 70 test phrasings measure transfer. A LoRA near the vectors' size (98,304 numbers). The full LoRA hung the GPU on every try.
- **Results:**
  - Coverage of the trained facts rises only from 43 to 50 of 70. For the 20 uncovered facts, the generated questions mention the fact but ask for something else. Uncovered facts are never answered (0 of 20).
  - Vectors: 13 of 70 test phrasings (12 in experiment 17), although 93% of the training pairs are right. For 29 of 47 covered facts every matching training pair is right and the test phrasing wrong.
  - Small LoRA at 3e-4: 19 of 70 test phrasings while fitting 27% of its training pairs; undertrained. At 1e-3 it diverged.
  - Held-out facts: 1 and 0 of 90, as intended. One seed, unmatched optimisers.

## 19. Vectors vs PRAG inside PRAG's own pipeline (2026-11-28/30, branch `document-interventions`, TCML cluster)

[`2026-11-30_qwen2.5-1.5b_prag_comparison`](2026-11-30_qwen2.5-1.5b_prag_comparison/README.md) · commit `c2dcb20`

- **Changed from 18:** PRAG's official code, data and settings on Qwen2.5-1.5B-Instruct, reproduced against the paper. Vectors (8 layers, 12,288 numbers per passage) and a small LoRA (83,968) trained inside that pipeline on the same data, loss and optimiser as PRAG's LoRA (2.65 M); each arm tuned with 6 settings on ComplexWebQuestions; finals on PopQA, 2Wiki (comparison, compositional) and wiki2026 in PRAG's format; LoRA seeds on PopQA and wiki2026; controls without passages (unchanged model, another question's LoRAs).
- **Results:**
  - Reproduction: standard RAG matches the paper exactly on all 10 columns, PRAG and combine within 3.4 F1 points in both directions. PRAG's `encode.py` silently saves unusable LoRAs in the run that creates its starting weights.
  - Controls: on ComplexWebQuestions another question's LoRAs reach 0.302 of PRAG's 0.308, and on 2Wiki comparison the unchanged model is best. Stored knowledge shows on PopQA (PRAG 0.216 vs 0.074) and wiki2026 (0.175 vs 0.096).
  - Without passages, vectors store least: PopQA 0.037 (small LoRA 0.044, tuned PRAG LoRA 0.091, PRAG at paper settings 0.216), wiki2026 0.102 (0.123, 0.124, 0.175). Vectors vs small LoRA: −0.019 on PopQA (interval excludes 0), −0.023 on wiki2026 (includes 0).
  - Tuning on ComplexWebQuestions picked settings that store little (PRAG's LoRA 0.091 instead of 0.216 on PopQA). With passages the arms are close on wiki2026 (0.557–0.594, standard RAG 0.528).

## 20. Vectors vs PRAG's LoRA, each with its own best recipe (2026-11-30, branch `document-interventions`, TCML cluster)

[`2026-11-30_qwen2.5-1.5b_prag_best_effort`](2026-11-30_qwen2.5-1.5b_prag_best_effort/README.md) · commit `7d7a2f1`

- **Changed from 19:** every method gets its own recipe and tuned setting instead of identical training. Vectors on all 28 layers with PRAG's recipe (C), with their own recipe (the generated pairs without the passage, loss on the answer; D), on 8 layers (E), and with the contrast term (F). Tuning on PopQA questions 1–100 by the share of answers that contain the answer. Two conditions: only the passage that states the answer, and the 3 retrieved passages merged. Two baselines: unchanged model and the items of another document. Finals on wiki2026 (299 questions, 3 phrasings of 100 facts) and PopQA 101–200.
- **Results:**
  - The tuned LoRA is the paper's setting (lr 3e-4, 2 epochs).
  - wiki2026, single passage, answers that contain the answer: LoRA 0.220 (3 seeds, 0.204–0.227), D 0.130, E 0.074, F 0.074, C 0.040, unchanged model 0.033. D − control +0.100 [+0.040, +0.164]; LoRA − D +0.089 [+0.010, +0.170].
  - Three passages merged: LoRA 0.165; every vector arm at the unchanged model's level (0.037–0.054).
  - Split by whether a generated pair of the passage asks for the answer: asked (129) D 32, LoRA 30, unchanged 2; not asked (170) D 7, LoRA 38, unchanged 8. The vectors store the asked facts as well as the LoRA and no others.
  - 28 against 8 layers: +0.057 [+0.007, +0.111] on wiki2026, the reverse on the tuning set. The contrast term did not help.
  - PopQA 101–200: LoRA 0.542 (single passage) and 0.360 (merged), D 0.194 and 0.150, unchanged 0.181 and 0.170.
  - Limits: one 1.5 B model, one set of generated questions, tuning on PopQA transfers poorly to wiki2026 for the vectors (C: 0.333 in tuning, 0.040 in the final), F and the selection rule were fixed after seeing tuning results.

## 21. Vectors vs PRAG's LoRA on Qwen3-4B, single passage (2026-11-30/12-01, branch `document-interventions`, TCML cluster)

[`2026-12-01_qwen3-4b_prag_single_passage`](2026-12-01_qwen3-4b_prag_single_passage/README.md) · commit `245ae09`

- **Changed from 20:** Qwen3-4B (bfloat16, thinking off) with the training pairs it wrote in experiment 16; only the single-passage condition (the item of the passage that holds the answer); PRAG's LoRA at lr 3e-4 with 2 and 5 epochs, vectors on all 36 layers (92,160 numbers) with the own recipe at 3 learning rates and 2, 5, 10 epochs. No tuning set: every setting is reported.
- **Results:**
  - Share of 299 answers that contain the answer: LoRA 0.284 (2 epochs) and 0.395 (5); vectors at 1e-2 0.084, 0.184, 0.308 (2, 5, 10 epochs); unchanged model 0.023. Both arms were still improving at their last epoch count.
  - Asked by a training pair (171 questions): vectors 92, LoRA 69 (5 epochs). Not asked (128): vectors 0, LoRA 49, unchanged model 4. Exact match agrees (76 against 47; 0 against 39).
  - Side effects of the vectors: on unasked questions 46 of 128 answers start with another trained answer of the passage (LoRA 10); another document's vectors break the answers. At 3e-2 the vectors mostly string their trained answers together.
  - Qwen3-4B's pairs ask 171 of the 299 questions, Qwen2.5-1.5B's 129.

## 22. Vectors vs PRAG's LoRA across model sizes: Qwen3-4B, 8B, 32B (2026-12-09/10, branch `document-interventions`, Galvani cluster)

[`2026-12-10_qwen3-4b-8b-32b_size_ladder`](2026-12-10_qwen3-4b-8b-32b_size_ladder/README.md) · commit `d44b496`

- **Changed from 21:** the same single-passage comparison on Qwen3-4B, 8B and 32B (32B on two A100 cards), each model writing its own training pairs. Vectors saved after 5, 10 and 20 epochs. New baseline: the unchanged model with the answer passage in the prompt. The 4B run is checked against experiment 21 (0.321 for 0.308, 0.405 for 0.395, 0.023 for 0.023).
- **Results:**
  - Share of 299 answers that contain the answer (4B, 8B, 32B): LoRA after 5 epochs 0.405, 0.431, 0.348; highest vector setting 0.388, 0.365, 0.425; unchanged model 0.023, 0.037, 0.057. Every interval of LoRA − vectors includes 0.
  - Asked by a training pair (171, 192, 213 questions): vectors 116, 109, 127; LoRA 70, 82, 78. Not asked (128, 107, 86): vectors 0, 0, 0; LoRA 51, 47, 26. The answer's log-probability shows the same split.
  - The larger models' training pairs ask more of the test questions (57%, 64%, 71%), which moves the overall comparison towards the vectors.
  - Side effects as in 21: on unasked questions the vectors give another trained answer of the passage; at 3e-2 the answers are partly broken and another document's vectors give 0 right answers.
  - **Caveat:** PRAG's answering prompt ends with a blank after "The answer is". After it the models often start with a digit ("2026."). With the passage in the prompt 32B scores 0.669 (4B 0.940, 8B 0.950) and starts 114 of 186 non-digit answers with a digit (4B 5, 8B 4). Generation scores are not comparable across sizes; experiments 19–21 use the same prompt. The cause is inferred, not tested.
  - One seed, no tuning set, both arms still improving at their last snapshot. 9.7 GPU-hours.

## 23. Experiment 22's answers without the trailing blank (2026-12-10 and 12-14/15, branch `document-interventions`, Galvani cluster)

[`2026-12-15_qwen3-4b-8b-32b_no_trailing_blank`](2026-12-15_qwen3-4b-8b-32b_no_trailing_blank/README.md) · commit `bfb41ea`

- **Changed from 22:** the same stored items answer again with the blank after "The answer is" removed (nothing trained); unchanged model, passage in prompt, LoRA (5 epochs), vectors 1e-2 and 3e-2 (20 epochs) on 4B, 8B, 32B. 2.4 GPU-hours.
- **Results:**
  - The blank caused the digit starts (32B passage in prompt: 144 → 0 on non-digit answers). Scores with → without: passage in prompt 0.940 → 0.963, 0.950 → 0.886 (8B cut off at 20 tokens), 0.669 → 0.957; LoRA 0.405 → 0.518, 0.431 → 0.562, 0.348 → 0.552; vectors 1e-2 0.388 → 0.411, 0.355 → 0.508, 0.355 → 0.505.
  - Not asked by a training pair: vectors 1, 1, 5 right (of 128, 107, 86); LoRA 64, 55, 60. Model size does not change the pattern.
  - The vectors' lead on asked questions comes from PRAG's recipe: the LoRA trains pairs 1–2 with the passage in the prompt and answers them 35–50% of the time; on pair 3 (trained without passage, like the vectors) the LoRA is ahead (92–98% against 69–90%; 12–17 facts).
  - The vectors keep talking after the answer on 4B and 8B (232 and 156 of 299 answers), less on 32B (37); the LoRA stops.

## 24. PISCO on wiki2026 (2026-12-10, branch `document-interventions`, Galvani cluster)

[`2026-12-10_mistral-7b_pisco_wiki2026`](2026-12-10_mistral-7b_pisco_wiki2026/README.md) · commit `9ccf7da`

- **What:** the released PISCO compressor (`naver/pisco-mistral`, trained once on 453,000 questions; 8 memory tokens per chunk of ≤128 tokens) on the 299 wiki2026 questions, nothing trained; arms: passage split into chunks, passage cut at 128 tokens, another document's chunks, Mistral-7B with the passage text, without passage. 0.93 GPU-hours.
- **Results:**
  - Answer in the 64 generated tokens: passage text 0.973, PISCO split 0.739, cut 0.569, another document 0.010, no passage 0.040. Split − text −0.234 [−0.304, −0.168].
  - No asked / not-asked split (0.743 / 0.734 with Qwen3-4B's pairs): PISCO never saw questions about these passages.
  - Misses: 41 refusals, 37 lost details (names, numbers, dates). Main score changed from 20 to 64 tokens after seeing the answers (both reported). Not comparable to experiments 20–23.

## 25. Vectors with 3, 10 or 20 training pairs and three losses (2026-12-14/15, branch `document-interventions`, Galvani cluster)

[`2026-12-15_qwen3-4b_more_pairs_losses`](2026-12-15_qwen3-4b_more_pairs_losses/README.md) · commits `38fdcd8`, `e17cd9e`

- **Changed from 23:** Qwen3-4B writes 17 more pairs per passage (81 passages, nested 3 ⊂ 10 ⊂ 20); vectors (lr 1e-2, 5/10/20 epochs) trained with answer cross-entropy, distillation from the model with the passage on the pair's answer tokens, or cross-entropy plus the passage text; answered without the blank. Run without an approved design brief (overnight, untested by the user's choice). 4.4 GPU-hours.
- **Results:**
  - 20 pairs: 0.615 against 0.411 with 3 (+0.204 [+0.120, +0.291]); corrected by hand for scoring errors 0.599 against 0.401. The questions the first 3 pairs ask are not hurt; test questions only a new pair asks: 59 of 96 right. PRAG's LoRA with 3 pairs (exp. 23): 0.518.
  - 20 pairs ask 267 of the 299 test questions; on the other 32 (11 facts): `ce` 0, distillation 2, passage text 6 (2 clearly from the passage).
  - Distillation as built pulls the vectors to the teacher's wording (": **…**"), not the answer: worse with 3 pairs (0.314), level with 20 (0.582).
  - Answers continue after the answer with invented detail (226–243 of 299); 13–14% of the names/numbers there are in neither passage nor question (3 pairs 21%, passage in prompt 8%).

## 26. Vector losses on 10 pairs, tested on held-out pairs and never-asked facts (2026-12-15, branch `document-interventions`, Galvani cluster)

[`2026-12-15_qwen3-4b_vector_losses`](2026-12-15_qwen3-4b_vector_losses/README.md) · commit `dd5a2c9` (written up 2026-12-18)

- **Changed from 25:** vectors on pairs 1–10 per passage with four losses: `ce` (answer and end token), `ce_text` (+ passage text), `kd` (distillation on the answers of the model that sees the passage, first sentence), `kd_text` (both); PRAG's LoRA on the same pairs. New test groups: held-out pairs 11–20 (78 after a hand filter), never-asked facts (53), wiki2026 asked / not asked by pairs 1–10, 365 PopQA questions the unchanged model answers. 3.5 GPU-hours.
- **Results:**
  - Untrained facts (pooled 181): `ce` 0.044, `ce_text` 0.072, `kd` 0.105, `kd_text` 0.127 (`kd_text` − `ce` +0.083 [+0.033, +0.136]); PRAG's LoRA 0.193, unchanged model 0.033, passage in prompt 0.829. No loss teaches the vectors untrained facts in a useful amount.
  - Asked wiki2026 (249): vectors 0.55–0.68 (distillation and passage text +0.12 over `ce`), PRAG's LoRA 0.550.
  - General: every vector arm about 0.45 (−0.55), PRAG's LoRA 0.923; distillation adds refusals in the teacher's style (40–42).
  - `kd_text` became 26b's loss on a near-zero margin (held-out 7 of 78 against 5, 3, 1, unchanged 4).

## 26b. Vectors trained on top of a frozen per-passage LoRA (2026-12-15, branch `document-interventions`, Galvani cluster)

[`2026-12-15_qwen3-4b_lora_plus_vectors`](2026-12-15_qwen3-4b_lora_plus_vectors/README.md) · commit `c6d5f65`

- **Changed from 26** (experiment 26 not written up yet; its baselines are in 26b's outputs): experiment 26's best vector loss (`kd_text`, chosen on a near-zero margin) trained on pairs 1–10 with the passage's frozen LoRA active: experiment 26's PRAG LoRA (P+V), or a LoRA trained only on the passage text, 150 steps, no questions (T+V). Storage check first; controls: the vectors without the LoRA and with another document's LoRA. Test groups: wiki2026 asked / not asked by pairs 1–10, held-out pairs 11–20 (78), never-asked (53), general (365). 4.3 GPU-hours.
- **Results:**
  - The text LoRA stores the passages: given the passage up to a fact it continues with the fact 92–98% of the time (unchanged model 2–10%).
  - Text LoRA alone, no questions: untrained questions (pooled 181) 0.320, more than PRAG's LoRA (0.193; +0.127 [+0.039, +0.212]) and vectors alone (0.127); asked 0.337 (PRAG 0.550); general 0.871 (PRAG 0.923).
  - T+V: asked 0.731, untrained 0.182 (−0.138 [−0.213, −0.063] against the text LoRA alone, in all three groups), general 0.501. The vectors are not a reader: they add the trained answers and override the LoRA's. With another document's LoRA they answer 0.11 of asked questions (trained alone: 0.671).
  - P+V: asked 0.755 (+0.205 against PRAG's LoRA), untrained 0.204 (+0.011 [−0.051, +0.074]), general 0.515 (−0.408). Not ruled out: the asked gain comes from the vectors' training format (no passage in the prompt), not from the vectors.

## 26c. Vectors on a frozen LoRA with protection terms, against the LoRA trained further (2026-12-16/17, branch `document-interventions`, Galvani cluster)

[`2026-12-17_qwen3-4b_lora_vectors_protection`](2026-12-17_qwen3-4b_lora_vectors_protection/README.md) · commit `25e40ca` (+ `f3f2664`)

- **Changed from 26b:** the vectors on a frozen LoRA get loss terms that keep the model unchanged where no pair asks for a change: per step 2 general PopQA questions (and in some arms 2 extra questions about the passage) with KL to the LoRA-only model, λ = 1 (one arm 0.3), one arm with the passage text as KL instead of cross-entropy. Arms PG, PGQ, PGQ03, PGX on PRAG's LoRA, TGQ on the text LoRA; controls C (fresh LoRA, the vectors' loss) and C′ (PRAG's LoRA trained further with PGQ's loss and protection). 16.3 GPU-hours, 4.0 of them lost to teacher time limits set too short.
- **Results:**
  - Protection brings P+V's general score from 0.515 to 0.80–0.81 (PG − P+V +0.299 [+0.249, +0.348]) and keeps the asked gain (0.73–0.77), but stays 0.11–0.13 below PRAG's LoRA (0.923). Extra-question distillation, passage-text KL and λ 0.3 change nothing measurable.
  - C′ beats every vector arm: asked 0.807 (vector arms −0.04 to −0.08 against it), general 0.923 (unchanged against PRAG's LoRA). The asked gain of 26b came from more training on the questions, not from the vectors; as an add-on to PRAG they are not useful.
  - Untrained questions (pooled 181): all PRAG-based arms, C and C′ within ±0.03 of PRAG's LoRA (0.193).
  - TGQ (text LoRA + protected vectors): untrained 0.298, close to the text LoRA alone (0.320; −0.022 [−0.094, +0.048]) and +0.116 [+0.035, +0.197] over unprotected T+V, asked 0.659 (+0.32 over the text LoRA), general 0.732 (−0.14). No C′-style control for the text LoRA yet; TGQ's protection teacher hedges.
  - Found after the run: the protection's end-token term after answers cut at the first sentence also trains "stop after one sentence" (same in C′).

## 27. Per-passage memory formats on the plain model (2026-12-17, branch `document-interventions`, Galvani cluster)

[`2026-12-18_qwen3-4b_memory_formats`](2026-12-18_qwen3-4b_memory_formats/README.md) · commit `b869705`

- **Changed from 26c** (and from the experiment 27 plan of 2026-12-15, whose stage A needed a promising arm of 26): no LoRA; one item per passage in four formats with the same loss (`kd_text` + KL to the unchanged model on 2 general questions per step, full KL incl. the position after the answer): V vectors at every position, S vectors only from "The answer is" on, G vectors scaled by a learned per-token gate, K a prefix of 4 key/value slots per layer that the question attends to. Bar for larger models: untrained ≥ 10 points above V and general ≥ 0.90. 4.4 GPU-hours.
- **Results:**
  - Untrained questions (pooled 181): V 0.149, S 0.122, G 0.177, K 0.144; K − V −0.006 [−0.063, +0.052]. No arm meets the bar; all far below the text LoRA (0.320; K −0.177 [−0.262, −0.094]). A question-dependent read does not store untrained facts with this training signal.
  - General (365): protection alone takes the vectors from 0.458 to 0.800; G reaches 0.953 (G − V +0.153 [+0.112, +0.195]; G − PRAG LoRA +0.030 [0.000, +0.063]), S 0.885, K 0.904. G's gate: mean 0.52 on its own pairs, 0.14 on the protection questions.
  - Asked (249): G 0.711 (+0.161 over PRAG's LoRA), but a fresh LoRA with the same steps does better (G − C −0.076 [−0.141, −0.008]; general +0.038).
  - Every format trained on question–answer pairs (vectors, span-only, gated, prefix, LoRA) stores answers to the asked questions and little beyond; only the passage-text LoRA reaches untrained facts.

## 28. Gated vectors against a LoRA with the same loss and protection, Qwen3-8B (2026-12-18, branch `document-interventions`, Galvani cluster)

[`2026-12-18_qwen3-8b_gated_vs_lora`](2026-12-18_qwen3-8b_gated_vs_lora/README.md) · commit `1a4a8c1`

- **Changed from 27:** Qwen3-8B; G (gated vectors, 294,948 numbers per passage) against a fresh LoRA without protection (C) and a fresh LoRA with exactly G's loss and protection (CG, 3,538,944 numbers, never run on 4B). 4B's pairs 1–10 for training, 8B teachers; general test set: the 418 of 600 PopQA rows the unchanged 8B gets right; answers to 40 tokens, scored at 20 (main) and 40. 5.45 GPU-hours.
- **Results:**
  - General (418): G 0.962, CG 0.952, C 0.902. G − CG +0.010 [−0.007, +0.026]; CG − C +0.050 [+0.019, +0.081]. G's 4B edge over the LoRAs came from the protection, not from the gated vectors.
  - Asked (249): C 0.727, CG 0.691, G 0.606; G − CG −0.084 [−0.153, −0.008] (40 tokens −0.068 [−0.137, +0.004]). G's misses are wrong details ("3.5 stars" for "4.75"), mostly not cut-offs.
  - Untrained (pooled 181): G 0.193, CG 0.177, C 0.166 (unchanged 0.066, another document's item 0.066–0.099); size does not help (4B G 0.177).
  - Net: with the same training, gated vectors match the LoRA on general questions and reach 88% of its asked share with 12× fewer numbers. Gate: 0.50 on own pairs, 0.09 on protection questions.
  - Passage in prompt 0.880 on asked is cut off at 20 tokens (33 of 34 misses end mid-sentence); G and CG answer at length (mean 33 tokens on general, C 10).

## 30. LoRAs as small as the gated vectors, and three seeds of every arm, Qwen3-8B (2026-12-18/19, branch `document-interventions`, Galvani cluster)

[`2026-12-19_qwen3-8b_size_matched_lora_seeds`](2026-12-19_qwen3-8b_size_matched_lora_seeds/README.md) · commit `a587372`

- **Changed from 28:** two LoRAs with as many numbers as G (294,912 per passage), trained exactly like CG: L1 rank 1 on `o_proj` in all 36 layers, L2 PRAG's MLP modules at rank 2 in layers 9, 18, 27 (lr 3e-4 for both, chosen on the smoke passages; larger rates diverge). Seeds 0–2 of every arm (G, CG seed 0 = experiment 28; a seed shuffles example and protection order and sets a LoRA's starting weights). Comparisons on the mean over seeds. 13.7 GPU-hours; the 8 LoRA jobs of the first submission failed on a faulty node (`galvani-cn228`) and were resubmitted.
- **Results:**
  - Seed means (asked / untrained / general): G 0.620 / 0.193 / 0.958, L1 0.648 / 0.236 / 0.972, L2 0.645 / 0.201 / 0.970, CG 0.711 / 0.193 / 0.954.
  - At equal size the LoRAs match or slightly beat G: L1 − G +0.028 [−0.013, +0.070] asked, +0.042 [+0.007, +0.081] untrained, +0.014 [0.000, +0.030] general; L2 − G similar. G's size advantage was a property of size, not of steering vectors.
  - Size costs a little on asked questions only: L1 − CG −0.063 [−0.104, −0.021], L2 − CG −0.066; general +0.016 to +0.018.
  - G − CG over seeds −0.091 [−0.145, −0.037] (each seed −0.084 to −0.096): real.
  - Run-to-run spread: asked shares move by at most 0.06 between seeds, general by at most 0.012; a seed changes which questions succeed more than how many.

## 32 and 34. Transcoder features as fixed gates, Qwen3-8B (2026-12-28 to 12-30, branch `document-interventions`, Galvani cluster)

[`2026-12-30_qwen3-8b_transcoder_gates`](2026-12-30_qwen3-8b_transcoder_gates/README.md) · commits `3fa9239`, `154ea1e`, `3fc1538` (scripts identical)

- **Changed from 30:** the gate is not trained but taken from a public transcoder: 72 features per passage (2 per layer) that respond to the passage; only their output vectors are trained (294,912 numbers, as G and L1), with experiment 30's data, loss and test sets. Control: random gates (R). One seed. 3.25 GPU-hours.
- **Results:**
  - 32: the own features fire on 0.937 of the passage's questions and 0.010 of the general ones (another document's 0.212, random gates 0.493 / 0.086); they separate facts only weakly (+0.106 [+0.037, +0.181]). GO.
  - 34 (asked / untrained / general): T 0.289 / 0.127 / 0.983, R 0.257 / 0.149 / 0.900, G 0.620 / 0.193 / 0.958. T − R +0.032 [−0.036, +0.104] on asked, +0.084 [+0.055, +0.112] on general; T − G −0.331 [−0.407, −0.254] on asked.
  - Transcoder features protect general questions but store no more than random gates. T answers 0.181 of the asked questions on which few gates fire and 0.410 where many do; G 0.60–0.64 on the same groups.
  - **Caveat:** T's learning rate (1e-1) was the largest one tried and T fits its examples worst (loss 0.216, R 0.080, G 0.025).

## 33. The released Doc-to-LoRA hypernetwork on our passages, Qwen3-4B-Instruct-2507 (2026-12-30, branch `document-interventions`, Galvani cluster)

[`2026-12-30_qwen3-4b_doc_to_lora`](2026-12-30_qwen3-4b_doc_to_lora/README.md) · commit `154ea1e`

- **What:** nothing trained; a network by others reads each passage once and writes a LoRA (3,538,944 numbers). Own passage, another document's, no passage, passage in prompt. 1.05 GPU-hours.
- **Results (64 tokens):**
  - Untrained questions (181): 0.591, against G 0.225 and L1 0.267 (8B, 40 tokens); − G +0.366 [+0.280, +0.453]. Another document's LoRA 0.022, passage in prompt 0.724. In 20 tokens 0.398 against G 0.193.
  - Asked (249): 0.659, against G 0.712 and CG 0.801. General: 0.916 of the 442 the model gets right without a LoRA.
  - First store here that answers facts nobody asked about in a useful amount. The comparison crosses models, prompts and answer lengths; G has 12× fewer numbers.
  - The passage in the prompt is not a clean upper limit: 73 of its 85 wrong answers sound like refusals (events in 2026).

## Next

Experiments 23–25: without the trailing blank the vectors (0.41–0.51) and PRAG's LoRA (0.52–0.56) are level on all three sizes, the vectors still answer only what their training pairs ask, and 20 generated pairs per passage instead of 3 raise the vectors to 0.60 on 4B. A trained compressor (PISCO, experiment 24) keeps 0.74 of the passage with no asked / not-asked gap.

**Experiments 26b–27 (2026-12-15 to 12-17):** trained vectors are not a useful add-on to PRAG's LoRA (C′ beats them), and no format trained on question–answer pairs (vectors, span-only, gated, prefix) answers untrained facts; a learned gate removes the vectors' damage to general questions (0.953). Only the passage-text LoRA stores untrained facts (0.320), and protected vectors on it (TGQ) keep most of them while adding the asked gain. Stage A of the old experiment 27 plan (larger models) does not run.

**Experiment 28 (2026-12-18, Qwen3-8B):** a LoRA trained with exactly G's loss and protection (CG) matches G on general questions (+0.010) and beats it on asked questions (−0.084 for G); untrained facts stay at 0.17–0.19 for every arm. Gated vectors are a 12× smaller store with the LoRA's general behaviour and about 88% of its asked share, not a better one. 32B not planned for now (the user's decision).

**Experiment 29 (code `2203839` and later, not recorded here yet):** combining several passages' items at answer time with BM25 distractors.

**Experiment 30 (2026-12-18/19, Qwen3-8B):** LoRAs as small as G (L1 rank 1 on `o_proj`, L2 MLP in 3 layers) match or slightly beat G on every group, and stay 0.06–0.07 below the 12× larger CG on asked questions only; G − CG −0.091 holds over 3 seeds, run-to-run spread ≤ 0.06. Gated vectors are a working compact store of the asked facts with no advantage over a LoRA of the same size; no question–answer-trained format stores untrained facts (0.19–0.24, the 4B text LoRA 0.320).

**Experiment 31 (brief approved 2026-12-19, code `100ca01`, not yet submitted), Qwen3-8B:** how few numbers per passage still store the asked facts, and whether a decoder shared over passages beats a fixed random projection. A: per passage a code z (d = 1k, 8k, 64k numbers, half for the vectors, half for the gate direction, plus 36 gate biases) mapped by a fixed orthogonal random projection to G's v and w; every passage, 220 steps, code lr 1e-2 or 3e-2 chosen per d on the smoke passages. C: a decoder (MLP of [z; layer embedding], hidden 1024) for v and a gate sigmoid(w·rms(h) + b + u·z), shared over the training passages, and a code z (d = 1k, 8k) per passage; one split by document (≥ 20 test passages, the rest train), phase 1 trains shared part and training codes together (40 epochs), phase 2 only the test passages' codes (220 steps, shared part frozen); shared lr from 1e-4 / 3e-4 / 1e-3 on the smoke passages. B (shared gate alone) dropped, and only the own item answered, to keep the cost at about 7.5–8 GPU-hours. Loss, protection, test sets and scoring as experiment 28/30; C is scored on the test passages' questions only (about 65 asked, intervals about ±0.12), compared with A on the same questions. Items are exported as G's tensors and answered with `exp28_eval.py`. Submit: `bash prag_comparison/exp31_submit.sh` (runs the setup on the login node, then 7 jobs).

**Experiments 32–36 (code `50b31d9`, fixed in `1071c46`; first submitted 2026-12-28, when 32, 33, 35 setup and 36 lr failed on errors in the code or environment; the baselines and training data of 36 are done):** `bash prag_comparison/exp32to36_setup.sh` (login node), then `bash prag_comparison/exp32to36_submit.sh [32 33 34 35 36]`. Estimated about 25 GPU-hours.
- **Status 2026-12-30:** 32, 33 and 34 finished and written up (sections above). 35: baselines done, G, L1 and CG still training at the last sync. 36: the short test is done, the long run is prepared.
- **36, learning-rate run at 1e-4 (5,000 passages, output scale 1):** no passage-specific learning after 800 steps (validation loss own item 1.289, another passage's 1.286) and training got worse after step 400 (1.56 to 2.79; protection 0.40 to 1.88). 4B without / with the passage: SQuAD 0.100 / 0.823, PopQA 0.021 / 0.857.
- **36, short test (`3fc1538`; 64 passages, 1,000 steps, output scale 1 / 0.3 / 0.1):** the network can write passage-specific items: training loss with the own item 0.001 / 0.001 / 0.002, with another training passage's 4.81 / 4.85 / 4.35; answers starting exactly with the target 49 / 48 / 50 of 64 (another passage's item 3 / 4 / 5). It could be recognising 64 passages without reading them; on unseen passages own is only slightly better (4.57 / 4.63 / 3.99 against 4.95 / 4.94 / 4.36). Highest training loss of a step between 200 and 400: 3.13 / 0.55 / 0.72.
- **36, long run (code `bef1f8b`, brief sent 2026-12-30, not yet approved or submitted):** all SQuAD training passages (about 17,460), 16,000 steps (about 7 passes), output scale 0.1, lr 1e-4, seed 0. Stops itself at step 4,000 if the own item is not better than another passage's on 200 unseen passages, or when the training loss gets 1.5 times worse than its best; answers all test sets with the best checkpoint. Compared with 4B G trained per passage (experiment 27: 0.711 asked, 0.177 untrained, 0.953 general). Submit: `bash prag_comparison/exp32to36_submit.sh 36l`. Estimated 5 GPU-hours.
- **35, data:** all 140 PopQA questions ask for an occupation (as all of PRAG's 300); a training pair contains the answer for 66 of 140 (PopQA) and 222 of 300 (SQuAD).
- **32, transcoder check (Qwen3-8B, nothing trained):** do 2 features per layer that are specific to a passage fire on questions about it? GO if the own features recognise ≥ 50% of the passage's questions at a 10% false-positive rate on general questions, beat matched random directions and another document's features, and differ between facts (all three question sets; only 14 passages have two wiki2026 facts).
- **33, Doc-to-LoRA:** the released hypernetwork for Qwen3-4B-Instruct-2507 on the wiki2026 questions; own passage, another document's, no passage, passage in prompt.
- **34, option A (only if 32 says GO):** the features of 32 as fixed gates on the MLP output, trained output vectors, against random gates (R).
- **35, new test sets (Qwen3-8B):** G, L1, CG (seed 0) on 140 PopQA passages (1 question each, PRAG's data) and 60 SQuAD dev passages (5 questions each); 10 training pairs per passage by Qwen3-4B.
- **36, hypernetwork (Qwen3-4B frozen, 32.8 M trained numbers):** reads a passage once and writes G's vectors and gates (184,356 numbers). Trained on 1,000 / 5,000 / all SQuAD training passages with G's distillation loss and protection, equal steps; tested on SQuAD dev, PopQA and wiki2026, own and another document's item.

**Open (no brief yet):** the control missing for TGQ (text LoRA trained further on pairs 1–10 with protection); a test of G's gate on questions in another style than its protection questions.

Also open (see `ideas.md`, 2026-11-30 and 2026-12-10): a contrast loss over the whole answer on unrelated questions; a trained encoder for vectors (as PISCO for tokens); combining several passages without summing the vectors.
