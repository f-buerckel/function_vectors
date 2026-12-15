# Ideas

Ideas to try later. Each entry names the commit it refers to.

## Corrupted prompts without contradicting answers (2026-11-12)

**Code at the time:** commit `e20deb4ece18581b6c01cb279e0a2385a55cb5fe` (branch `qwen-fv-extraction`)

**Problem with shuffled corruption.** The default corruption shuffles a person's answers. The query asks about one of the demonstrated facts, so the corrupted prompt usually states a wrong answer to the very question asked (for example "born in Oslo", then "where was she born?"). A head only scores if its patch overrides that explicit evidence, which is a different ability from supplying a missing fact, and not what the FV has to do later. In about a quarter of shuffles the queried answer stays in place, so the prompt isn't corrupted at all.

This differs from the paper: there, the query is a word that doesn't appear in the demonstrations, so shuffled labels hide the task without contradicting the query's answer.

**Options:**

1. **Other-person corruption.** Demonstrations from a person who shares none of the answers, so the queried answer is absent and nothing contradicts it. Implemented in `e20deb4` as `--corruption other_person` and running now with `--effect logprob --n_ie_trials 4`.
2. **Zero-shot corruption.** The bare question with no demonstrations. This is exactly the prompt the FV is injected into later, so it ranks heads by what we actually need. Not implemented yet.

**Catch for zero-shot.** The repo maps each token of the corrupted prompt to positions of a full ICL prompt with the same number of demonstrations (`compute_duplicated_labels` with `get_dummy_token_labels(n_shots)`). With no demonstrations, the last token would map to an early position, so the wrong mean activation would be patched without any error. The last token must be mapped explicitly to the dummy prompt's last slot (`query_predictive_token`).

**To compare:** run both corruptions on the same people, then compare the top-head overlap between them and their ranking stability.

## Per-person head selection (2026-11-12)

**Code at the time:** commit `e20deb4ece18581b6c01cb279e0a2385a55cb5fe` (branch `qwen-fv-extraction`)

**Current approach.** Following the paper, one set of top-10 heads is chosen from the indirect effects pooled over all people. Each person's FV sums that person's mean activations over these shared heads, so FVs differ through the activations, not the heads.

**Why question it.** The paper showed that a shared head set is robust for functions (tasks). That doesn't mean it holds for knowledge: the heads that carry one person's facts could differ from another's, and a shared set may miss them.

**Idea.** Rank heads separately for each person, using only that person's corrupted prompts, and build their FV from their own top 10.

**What it would show.** An upper bound on what shared heads lose. If per-person heads clearly beat shared ones, head choice depends on the knowledge and the shared-head assumption doesn't carry over from tasks.

**Caveats:**
- **Leakage:** selection uses the person's correct answers. Select with the extraction paraphrases and test only on held-out paraphrases.
- **Noise:** 2–4 prompts per person is too few to pick 10 of 1152 heads. In the 6 Nov run, per-person top-10 sets shared only 0–5 heads. This needs more corrupted prompts per person, at about a minute each.
- **Cost:** every new document would need its own indirect-effect sweep (1152 forward passes per prompt), instead of about 10 forward passes for mean activations. This matters for the PRAG comparison.
- **Comparability:** FVs built from different heads live in different coordinates, so cosine similarity, mean subtraction and the twin test become harder to interpret.

**To compare:** per-person against shared heads on the same people and held-out questions, once injection works.

## Directions from a discussion on avoiding per-document questions (2026-11-27)

**Code at the time:** commit `c21be8d925a2cc195ec3988f9fba842e86467bcd` (branch `document-interventions`)

**Core problem.** PRAG-style modules and our learned vectors are trained on generated questions about each document, so what they learn is limited to those questions. Training on the document text alone stores facts that the model can't retrieve when asked (Allen-Zhu & Li, Physics of LMs 3.1). The ideas below separate *storing* a document, which needs no questions, from *retrieving* from storage, which is a general skill learned once across many documents.

Literature claims below come from abstracts, search snippets or memory and are not checked against the full papers.

### 1. Context distillation instead of answer cross-entropy

**Idea.** Keep the exp 17 carrier (one learned vector per layer) and swap only the objective. Teacher: frozen model with document + question. Student: frozen model with question + vectors. Loss: KL between their distributions over the teacher's answer tokens, optionally plus matching hidden states at question and answer positions (Deep Context Distillation, Caccia et al. 2025).

**Prompts.** Generated questions mixed with generic ones (summarise, continue, paraphrase), plus unrelated questions so the vectors learn to stay silent.

**To compare:**
- Cross-entropy against distillation, same vectors. If distillation wins, the objective was the bottleneck; if both plateau at the same level, the carrier is.
- A LoRA trained with the identical distillation loss, to tell a weak objective from a weak carrier.
- Vectors added at all positions against only the last token (global mode against lookup cue).
- Accuracy against document length for vectors and LoRA, as a direct measure of the vectors' capacity.

**Test of the core problem.** Train on some question types (who/what), evaluate on held-out ones (when/how many, paraphrased, multi-hop).

### 2. Shared reading vector plus text-only document modules

**Idea.** Combines PRAG, function vectors and context distillation. Each document gets a LoRA trained only on its text, or by distillation on its chunks, with no questions about it. One vector shared by all documents encodes the task "answer from what the module stored". Questions are needed only once, on a set of training documents.

**Hypothesis.** Text-only fine-tuning stores the facts but leaves them unretrievable; if retrieval is a general skill, one vector can carry it across documents.

**Two ways to get the vector:**
1. Extracted, FV style: mean last-token activation difference between the model with the document in context and the LoRA model without it, over many (document, question) pairs. Needs only forward passes.
2. Trained: freeze the per-document LoRAs and optimise the shared vector by distillation across the training documents.

**Experiments:**
- QA on held-out documents with text-only LoRAs, with and without the vector. References: standard PRAG (QA-trained LoRA) and the document in context.
- Transfer of a vector built from some question types to others.
- Layer sweep for where the vector is added; activation patching between teacher and student to see where they diverge.
- Ablation: vector on the base model without a LoRA. A gain there means it leaks answers or priors rather than unlocking stored knowledge.

**Check first that the facts are stored:** after text-only fine-tuning, prompt with the passage's own preceding sentences and see whether the model completes the fact. If it doesn't, no vector can help.

**Possible overlap:** *Decoupling Knowledge and Task Subspaces for Composable PRAG* (arXiv 2604.26768) and Jiang et al. 2024 (instruction tuning before continued pretraining). Read before building.

#### 2b. Two stages per document: text LoRA, then vectors that activate it (added 2026-11-27)

**Idea.** The per-document version of idea 2. Stage 1: train a LoRA on next-token prediction of the document text, so the whole document goes into the weights without any questions. Stage 2: learn vectors added to the residual stream at chosen layers and positions, trained on QA about that document. The hope is that the vectors don't store answers but learn to *activate* knowledge already stored in the LoRA, so the model can answer questions that weren't trained, as long as the facts are in the text.

**Why the LoRA should stay frozen in stage 2.** If it is trainable, the easiest way to reduce QA loss is to store the training answers in the LoRA itself, and the bottleneck comes back. The vectors have little capacity, so with a frozen LoRA they can't memorise the answers and have to learn to read from it. Less protective options if the LoRA has to adapt:
- Trainable LoRA, but keep the next-token loss on the document alongside the QA loss.
- Trainable LoRA with a much lower learning rate, or only some layers.

**Experiment.** Same document; test questions drawn from types held out from training.

| Setup | Stage 1 | Stage 2 |
|---|---|---|
| A: standard PRAG | — | LoRA on QA |
| B: text only | LoRA on next tokens | — |
| C: LoRA frozen | LoRA on next tokens | vectors on QA |
| D: everything trainable | LoRA on next tokens | vectors + LoRA on QA (optionally + next-token loss) |

**Reading the results:**
- C or D beats A on held-out questions: stage 1 reduced the question bottleneck.
- C works: the vectors act as a reader of stored knowledge. This is the most interesting outcome.
- D ≈ A: QA training overwrote stage 1.
- B fails but C succeeds: facts were stored, and retrieval was the missing piece.
- Control: the same vectors on the base model without the LoRA. A gain there means they carry answers or priors, not activation.

**Check first that the facts are stored.** After stage 1, prompt with the passage's own preceding text and see whether the model completes the facts. If not, the bottleneck is storage and C and D can't work. The LoRA would then need paraphrase augmentation (Allen-Zhu & Li) or distillation first. *Rethinking LoRA Memory Through the Lens of KV Cache Compression* (arXiv 2606.05698) reports next-token-only document LoRAs stay close to the base model's no-context behaviour, so this check may fail.

**Afterwards.** If C works per document, test whether vectors learned on other documents work on a new one (idea 2). That removes per-document questions entirely. Jiang et al. 2024 and Allen-Zhu & Li suggest the retrieval skill transfers across documents.

**Cost.** Per document this is a few hundred steps per stage on one short text, minutes on one GPU for a few-billion-parameter model. It only gets expensive across thousands of documents.

**Related work (abstracts only, none does this exact combination):**
- Caccia et al. 2025, Knowledge Modules (arXiv 2503.08727): document LoRAs plus a separate "Knowledge Extractor" LoRA for QA. Same structure with a LoRA in place of vectors, but the document modules are trained by distillation, not next-token prediction.
- D-PRAG / Orthogonal Subspace Decomposition (arXiv 2604.26768, code https://github.com/oneal2000/OSD): a shared Task LoRA plus per-document Knowledge LoRAs in an orthogonal subspace.
- Simple Mechanistic Explanations for Out-Of-Context Reasoning (arXiv 2507.08218): fine-tuning LoRAs behave largely like steering vectors, so vectors and LoRA may do overlapping jobs.
- Cache2LoRA (arXiv 2610.24107): not read yet, looks relevant.

### 3. Hidden tokens per sentence as extreme input compression

**Idea.** One learned token per document sentence, placed before the question, optimised per document by distillation (question tokens attend to these tokens as they would to the document in the teacher). Roughly 20–30x compression; one token per paragraph would be about 100x.

**Design choices:**
- Input embedding only (`d_model` parameters per token) against keys and values at every layer (L times more, more capacity).
- Initialise each token from the teacher's hidden state at the end of its sentence (Cartridges reports initialisation matters).
- Auxiliary loss without questions: each token reconstructs its own sentence. Combined with distillation, this reduces the dependence on questions.
- Train a document's tokens jointly, so references across sentences ("she" in sentence 5) still resolve.

**Evaluation:**
- Sweep the ratio: one token per half sentence, sentence, two sentences, paragraph.
- Baseline at the same token budget: a plain-text summary with as many ordinary tokens as hidden tokens. Learned tokens have to beat it to justify the training cost.
- Split questions into exact details (numbers, names) and gist; compression usually loses details first.
- Check whether a question attends to the token of the sentence that holds the answer.

**Relation to existing work.** xRAG maps a retriever embedding to one token per passage with a trained projector (no cost per document, loses details and multi-hop). Cartridges optimises keys and values per corpus without tying them to sentences. Kuratov et al. 2025 optimise one input vector per text for reconstruction only. ICAE uses an encoder to produce memory tokens. Per-document optimisation + sentence-level tokens + distillation in one method: no paper known to us, but not searched yet.

### 4. Carrier spectrum at matched parameter counts

**Idea.** Train carriers of increasing capacity with the same distillation loss and place them on one curve of recall against parameters:
1. One vector per layer added everywhere (acts mostly as a mode switch).
2. A few prefix positions per layer (read selectively by attention).
3. Many prefix positions with learned keys and values (Cartridges).
4. LoRA as reference.

**Counts for Llama-3.1-8B.** A vector per head, layer and position in each head's own space costs `L · d_model` = 131k parameters per position (a full `d_model` vector per head collapses to the same thing). 100 positions ≈ 13M. A rank-8 LoRA on q and v ≈ 3.4M, equal to about 26 positions.

**Expected result.** If the constant vector is much worse on fact recall but equal on style or task behaviour, that confirms the split between mode (vector) and facts (positions or LoRA).

### 5. Residual-stream diagnostics for learned vectors

Measurements motivated by the residual stream as a limited shared memory (Elhage et al. 2021, *A Mathematical Framework*; Elhage et al. 2022, *Toy Models of Superposition*):
- **Where the document acts:** run a question with and without the document in context and take the hidden-state difference per token and layer. If it concentrates on entity tokens and the last token (as in Geva et al. 2023), target those positions and layers.
- **Relative size:** the vector's norm as a fraction of the residual norm per layer. Residual norm grows with depth, so layer comparisons may otherwise measure scale, not location.
- **Overlap between documents:** cosine similarity and subspace overlap of vectors for different documents. A shared subspace predicts interference when combining several.
- **Content:** project vectors onto unembedding directions and onto the top principal components of activations with the document in context.

### Considered and set aside: locating facts by weight changes

Tracking which parameters change most during text fine-tuning, per step and passage, to find where each fact is stored. Probably won't work: updates are diffuse, later steps overwrite earlier ones, and localisation barely predicts the best layer to edit (Hase et al. 2023). A per-passage weight delta is also just a per-passage adapter again. Activation patching (idea 5) is the better localisation tool.

### References

- Caccia et al. 2025, Deep Context Distillation: https://arxiv.org/abs/2503.08727
- Eyuboglu et al., Cartridges (ICLR 2026): https://arxiv.org/abs/2506.06266
- Cartridges at Scale: https://arxiv.org/abs/2606.04557
- Doc-to-LoRA (ICML 2026): https://arxiv.org/abs/2602.15902
- Context Distillation as Latent Memory Management: https://arxiv.org/abs/2605.28889
- Knowledge-distilled parametric RAG (Findings of ACL 2026): https://arxiv.org/abs/2509.01088
- Decoupling Knowledge and Task Subspaces for Composable PRAG: https://arxiv.org/abs/2604.26768
- Where Should a Document Live: https://arxiv.org/abs/2609.17346
- Rethinking LoRA Memory Through the Lens of KV Cache Compression: https://arxiv.org/abs/2606.05698
- Simple Mechanistic Explanations for Out-Of-Context Reasoning: https://arxiv.org/abs/2507.08218
- Cache2LoRA: https://arxiv.org/abs/2610.24107
- A Mathematical Framework for Transformer Circuits: https://transformer-circuits.pub/2021/framework/index.html
- Recalled but not looked up here: Allen-Zhu & Li (Physics of LMs 3.1), Jiang et al. 2024, Geva et al. 2023, Hase et al. 2023, Kuratov et al. 2025, xRAG, ICAE, KBLaM, Snell et al. 2023.

## Contrast over the whole answer, and a general-question check in PRAG's pipeline (2026-11-30)

**Code at the time:** commit `4570ef576e79df6f5180aba379ceb007c7dc0b17` (branch `document-interventions`)

**Problem.** In `src/learn_document_intervention.py` the contrast loss is a KL to the unmodified model at the first answer position only. It was carried over from the toy data (experiments 10–11, single-token answers); experiment 14 extended the question loss to all answer tokens, but not the contrast. Nothing constrains the tokens generated after the first.

**Where it showed.** Experiment 15: with the document-text loss, the every-position 8 layer vectors learn to continue the article at every position, and general questions fall to 86–87% with garbled continuations ("Albert N. W. S. E. H. H. H…", "A: A: A: A:…"). The questions-only run with the same contrast stays at 99%, because nothing in its training pushes later tokens. So the claim "the text loss costs general ability" holds only for a first-token contrast. Not tested: whether the vectors' size (278 steps on average against 126) adds to it.

**Ideas:**

1. **Contrast over the whole answer.** Let the unmodified model generate its answer to each general and other-document question once, then take the KL at every position of that answer (teacher forcing). Rerun `qa_doc_layers8_all` and `doc_layers8_all` of experiment 15 with it: do general questions recover, and what happens to the held-out facts (7 of 90)? Needs more memory per step (reference logits at every answer position, not only the last token).
2. **General-question check inside PRAG's pipeline.** Experiments 19–20 have no contrast loss and no general-question test, so nothing is known about what PRAG's LoRAs or our vectors do to unrelated questions there. Answer a fixed set of general questions with each arm's merged stored items (one extra answering pass per arm) and compare with the unmodified model: share right and share unchanged.

## Follow-ups to experiment 20 (2026-11-30)

**Code at the time:** commit `2c02479866db81520e842ba8f793b6e063f72430` (branch `document-interventions`)

1. **Head-selected layers on the 1.5 B model.** Arm E reused layers 18, 20, 22–27 from experiment 19; check where they come from, select the layers for Qwen2.5-1.5B with the head-based method and compare with all 28 layers.
2. **Larger model.** Rerun arms A, D and E on Qwen3-4B (or Llama-3-8B, which PRAG also reports). Needs PRAG's augmentation and LoRAs for that model.
3. **Combining passages.** Summed vectors lose the stored fact. Try using only the vector of the top-ranked passage, a mean, or a learned weight per passage.
4. **Tuning set with coverage.** Only 11 of the 72 PopQA tuning questions are asked by a generated pair. Tune the vectors on questions that are asked, or on a wiki2026-style tuning split.

## The trailing blank in PRAG's answering prompt (2026-12-10)

**Code at the time:** commit `d44b496cbdfe27c627366d9cfbe05f581ab53860` (branch `document-interventions`)

**Problem.** PRAG's `get_prompt` without an answer ends with "The answer is " (with a blank), while training puts the answer directly after "is". In experiment 22 the models often start their answer with a digit after that blank, also on questions whose answer is a name; Qwen3-32B does so on 114 of 186 such questions even with the passage in the prompt. Experiments 19–21 use the same prompt. The cause is inferred from the code and the answers.

**Ideas:**

1. **Answer without the blank.** Build the answering prompt as the chat prompt plus "The answer is" and answer experiment 22's questions again with the stored LoRAs and vectors and the two baselines. Check the tokens of both prompt endings first.
2. **More than 20 new tokens** for the passage-in-prompt baseline: some 32B answers restate the question and are cut off before the answer.
3. If the scores change much, rerun the scoring of experiments 20 and 21 the same way before comparing across experiments.


## Related work check: soft context compression and per-passage refinement (2026-12-10)

**Code at the time:** commit `3b8d807456bd8c4d8c44b0505a42c3736fd1caef` (branch `document-interventions`)

Read through summaries of the papers (not in full); numbers as reported there.

- **PISCO** (arXiv 2501.16075): 8 memory tokens per 128-token passage; compressor and decoder both get LoRA (frozen decoder is much worse, e.g. PopQA 0.51 against 0.66); trained on 453k Wikipedia questions with teacher-written answers (text, not distributions). "0–3% loss" is the average over five Wikipedia QA sets; no closed-book baseline. Checkpoint: huggingface.co/naver/pisco-mistral.
- **xRAG** (arXiv 2405.13792): one token from a retriever embedding through a trained 2-layer MLP, model frozen, loss = answer NLL + 2 x KL to the same model with the passage. One document per query. Code: github.com/Hannibal046/xRAG.
- **New knowledge and test-time refinement** (arXiv 2612.00825, 1 Dec 2026): on 2026 facts (set "Fresh", 914 questions, closed-book about 0–3%) PISCO falls from 0.872 (raw passage) to 0.588, xRAG from 0.821 to 0.152. 10–20 gradient steps on each passage's stored vectors with a reconstruction loss recover a median 22% of the gap (PISCO 0.648). Vectors optimised from random until the passage is copied are unreadable for answering (matches experiment 15). Not compared there: per-passage LoRA (PRAG), question-answer pairs or KL distillation as the refinement signal, real user questions, interference between passages. Code and test sets: github.com/Yuchi017/soft-compression-new-knowledge.
- **GradMem** (arXiv 2603.13875): memory tokens written by a few test-time gradient steps, model meta-trained for it; small models, no RAG. **DEX-Comp** (arXiv 2609.05152): KL distillation only on questions the teacher answers right, then RL. **BenchPress** (arXiv 2510.20797): mean-pooling compressor baselines on Qwen3-0.6B to 8B, code github.com/lil-lab/benchpress. **DistilledPRAG** (arXiv 2509.01088), **prompt distillation** (arXiv 2412.14964): distillation from an in-context teacher into LoRA.

**Open, as far as two searches show:** refining per-passage tokens with questions (generated or real) and distillation, not reconstruction; PRAG's LoRA, compressor tokens and our vectors compared on the same new-knowledge questions with the asked / not-asked split; interference between several passages' items.

**First step:** the released PISCO checkpoint on wiki2026 (single passage, our split), to make it comparable with experiment 22.

## Distillation as the training signal, and stored items as a self-updating cache (2026-12-10)

**Code at the time:** commit `bfb41ea6625346a12c50fa21716129386b8ec87e` (branch `document-interventions`). Ideas from the discussion of experiment 22 (4B and 8B: vectors answer 68% and 55% of the questions a training pair asks, 0 of the others; LoRA about 40% of both).

**1. Learning by distillation.** Teacher = the model with the passage in its prompt, student = the model without it plus the stored item (vectors, hidden tokens or LoRA). At every answer position the student matches the teacher's whole next-token distribution (KL), not only the one right token.
- Any question can be a training question, because the teacher supplies the target: no gold answer needed, so many more questions per passage, also ones the passage does not answer.
- On a question the passage does not answer, the teacher behaves like the unchanged model. Training on such questions should punish what experiment 21–22 show: answering with one of the passage's other trained answers (46 of 128 unasked questions in experiment 21).
- A stronger teacher only matters for complex answers; for simple facts the model with the passage already gets 94–95% (experiment 22), so it can teach itself.
- Cautions: a related term (stay close to the unchanged model, first answer token only) cost accuracy in experiments 14–15 and did not help in experiment 20; 5 times more generated questions did not help in experiment 18; the teacher's own errors are copied (DEX-Comp trains only on questions the teacher gets right). Test first on the same 3 pairs (isolates the loss), then with more questions.
- Hidden tokens instead of added vectors: learn a few extra input tokens per passage with the same distillation; the frozen model's attention reads them, and tokens of several passages are placed side by side instead of summed. To keep each passage's tokens usable alone, train them with random company (alone, or next to 1–2 random other passages). Close to xRAG and PISCO, which train one compressor for all passages; see the related-work entry above.

**2. A self-updating cache in a live system.**
- A question comes in and is compared with the stored questions of all passages (embedding similarity; in a first check on wiki2026 the right passage ranks first for 71–73% of asked questions, in the top 5 for about 95%).
- Hit: the matching passage's item is used, no passage in the prompt. Miss: normal retrieval with the passage in the prompt answers the question; in the background that question and the teacher's answer are added to the passage's training set, and the item is retrained after k new questions (training 81 passages for 20 epochs took about 100 s on 4B).
- Simple, frequent questions end up in the items; rare or complex ones keep using retrieval. Real questions are better training data than generated ones: experiment 14, trained on two wordings of a fact and tested on a third, 79%.
- Open problems: similarity separates asked from unasked questions only weakly (AUC 0.64–0.69), and a wrong hit gives a confident wrong answer; three answers per passage already get mixed, so growing sets probably need one item per fact or pair; summed vectors of several passages lost the fact in experiment 20 (weakly trained vectors, not retested).

**3. What it would have to offer over existing methods** (none of this is shown yet).
- Against **prompt prefix caching** (the passage's internal state is stored, answers 94–95%): about 100 times less storage per passage (92,160 numbers for vectors on 4B against roughly 12 million for a 160-token passage, estimated) and no context tokens at answer time. Prefix caching answers any question about the passage; the items so far only the trained ones.
- Against a **semantic cache** (return the stored answer of the most similar question): the model still writes the answer, so it could follow the wording, format and conversation, and several facts could be active at once. Today the plain lookup is better: 44–46% of all questions against 35–39% for the vectors given the right passage.
- Against **xRAG / PISCO** (one compressor trained once): per-passage training needs no compressor that has seen similar text, can keep the model frozen (PISCO fine-tunes it), and can absorb the questions users actually ask. On 2026 facts PISCO drops from 87% to 59% and xRAG to 15% (arXiv 2612.00825), which is the gap per-passage refinement with questions could work on.

## Experiment 27 (plan, depends on experiment 26): promising arms on larger models, then where to add the vectors (2026-12-15)

**Code at the time:** commit `9474248` (branch `document-interventions`). Written before experiment 26 has run; needs
its own design brief once experiment 26's results are in.

**When to run it.** An arm of experiment 26 counts as promising if, on the never-trained facts (held-out pairs 11–20,
never-asked set, never-trained wiki2026 questions), it is at least 10 points above V1 (answer loss only) with a 95%
interval that excludes 0, and its PopQA retention drops by at most 5 points against the unchanged model. If no arm
is promising, stage A is skipped and stage B is reduced to the format question (B4), since then the training signal
is not the limit.

**Stage A: the promising arms on Qwen3-8B and 32B.**
- Arms: the one or two promising arms, V1 as reference, PRAG's LoRA with the same pairs. Same recipe, learning rate and
  epochs as on 4B (no tuning).
- Training data: first **4B's pairs and held-out sets for every size**, so only the model changes (experiment 22
  changed model and pairs together). Optional second run with each model's own 20 pairs.
- Teacher (distillation arms): the same model with the passage in its prompt.
- Question: does a larger latent space help the vectors store facts beyond the asked ones (the original size
  hypothesis, now on the right test)? Experiment 23 found no size effect for answer-only training.
- Also measured: whether the made-up continuation keeps shrinking with size (experiment 23: 4B 232, 32B 37 answers
  that continue).
- Cost, rough: 8B about 1.5×, 32B about 5× the 4B cost per arm (32B on two cards); 12–20 GPU-hours for four arms.

**Stage B: where and how the vectors enter**, on the size where stage A works best at reasonable cost (4B or 8B),
with the best training signal. Each variant answers the same test sets plus the PopQA check; numbers per passage
reported, so variants with fewer numbers are not mistaken for worse ones.
1. **Layers:** all (now); early, middle or late third only; a learned scale per layer (one extra number per layer).
   Experiment 20 found all 28 layers better than 8 on wiki2026 on Qwen2.5-1.5B; never tested on Qwen3.
2. **Positions:** every position (now); only the question tokens; only from "The answer is" on; only the last token.
   Adding the vectors everywhere is the likeliest cause of the broken answers on unrelated questions (experiments
   21–25); fewer positions may protect the PopQA check.
3. **Where in the block:** the residual stream after the block (now); the attention output; the MLP output; the MLP
   input. Work on fact editing (ROME, MEMIT) locates factual recall in the middle MLP layers.
4. **Fixed or question-dependent:** a constant vector (now); the vector scaled per position by a learned gate on the
   hidden state (sigmoid(w·h), w one extra vector per layer): a cheap step towards the per-layer MLP that combines
   vectors with the question (idea of 2026-12-10); hidden tokens in the input with the same training, as the
   format comparison (the PISCO side).
- Cost, rough: about 1 GPU-hour per variant on 4B including answering; 10–12 variants.

**Order inside stage B:** positions first (cheap, also a side-effect fix), then layers, then where in the block, then
fixed against question-dependent. Each step keeps the best setting of the previous one only if its interval
excludes 0 against the previous best; otherwise the simpler setting stays.

**Stage C (user's idea, 2026-12-15): vectors only inside fact spans, chosen by the model's own state.** The model
writes `<fact>` where a fact is needed ("The Berlin Wall fell in <fact>"); its hidden state there picks a stored
vector, which is added to the layers only until `</fact>`. Nothing enters the context, all in one pass; the span
limits the side effects (broken unrelated text, talking on after the answer). Two parts need no new model training
and come first:
1. **Span-only vectors:** "The answer is" plays the role of `<fact>`; vectors added only from there on (= B2
   "from 'The answer is' on", with the end-of-turn token as `</fact>`). Does the vector still answer, and does the
   PopQA damage disappear?
2. **Search by the model's own state:** the hidden state at the end of each test question (no vectors) against the
   stored states of the training questions at the answer position; how often the right passage's vector comes first,
   compared with bge question embeddings (59–73% in the check of 2026-12-10). A threshold for "no match" (fall back to
   normal generation or RAG) is part of it.
Only if both work: fine-tune a model to emit `<fact>` … `</fact>` (or trigger on low next-token confidence, as
FLARE does). Related work to check first (from memory, unchecked): memory layers / product-key memory (hidden state
looks up value vectors added to the residual stream, trained jointly, every token), Toolformer / Self-RAG / FLARE
(model decides when to retrieve, result goes into the context), DyPRAG / LoRA retrieval (parameters chosen per
question).

## Fact spans (stage C): related work and design changes (2026-12-15)

**Code at the time:** commit `00a4614f7a358ff1546c80ee3f8bcd3f8666691e` (branch `document-interventions`). Follows
up stage C of the experiment 27 plan above. Papers read through arXiv pages and full texts fetched by subagents, partly
model-summarised; numbers as reported there, MemGen and M+ results unchecked.

**Correction to the earlier argument.** "Only vectors can be added and removed within one pass" does not hold: text
can be appended mid-generation with a KV cache (Toolformer style; costs prefill of the passage, not a restart), and a
LoRA can equally be applied only to the span's positions. What is specific to vectors: fixed cost per retrieval
independent of passage length, nothing in the context, tiny offline storage, and no dependence on position (a
precomputed KV cache inserted mid-sequence runs into RoPE). Span-gating is less an advantage over the others than the
condition that makes vectors usable at all (experiments 21–25).

### Related work

- **Jumle 2026, "What Survives When Activation Steering Is Used as Memory"** (arXiv 2610.14958): closest match. One
  residual shift per item (activation difference, not trained), added at all positions only while a similarity gate
  on a stored key is open; Qwen3.5 2B/9B, late layers. Unrelated replies 98% unchanged. **Facts fail:** used correctly
  in at most 0.15 (2B) / 0.12 (9B) of replies at α=1 against 0.96/0.98 in context; α=2 gives loops. Preferences
  partly survive. Explanation: in context, attention recomputes a fact's effect per question (upper layers); a fixed
  shift is one question-independent average. Recommendation: facts in context, cached states or weights.
  *Relation to us:* our vectors are trained on answers, which likely explains why they answer trained questions, but
  experiment 22 (68% / 55% of questions a training pair asks, 0 of the others) fits the same picture.
- **Neural Procedural Memory** (Zhao et al. 2026, arXiv 2606.29824): retrieves past agent trajectories, builds a
  steering vector, adds it to the residual stream at every step. Procedures, not facts; slightly below text-in-context
  baselines (Qwen3-8B 36.3 vs 37.9).
- **Knowledge Packs** (Pustovit 2026, arXiv 2604.03270): precomputed KV cache of fact sentences loaded as a prefix;
  0 added prompt tokens, identical to RAG (65.2% EM on HotpotQA, Qwen3-8B). Key arithmetic breaks under RoPE, value
  arithmetic works.
- **MemGen** (Zhang et al. 2025, arXiv 2509.24704): RL-trained trigger, consulted at commas and periods, calls a
  "weaver" LoRA that inserts K latent memory tokens. Closest to the `<fact>` trigger, but memory is generated, not
  retrieved, and enters the context.
- **M+** (Wang et al. 2025, arXiv 2502.00592), **Memory layers at scale** (Meta 2024, arXiv 2412.09764), KBLaM,
  Memory3: the hidden state looks up stored keys/values in every layer; always on, part of the architecture.
- **DyPRAG** (arXiv 2503.23895), **Poly-PRAG** (arXiv 2511.17044): LoRA generated or routed per question or document,
  never switched within an answer.

**Novelty, as far as five searches show:** no work combines a learned span token, retrieval by the model's own
hidden state and injection limited to the span. But "gated per-item residual vectors for facts" is tested in Jumle
2026 and fails; a reviewer would cite it first.

### Design changes

1. **Read through attention inside the span instead of adding a vector.** Store a few key/value memory slots per layer
   for each passage (as in KBLaM, Memory3 or a small Knowledge Pack); only tokens inside `<fact>…</fact>` attend to
   them. Keeps span-only, nothing in the context, fixed cost, offline; the read depends on the question, which is
   what Jumle says a fixed shift cannot do. Content carried in values only avoids the RoPE problem.
2. **If additive vectors stay: several key/vector pairs per passage (one per fact),** weighted by similarity to the
   `<fact>` hidden state. This is a small attention layer, i.e. variant 1 again.
3. **Retrieval key:** a small projection of the model's own state, trained contrastively (as M+'s query/key
   projectors), rather than raw hidden states; compared with bge.
4. **Trigger:** low next-token confidence first (FLARE style, no training); a learned `<fact>` token later, trained
   on automatically marked spans (dates, numbers, entities in Wikipedia text).
5. **Ending the span:** learned `</fact>` plus a hard token limit.
6. **No match:** below a similarity threshold, fall back to inserting the text or a Knowledge Pack at `<fact>`.

### Variant 1 in detail: memory slots read by attention

**What the vector does now:** `h ← h + v` at every active layer and position. `v` is fixed, so "When did the Berlin
Wall fall?" and "Where did it fall?" get the same push; a passage with a date, a place and a person has to fit all
three into one vector, and nothing lets the question pick one.

**What the slots do:** per passage and layer, m (e.g. 8) stored keys `K_mem` and values `V_mem`. Tokens inside
`<fact>…</fact>` see them next to the normal context:

```
normal:      out = softmax(q · [K_context]ᵀ)         · [V_context]
inside span: out = softmax(q · [K_context ; K_mem]ᵀ) · [V_context ; V_mem]
```

`q` comes from the current token and carries what is asked, so "when" matches the slot whose key encodes the date and
"where" a different one. The model reads as it reads text in the context, only from 8 compressed slots instead of
~300 tokens. Tokens outside the span don't see the slots.

**Where the slots come from:**
1. Raw KV of the passage (Knowledge Packs): no training, as good as RAG, but one slot per passage token, so the cost
   grows with passage length again.
2. Trained compressed slots (suggested): m key/value pairs per layer per passage, trained with the same loss as our
   vectors (answer loss or distillation). Only the form of what is trained changes. This is per-passage prefix tuning
   visible only inside the span; related: prefix tuning (Li & Liang 2021), PISCO / xRAG memory tokens, KBLaM (prompt
   attends to knowledge tokens, not the reverse). New would only be the span limit and retrieval by the model's state.

**Positions (RoPE):** memory keys stored unrotated or rotated to one fixed position; being trained, the model learns
to use them. The slots stay independent of where the span is (computed offline, usable anywhere).

**Cost** (Qwen3-4B, 36 layers, 8 KV heads × 128; check against the config): our vector ~92k numbers (~0.2 MB bf16)
per passage; 8 slots ~590k (~1.2 MB), about 6×, still far below a LoRA. Extra compute: attention over 8 more entries
per span token, negligible.

**Implementation:** in each attention layer, compute the slot part separately for span tokens (`q·K_memᵀ`) and merge
it with the normal attention output via log-sum-exp (standard way to combine two softmax parts); positions outside
the span skip it. Avoids building masks inside the Hugging Face cache.

**Risks:**
- The training signal stays the bottleneck: trained only on the asked questions, the slots may store only those
  answers. A question-dependent read removes the fixed push, not the question of what gets stored; distillation
  (entry of 2026-12-10) matters here too.
- Middle ground: stage B4's gated vector (sigmoid(w·h) · v) switches the push on and off per position but cannot
  choose between facts. If it already closes the gap on new questions, slots aren't needed.

**Smallest test:** experiment 22's passages and split; 8 slots per passage, same loss and positions as the vectors.
Compare on asked and not-asked questions, plus rephrased versions of the asked ones. If the slots clearly answer more
not-asked and rephrased questions, the question-dependent read is what was missing.

**Fair comparison:** same trigger and retrieval for all arms; only the injection differs: span-only vectors,
span-only PRAG LoRA, passage text inserted at `<fact>`, xRAG token at `<fact>`, attention slots (variant 1).
Measure accuracy, compute per retrieval, and damage outside the span.

**First step:** check whether our trained vectors answer new phrasings of questions about the same passage
(experiment 17's generated questions, experiment 22's asked / not-asked split) against Jumle's prediction that they
don't. If they collapse, variant 1 becomes the main design. The two cheap tests of stage C still apply.
