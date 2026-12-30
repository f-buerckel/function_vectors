# A released hypernetwork on our passages: Doc-to-LoRA (experiment 33, 2026-12-30)

**Branch `document-interventions`, code `prag_comparison/exp33_d2l.py`.** Every store so far was trained per passage, and
none that was trained on question–answer pairs answers facts its pairs did not ask about. Doc-to-LoRA (Sakana AI) is a
trained network that reads a document once and writes a LoRA for it. **Question:** how much of our passages does such a
LoRA hold, also for facts nobody asked about? It is the reference for our own hypernetwork (experiment 36).

The user asked on 2026-12-28 to work towards a hypernetwork and for the experiments to be prepared and submitted.

## Reproduce

- **Code:** first committed in `50b31d9`; the finished job ran from `154ea1e4c40d8510f249fe7bceaa71f4d3f67973`
  (`exp33_d2l.py` md5 `5ccc33d…`, unchanged since `50b31d9`).
- **Model:** `SakanaAI/doc-to-lora`, checkpoint `qwen_4b_d2l/checkpoint-20000`, for Qwen3-4B-Instruct-2507.
- **Data:** experiment 28's test sets and passages (copies in experiment 30's folder), and the 600 PopQA rows.
- **Command** (Galvani): `bash prag_comparison/exp32to36_setup.sh`, then `bash prag_comparison/exp32to36_submit.sh 33`.
- **Environment:** NVIDIA A100 40 GB, own venv (python 3.10, torch 2.6.0+cu124, flash-attention 2.7.4.post1).
- **Runtime:** 3,766 s, peak 18.2 GB.
- **Interruptions:** the first job failed after 17 s (`setuptools` missing in the venv, added to the setup script); the
  second hit its 2 h limit during the storage outage of 2026-12-28 after its smoke run.

## Setup

- **Nothing is trained.** Stored unit: one LoRA per passage (81), written in one pass from the passage text alone: rank 8 on
  `down_proj` in all 36 layers, 3,538,944 numbers (12× G on Qwen3-8B, as many as CG there). Nothing merged.
- **Four arms:** no passage (`closed`), passage in the prompt with Doc-to-LoRA's own prompt (`raw`), LoRA of the question's
  passage (`d2l`), LoRA of a passage from another document (`d2l_ctrl`).
- **Question text:** "Answer without any explanation.\n\nQuestion: …", one of the wordings Doc-to-LoRA was trained with.
- **Test sets:** wiki2026 (299), held-out pairs (78), never-asked facts (53). For comparison with G they are split as in
  experiment 30 into "asked" (249) and "untrained" (181). Doc-to-LoRA never saw a question about these passages, so for it
  the split only names the same questions. General: the 442 of 600 PopQA rows this model answers without a passage.
- **Scoring:** `contains` (answer or alias as whole words) in 64 tokens (main) and in 20.

### Decisions made while coding

1. 64 tokens as the main score, because this model answers in full sentences that repeat the question; 20 tokens cut
   many right answers off (table).
2. For general questions the LoRA of the row's assigned passage is used.
3. No own 4B-Instruct run of G; the comparison is across models.

## Results

### Share of answers that contain the answer, 64 tokens (20 tokens in brackets)

| arm | asked (249) | untrained (181) | general (442) |
|---|---|---|---|
| no passage | 0.016 (0.004) | 0.072 (0.033) | 1.000 (0.923) |
| passage in the prompt | 0.859 (0.663) | 0.724 (0.646) | — |
| **Doc-to-LoRA, own passage** | 0.659 (0.382) | **0.591** (0.398) | 0.916 (0.864) |
| Doc-to-LoRA, another document | 0.004 (0.000) | 0.022 (0.000) | — |
| G on Qwen3-8B, 40 tokens (20) | 0.712 (0.620) | 0.225 (0.193) | — |
| L1 on Qwen3-8B, 40 tokens (20) | 0.731 (0.648) | 0.267 (0.236) | — |
| CG on Qwen3-8B, 40 tokens (20) | 0.801 (0.711) | 0.241 (0.193) | — |

Untrained in parts (64 tokens): not asked 0.700, held-out 0.423, never-asked 0.736.

| comparison | asked | untrained |
|---|---|---|
| Doc-to-LoRA − passage in the prompt (64) | −0.201 [−0.297, −0.104] | −0.133 [−0.212, −0.054] |
| Doc-to-LoRA (64) − G (40) | −0.054 [−0.162, +0.051] | **+0.366 [+0.280, +0.453]** |
| Doc-to-LoRA (64) − L1 (40) | −0.072 [−0.175, +0.027] | **+0.324 [+0.232, +0.413]** |
| Doc-to-LoRA (64) − CG (40) | −0.142 [−0.246, −0.040] | **+0.350 [+0.258, +0.439]** |
| Doc-to-LoRA (20) − G (20) | **−0.238 [−0.340, −0.138]** | **+0.204 [+0.119, +0.296]** |

### What the answers look like (11 right, 11 wrong and 12 wrong general answers read)

- Right answers are full sentences: "At least 162 residents were killed when militants attacked the villages of Woro and
  Nuku …", "Kevin Roose of the New York Times reported that …".
- Wrong ones are mostly near misses: "Nationalist Congress Party (NCP)" for Nationalist Citizens Party of India, "Sukanta
  Roy Sekhar" for Sukhendu Sekhar Roy, "8 players" for 6. Others are refusals ("The provided information does not
  mention …", 25 of 159 wrong answers).
- With another document's LoRA the model behaves as if it had read the wrong text: 341 of 425 wrong answers are of that kind.
- **The passage in the prompt is not a clean upper limit here:** 73 of its 85 wrong answers sound like refusals, often
  because the events lie in 2026. Of the 35 questions only Doc-to-LoRA gets right, 34 are such cases.
- General questions lost: sometimes a wrong fact (Abraham Lincoln's mother "Mary Todd Lincoln"), sometimes a complaint
  about the "provided information".

## Interpretation

- **A hypernetwork can store facts nobody asked about.** 0.591 on the untrained questions, against 0.225–0.267 for stores
  trained on question–answer pairs and 0.022 for another document's LoRA. The best store so far on untrained questions was the 4B
  LoRA trained on the passage text (0.320 in 20 tokens, experiment 26b; Doc-to-LoRA 0.398 in 20 tokens).
- **On asked questions it is at best level with stores trained for them**, and below CG.
- **It costs something on general questions:** it keeps 0.916 of the 442 the model gets right without a LoRA.
- **Limits:** the comparison with G, L1 and CG crosses models (4B-Instruct-2507 against 8B), prompts and answer lengths; G
  has 12× fewer numbers. At equal 20 tokens the advantage on untrained questions remains, but G is clearly ahead on asked
  ones, partly because Doc-to-LoRA's sentences are cut off. What the network was trained on was not examined.

## What we investigate next

Whether our own hypernetwork (experiment 36), which writes G's much smaller items, can do the same.

## Files

- `analysis/tables.py`: every number above; output in `outputs/tables.txt` (G, L1, CG and the test sets from
  `findings/2026-12-19_qwen3-8b_size_matched_lora_seeds/outputs`).
- `outputs/eval/d2l.json`: all 2,762 answers. `outputs/smoke/d2l.json`: smoke run. `outputs/logs/`: all 3 Slurm logs.
