# Experiment 22's answers without the trailing blank: Qwen3-4B, 8B, 32B (2026-12-10 and 2026-12-14/15)

**Branch `document-interventions`, code `prag_comparison/exp23_run.py`.** Experiment 22 found that PRAG's answering
prompt ends with a blank after "The answer is", and that after it the models often start with a digit. This
experiment answers experiment 22's 299 wiki2026 questions again with the same stored items, with the blank removed.
Nothing is trained. Question: was the blank the cause, and what do the comparisons of experiment 22 look like without
it?

## Reproduce

- **Code:** commit `bfb41ea6625346a12c50fa21716129386b8ec87e`. `exp23_run.py` replaces PRAG's `get_prompt` for answering
  prompts: if the prompt ends with a blank after "is", the blank token is removed; then it runs `exp22_run.py`
  unchanged (`eval`, `ceiling`). It stops with an error if any answering prompt did not end with a blank. md5 of
  `exp23_run.py`, `exp22_run.py`, `exp20_eval.py` in every log equal the commit's files.
- **Stored items:** experiment 22's, on Galvani under `$WORK/exp22/<model>/items` (LoRA lr 3e-4 after 5 epochs, vectors
  1e-2 and 3e-2 after 20 epochs). The answers' log-probabilities (which never had the blank) are identical to
  experiment 22's for every question, so the same items were loaded.
- **Commands:** 32B: `sbatch -o $WORK/exp23/logs/%x_%j.out prag_comparison/exp23_job.sbatch` (2 GPUs). 4B and 8B: the
  same job file with `EXP22_MODEL` replaced by `sed`, submitted with `-p a100-galvani,a100-fat-galvani --gres=gpu:1
  --time=02:00:00` (command in the chat of 2026-12-14; the copy is not in the repository).
- **Environment:** Galvani, NVIDIA A100 40 GB; python 3.10, torch 2.1.0+cu121, transformers 4.51.3, peft 0.13.2;
  bfloat16, thinking off, greedy, 20 new tokens.
- **Runtime:** 32B 2,850 s on 2 GPUs (10 Dec), 4B 1,395 s, 8B 1,422 s (14/15 Dec): 2.4 GPU-hours. No interruptions.

## Setup

Unchanged from experiment 22 except the prompt end: `… The answer is` instead of `… The answer is ` (the blank token
removed), for the five arms below on each model. The control (another document's item) was not rerun.

- Arms: unchanged model; passage in prompt (the evidence passage in PRAG's prompt); PRAG LoRA (5 epochs); vectors at
  lr 1e-2 and 3e-2 (20 epochs).
- Test data and scores as experiment 22: 299 questions (up to 3 phrasings of 100 facts), `contains` (answer or alias
  as whole words in the 20 generated tokens), exact match. "Asked": one of the passage's 3 generated pairs (each
  model's own) has the answer.
- **Decisions made during the run:** the 4B/8B runs were added on 2026-12-14 (proposed as "step 0" in the chat) and
  submitted from a `sed` copy of the 32B job file, not from a committed file.

## Results

All numbers: `analysis/tables.py` (`outputs/tables.txt`).

**Share of the 299 answers that contain the answer, with the blank (experiment 22) → without**

| Arm | 4B | 8B | 32B |
|---|---|---|---|
| Unchanged model | 0.023 → 0.010 | 0.037 → 0.020 | 0.057 → 0.080 |
| Passage in prompt | 0.940 → 0.963 | 0.950 → 0.886 | 0.669 → **0.957** |
| PRAG LoRA, 5 epochs | 0.405 → **0.518** | 0.431 → **0.562** | 0.348 → **0.552** |
| Vectors 1e-2, 20 epochs | 0.388 → 0.411 | 0.355 → **0.508** | 0.355 → **0.505** |
| Vectors 3e-2, 20 epochs | 0.271 → 0.291 | 0.365 → 0.344 | 0.425 → 0.515 |

**The blank was the cause of the digit starts.** Answers that start with a digit, on the 216 questions whose answer
does not, with → without: 32B passage in prompt 144 → 0, LoRA 145 → 0, vectors 1e-2 128 → 1; 4B vectors 111 → 2;
8B LoRA 98 → 15.

**Asked / not asked, without the blank** (number of answers that contain the answer)

| Arm | 4B asked (171) | not asked (128) | 8B asked (192) | not asked (107) | 32B asked (213) | not asked (86) |
|---|---|---|---|---|---|---|
| Unchanged model | 0 | 3 | 1 | 5 | 13 | 11 |
| Passage in prompt | 166 | 122 | 169 | 96 | 203 | 83 |
| PRAG LoRA | 91 | 64 | 113 | 55 | 105 | 60 |
| Vectors 1e-2 | 122 | 1 | 151 | 1 | 146 | 5 |
| Vectors 3e-2 | 87 | 0 | 102 | 1 | 154 | 0 |

**LoRA − vectors 1e-2** (95% bootstrap interval over the 100 facts): 4B all +0.107 [−0.007, +0.220], asked −0.181
[−0.310, −0.047], not asked +0.492 [+0.367, +0.620]; 8B +0.054 [−0.060, +0.167], −0.198 [−0.312, −0.078], +0.505
[+0.361, +0.651]; 32B +0.047 [−0.067, +0.161], −0.192 [−0.300, −0.085], +0.640 [+0.506, +0.768].

**Which pair asks the question.** PRAG's recipe trains pairs 1 and 2 with the passage (and its rewrite) in the
prompt, pair 3 without. Questions asked by only one pair, answers that contain the answer:

| Asked only by | 4B LoRA | 4B vectors | 8B LoRA | 8B vectors | 32B LoRA | 32B vectors |
|---|---|---|---|---|---|---|
| Pair 1 (passage in prompt) | 22 / 63 | 45 | 42 / 84 | 59 | 41 / 108 | 69 |
| Pair 2 (passage in prompt) | 21 / 57 | 40 | 30 / 66 | 54 | 31 / 69 | 52 |
| Pair 3 (no passage) | **48 / 51** | 37 | **41 / 42** | 38 | **33 / 36** | 25 |

**Text after the answer** (names and numbers after the first sentence that are in neither the passage nor the
question; a rough measure, a name can be right without being in the passage)

| Arm | 4B: answers that continue, made-up share | 8B | 32B |
|---|---|---|---|
| Unchanged model | 264, 29% | 92, 34% | 211, 32% |
| Passage in prompt | 289, 8% | 231, 24% | 250, 12% |
| PRAG LoRA | 39, 29% | 13, 4% | 15, 11% |
| Vectors 1e-2 | 232, 21% | 156, 26% | **37**, 16% |

### What the answers look like

18 questions read on 32B (9 asked, 9 not asked) for all five arms, and the 32B and 8B passage-in-prompt misses.
- LoRA: short and clean (" Operation Savanna Shield."); wrong answers are near misses (" 78." for 80, " 2." for 6).
- Vectors 1e-2: mostly clean on 32B (" Kohat.", " Eric Wallace."); on unasked questions another trained answer of the
  passage (" Omos." for whom Omos defeated) or an invented one (" Operation Python.").
- Vectors 3e-2: repetition and strung-together answers (" Kohat. Kohat. Kohat.", " 66;.6666666", " Bola Tinubu.
  Bola Tinubu.").
- Passage in prompt, 8B: most of its 34 misses begin with a long restatement ("that the person the Taliban claimed was
  …") and are cut off at 20 tokens before the answer. 8B's lower score is a length effect of the scoring, not of
  reading.

## Interpretation

- **The trailing blank depressed every generation score of experiment 22, most on 32B.** Experiment 22's statements
  on generation scores across sizes are replaced by this table; the asked / not-asked pattern stays.
- **The vectors store only what their pairs ask, on every size** (1, 1 and 5 unasked questions right). The LoRA
  answers 50%, 51% and 70% of the unasked questions.
- **Model size helps little.** Vectors 0.41 / 0.51 / 0.51; 8B's gain over 4B comes mostly from asked questions
  (8B's pairs ask 192 questions, 4B's 171). Training data changes with the model, so size and data are not separated.
- **"Vectors beat the LoRA on asked questions" is an effect of PRAG's recipe.** The LoRA trains pairs 1 and 2 with the
  passage in the prompt and answers them poorly without it (35–50%); on pair 3, trained like our vectors, the LoRA
  is ahead (94%, 98%, 92% against 73%, 90%, 69%). Pair 3 covers 12–17 facts per model.
- **The vectors keep talking after the answer** on 4B and 8B, less on 32B; the LoRA stops on every size. Training
  examples end with "The answer is X." without the end-of-turn token.

## What we investigate next

More training pairs per passage and other losses (experiment 25); the end-of-turn token in the training targets;
PRAG's LoRA with the same pairs.

## Files

- `outputs/<model>/eval/*.json`: answers and scores per question; `outputs/logs/`: job logs; `outputs/tables.txt`.
- `analysis/tables.py`: needs experiment 22's `outputs` folder for the data and the answers with the blank.
