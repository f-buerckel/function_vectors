# Research project: function vectors for document knowledge

Fork of the Function Vectors repo (Todd et al., 2024), used to test whether FVs can carry document knowledge. Our work is on branch `qwen-fv-extraction`.

## Before running an experiment: the user must understand and approve the design

The user found out weeks later about key design choices that Claude had made alone (2026-11-30): the contrast loss
covering only the first answer token, who wrote the test questions and how, layers fixed from a toy-data head ranking,
document against passage as the stored unit, lenient scoring. This must not happen again. Understanding comes before
speed, also under deadline pressure.

**1. No run without a design brief the user has approved.** Before any experiment starts (including smoke tests that
feed a decision, and unattended queues), write a brief in the chat and wait for an explicit go-ahead. "Start it" given
before the brief does not count. The brief is short, in plain words, and covers every point below; nothing is left as
"as before" without saying what "before" was.

- **Question:** the one question the experiment answers, and what result would mean what.
- **Stored unit:** what gets its own vectors or LoRA (document, passage, fact), how many numbers, and whether items are
  merged at answer time and how.
- **Intervention:** which layers and positions, and where that choice comes from (measured on this model and data,
  copied from another experiment, or picked by hand).
- **Training data:** who or what wrote it, from what input, whether its author knew the test questions, how many items
  per stored unit, and what exactly the model sees (with or without the passage). Show 3 real training items.
- **Loss:** every term, and the tokens or positions each term covers; optimiser, steps, learning rate.
- **Test data:** who wrote it, how it relates to the training data, how many questions and how many independent facts,
  and the interval width that follows. Show 3 real test items next to their closest training items.
- **Scoring:** the exact rule, and what it lets through or misses.
- **Controls and comparisons:** what each one rules out, and whether budgets and tuning are matched.
- **Decisions Claude made:** a list of every choice the user did not make, each with the alternative and the reason.
  Mark choices **inherited** from an earlier experiment and say whether their reason still holds in the new setting.
- **What this cannot show:** known weaknesses and the conclusions the result won't support.
- **Cost:** GPU-hours with the breakdown.

**2. Ask, don't assume, that it is understood.** After the brief, ask the user to confirm the points that are easy to
get wrong (for this project: the stored unit, how training and test questions relate, what the loss covers). If an
answer shows a misunderstanding, clear it up before running.

**3. Decisions during a run.** If a design choice comes up after approval (a fix, a changed option, a dropped arm),
stop and ask when the run can wait. If it can't, record it in a **Decisions made during the run** list and report that
list first when the run ends.

**4. Read real outputs before reporting numbers.** After a run, read at least 10 raw model outputs per arm (right and
wrong) and show a few to the user with the numbers. Say when the outputs look different from what the score suggests
(garbled continuations, answers counted by a lenient rule).

**5. The experiment README** gets the brief's content in **Setup** and the list from point 3, so the same facts are in
the write-up and not only in the chat.

## Documenting experiments

Every experiment is documented twice: in detail in its own folder, and in short in `findings/progress.md`.

**1. Commit the code first.** The experiment's README names the exact commit that produced its results, so the code must be committed before the run (or before writing up, if it already ran from that code). Findings go in a separate, later commit.

**2. Experiment folder:** `findings/YYYY-MM-DD_<model>_<short-name>/`. The name must not end in `results`, because `.gitignore` ignores `*results`.

- `README.md` with these sections:
  - **Reproduce:** full commit hash and branch, data file, exact command, environment (GPU, ROCm, torch, transformers, dtype), runtime, and any interruptions.
  - **Setup** or **What changed:** what this run does differently from the previous experiment, and why.
  - **Results:** tables of the key numbers. Every number must come from the outputs or analysis scripts.
  - **Interpretation:** what the results mean, with their limits.
  - **What we investigate next.**
  - **Files.**
- `outputs/`: `summary.json`, logs and small CSVs. Large `.pt` files stay local (`*.pt` is git-ignored, and GitHub rejects files over 100 MB); record their SHA-256 in the README.
- `analysis/`: scripts that recompute the README's numbers, runnable from the repo root with the outputs folder as argument.

**3. Short entry in `findings/progress.md`**, newest last:
- heading with number, short name and date;
- link to the folder and the short commit hash;
- **What** (first entry) or **Changed from N**, then **Results**, as a few short bullets.

Update the `## Next` section at the end of `progress.md` to match.

**4. Ideas** for later go in `findings/ideas.md`, each with a date and the commit hash current at the time.

Before committing findings, check every number and claim in the README and `progress.md` against the outputs.
