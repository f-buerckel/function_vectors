# Vectors vs PRAG inside PRAG's own pipeline (TCML cluster)

Scripts that run with PRAG's official code (github.com/oneal2000/PRAG, commit `43d7e143383040cbe16f800cd2139575f154184b`,
no licence, so not copied here) cloned to `~/PRAG` on the cluster, its `data_aug.tar.gz` unpacked there, and these files in
`~/prag_ext`. The only change to PRAG's tree is `src/root_dir_path.py` (copy here): the root folder, optionally from
`PRAG_ROOT` (separate roots for runs with other LoRA starting weights).

Environment: `~/venvs/prag` (python 3.10, torch 2.1.0+cu121, transformers 4.44.2, peft 0.13.2, pandas 1.5.3, numpy 1.26.4),
Qwen/Qwen2.5-1.5B-Instruct in `~/hf_cache` (`HF_HOME=~/hf_cache HF_HUB_OFFLINE=1`), NVIDIA RTX A4000 (16 GB), float32
as in PRAG.

| File | Purpose |
|---|---|
| `encode_nopad.py` | PRAG's `encode.py` with padding to the longest example instead of 3,000 tokens (out of memory otherwise); `PRAG_GRAD_CKPT=1` adds gradient checkpointing for the chain-of-thought datasets |
| `check_nopad.py`, `check_ckpt.py` | equivalence tests of those two changes (`check.sbatch`, `check_cot.sbatch`) |
| `check_cot_memory.py` | worst-case memory of the chain-of-thought datasets without checkpointing |
| `cmp_adapters.py` | prints key names and norms of saved LoRAs (detects the nested-key bug, see below) |
| `repro.sbatch` | reproduction with the paper's settings: encode, icl, prag, combine |
| `vectors.py` | our arm: per passage, one vector per chosen layer added at every position, trained with PRAG's data, loss, optimiser and scoring |
| `make_small_lora_base.py`, `make_base.py` | shared LoRA starting weights: size-matched LoRA (rank 1, down_proj of 8 layers), and other seeds |
| `tune.sbatch` | tuning on ComplexWebQuestions (one arm, several settings) |
| `control.py` | controls without passages: unchanged model; LoRAs of another question |
| `prepare_wiki2026.py`, `augment_wiki2026.py` | wiki2026 in PRAG's format: BM25 top-3 retrieval, PRAG's augmentation prompts |
| `wiki_paper.sbatch` | wiki2026 with PRAG at PopQA's paper settings and the controls |
| `launch_finals.py` | picks each arm's setting on ComplexWebQuestions and queues the final runs |
| `final.sbatch` | one arm, one dataset, one setting, one seed |
| `worker.sbatch` | work queue in `~/prag_queue` (the student QOS allows 8 submitted jobs; sbatch only works on login nodes) |

Gotcha in PRAG's `encode.py`: the run that creates `offline/<model>/rank=R_alpha=A/base_weight` saves all its LoRAs with
nested key names (`base_model.model.base_model.model...`), which `inference.py` loads without error and without effect.
Create the base weight first (or rerun encoding once it exists).
