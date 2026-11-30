"""After tuning: picks each arm's setting on ComplexWebQuestions (highest F1 without passages, i.e. PRAG's 'prag'
method, which measures the storage alone; ties go to the lower learning rate) and queues the final runs (task files in ~/prag_queue/pending, run by worker.sbatch):
  every arm on PopQA, 2Wiki comparison, 2Wiki compositional and wiki2026;
  the two LoRA arms with two more seeds (1, 2) on PopQA and wiki2026.
PRAG's LoRA at the paper's settings already has its runs; a tuned run with exactly those settings is not repeated.
Writes ~/PRAG/selection.json."""
import glob, json, os, re, subprocess
H = os.path.expanduser("~")
f1 = lambda f: float(open(f).read().split("\n")[1].split("\t")[1]) if os.path.exists(f) else float("nan")
grid = {"lora": {("0.0003", "1"): None}, "small_lora": {}, "vectors": {}}
for arm, ra in [("lora", "rank=2_alpha=32"), ("small_lora", "rank=1_alpha=16")]:
    for f in glob.glob(f"{H}/PRAG/output/qwen2.5-1.5b-instruct/{ra}/complexwebquestions/lr=*_epoch=*_direct/*/prag/total/result.txt"):
        k = re.search(r"lr=([^_]+)_epoch=(\d+)", f).groups()
        grid[arm][k] = (f1(f), f1(f.replace("/prag/", "/combine/")))
for f in glob.glob(f"{H}/PRAG/output_vectors/layers=*_lr=*_epoch=*/complexwebquestions/prag/total/result.txt"):
    k = re.search(r"_lr=([^_]+)_epoch=(\d+)", f).groups()
    grid["vectors"][k] = (f1(f), f1(f.replace("/prag/", "/combine/")))
grid = {a: {k: v for k, v in g.items() if v and v[0] == v[0]} for a, g in grid.items()}  # drop missing / unfinished
best = {a: max(g, key=lambda k: (g[k][0], -float(k[0]))) for a, g in grid.items()}
json.dump({"grid": {a: {f"lr={k[0]} epochs={k[1]}": v for k, v in g.items()} for a, g in grid.items()},
           "selected": {a: f"lr={k[0]} epochs={k[1]}" for a, k in best.items()}}, open(f"{H}/PRAG/selection.json", "w"), indent=1)
print(json.dumps({a: (k, grid[a][k]) for a, k in best.items()}))

PAPER = {"popqa": ("0.0003", "2"), "2wikimultihopqa": ("0.0003", "1"), "wiki2026": ("0.0003", "2")}
DATA = [("popqa", "", "20", ""), ("2wikimultihopqa", "comparison", "128", "--with_cot"),
        ("2wikimultihopqa", "compositional", "128", "--with_cot"), ("wiki2026", "", "20", "")]
Q = f"{H}/prag_queue/pending"
order = {"2wikimultihopqa": 0, "popqa": 1, "wiki2026": 2}  # long runs first
for arm in ["vectors", "small_lora", "lora"]:
    lr, ep = best[arm]
    for ds, dt, mnt, cot in DATA:
        seeds = ["42"] + (["1", "2"] if arm != "vectors" and ds in ("popqa", "wiki2026") else [])
        for seed in seeds:
            if arm == "lora" and seed == "42" and (lr, ep) == PAPER[ds]:
                print("skip (paper run exists):", arm, ds, dt); continue
            name = f"t40_{order[ds] + (3 if seed != '42' else 0)}_{arm}_{ds}{('_' + dt) if dt else ''}_s{seed}"
            cmd = f"export DATA_TYPE={dt}\nbash {H}/prag_ext/final.sbatch {arm} {ds} {lr} {ep} {mnt} {seed} {cot}\n"
            open(f"{Q}/{name}", "w").write(cmd)
            print("queued", name, cmd.replace("\n", " | "), flush=True)
