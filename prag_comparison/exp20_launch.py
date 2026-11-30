"""Experiment 20: queues the runs as tasks of the work queue (~/prag_queue, worker.sbatch) and selects the settings.

Arms (A is PRAG's LoRA at the paper's settings, lr 3e-4 and 2 epochs, never tuned):
  B  PRAG's LoRA (rank 2, alpha 32), PRAG's recipe
  C  vectors on all 28 layers, PRAG's recipe
  D  vectors on all 28 layers, own recipe (the generated pairs without the passage, loss on the answer)
  E  vectors on layers 18, 20, 22-27, own recipe
  F  as D, with the contrast term of experiments 10-15 (3 questions of other passages per step, weight 1); added
     after D's tuning results showed that D lowers the answers to facts its training questions don't ask
Grid: ~/exp20/grid.json {arm: {"lrs": [...], "epochs": [...]}}, fixed before tuning (LoRA: around the paper's setting;
vectors: centred by the pilot). One training run per learning rate, saved after each epoch count of the grid.

  python exp20_launch.py tune [arms] tuning on PopQA questions 1-100 (BM25 top 3, as PRAG), the unchanged model on all
                                   three question sets, then `select 1`
  python exp20_launch.py select 1  per arm and per condition (oracle: the one passage that states the answer, 72 of
                                   the 100 questions; top3: the 3 retrieved passages merged) the setting with the
                                   highest `contains` with the right passages; ties: higher log-probability, then the
                                   lower learning rate and fewer epochs. Each condition is later tested with the
                                   setting chosen for it. (Until 2026-11-30 14:50 the rule was the largest gain over
                                   the control. The tuning results showed that this rewards settings whose items
                                   damage the answers to other questions: PRAG's LoRA at lr 1e-3, 5 epochs has the
                                   largest gain, +0.36, with 0.375 right, because its control falls to 0.014, while
                                   three other settings get 0.417 right. Changed before any selection had run and
                                   before any test question was answered with a trained item.)
                                   If a best setting is at an edge of the grid,
                                   one extension per arm: the next learning rate beyond the edge (same epochs), and/or
                                   twice the largest epoch count at the best learning rate; then `select 2`. Otherwise
                                   the finals are queued.
  python exp20_launch.py select 2  final choice over the grid and its extension (no further extension), queues the finals:
                                   wiki2026 (299 questions; top 3 and oracle passage, with controls): A, B (seeds 42, 1, 2), C, D, E, F
                                   PopQA questions 101-200: A (PRAG's LoRAs of experiment 19), B (seed 42), D, F
"""
import glob, json, os, sys
H = os.path.expanduser("~")
E, Q = f"{H}/exp20", f"{H}/prag_queue/pending"
ARMS = {"B": "--arm lora --rank 2 --alpha 32", "C": "--arm vectors --recipe prag --layers all",
        "D": "--arm vectors --recipe own --layers all", "F": "--arm vectors --recipe own --layers all --contrast 3", "E": "--arm vectors --recipe own --layers 18 20 22 23 24 25 26 27"}
KIND = {a: "lora" if a in "AB" else "vectors" for a in "ABCDEF"}
HEAD = "export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1; PY=~/venvs/prag/bin/python; cd ~/prag_ext; set -e -o pipefail\n"
F = "2>&1 | grep --line-buffered -v -i warn"
PAPER = (3e-4, 2)
STEPS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]  # learning rates of the grids


A4000 = "nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A4000"   # LoRAs and PRAG's long examples need 16 GB


def task(name, body, needs=None):
    if needs is None and ("--arm lora" in body or "--recipe prag" in body): needs = A4000
    open(f"{Q}/{name}", "w").write((f"# needs: {needs}\n" if needs else "") + HEAD + body)
    print("queued", name)


def run(stage, arm, lr, snaps, data, seed=42, keep=False):
    """Training of one arm at one learning rate with snapshots, then the answers at each snapshot."""
    n = f"{arm}_lr{lr:g}" + (f"_s{seed}" if seed != 42 else "")
    store = f"{E}/items/{stage}/{n}_{data.replace(':', '-')}"
    b = f"rm -rf {store}\n$PY exp20_train.py --data {data} {ARMS['B' if arm == 'A' else arm]} --lr {lr:g} --snaps {' '.join(map(str, snaps))} --seed {seed} --out {store} {F}\n"
    for e in snaps:
        b += f"$PY exp20_eval.py --data {data} --arm {KIND[arm]} --store {store}/ep{e} --out {E}/eval/{stage}/{n}_ep{e}_{data.replace(':', '-')}.json {F}\n"
    if KIND[arm] == "lora" and not keep: b += f"rm -rf {store}\n"
    return b


CONDS = ("oracle", "top3")


def results(stage, data):
    """{arm: {(lr, epochs): {cond: {gain_contains, gain_logp, ...}}}}: each condition against its control."""
    out = {}
    for f in glob.glob(f"{E}/eval/{stage}/*_{data}.json"):
        arm, lr, ep = os.path.basename(f).split("_")[:3]
        s = json.load(open(f))["summary"]
        out.setdefault(arm, {})[(float(lr[2:]), int(ep[2:]))] = {c: {
            "gain_contains": round(s[c]["contains"] - s["ctrl_" + c]["contains"], 4), "gain_logp": round(s[c]["logp"] - s["ctrl_" + c]["logp"], 4),
            "contains": s[c]["contains"], "logp": s[c]["logp"], "ctrl_contains": s["ctrl_" + c]["contains"], "f1": s[c]["f1"], "ctrl_f1": s["ctrl_" + c]["f1"], "n": s[c]["n"]} for c in CONDS}
    return out


def best(res, c):
    return max(res, key=lambda k: (res[k][c]["contains"], res[k][c]["logp"], -k[0], -k[1]))


mode = sys.argv[1]
grid = json.load(open(f"{E}/grid.json"))
T = "popqa:0:100"
if mode == "tune":
    for arm in sys.argv[2:] or grid:   # optionally only some arms (the others must be queued before these finish)
        for lr in grid[arm]["lrs"]: task(f"t50_tune_{arm}_lr{lr:g}", run("tune", arm, lr, grid[arm]["epochs"], T))
    task("t50_none", "".join(f"$PY exp20_eval.py --data {d} --arm none --out {E}/eval/none_{d.replace(':', '-')}.json {F}\n" for d in (T, "popqa:100:200", "wiki2026")))
    task("t60_select1", f"$PY exp20_launch.py select 1 2>&1 | tee {E}/select1.log\n", needs="! ls ~/prag_queue/pending ~/prag_queue/running | grep -q t50_")
elif mode == "select":
    rnd = int(sys.argv[2])
    res = results("tune", "popqa-0-100")
    missing = [(a, lr, e) for a, g in grid.items() for lr in g["lrs"] for e in g["epochs"] if (lr, e) not in res.get(a, {})]
    assert not missing, f"tuning results missing: {missing}"
    sel, ext = {}, set()
    for arm, g in grid.items():
        lrs, eps = sorted({k[0] for k in res[arm]}), sorted({k[1] for k in res[arm]})
        sel[arm] = {}
        for c in CONDS:
            lr, ep = best(res[arm], c)
            sel[arm][c] = {"lr": lr, "epochs": ep, **res[arm][(lr, ep)][c],
                           "at_edge": [n for n, e in (("learning rate", lr in (lrs[0], lrs[-1])), ("epochs", ep == eps[-1])) if e]}
            print(arm, c, "best", lr, ep, sel[arm][c])
            if rnd == 1:
                if lr in (lrs[0], lrs[-1]):   # the next value beyond the edge
                    i = min(range(len(STEPS)), key=lambda j: abs(STEPS[j] / lr - 1))
                    new = STEPS[i + 1] if lr == lrs[-1] else STEPS[i - 1]
                    if f"{arm}_lr{new:g}" not in ext: task(f"t65_ext_{arm}_lr{new:g}", run("tune", arm, new, g["epochs"], T))
                    ext.add(f"{arm}_lr{new:g}")
                if ep == eps[-1]:
                    if f"{arm}_lr{lr:g}_ep{2 * ep}" not in ext: task(f"t65_ext_{arm}_lr{lr:g}_ep{2 * ep}", run("tune", arm, lr, [2 * ep], T))
                    ext.add(f"{arm}_lr{lr:g}_ep{2 * ep}")
    json.dump({"round": rnd, "selected": sel, "grid": {a: {f"lr={k[0]:g} epochs={k[1]}": v for k, v in sorted(r.items())} for a, r in res.items()}},
              open(f"{E}/selection{rnd}.json", "w"), indent=1)
    if rnd == 1 and ext:
        task("t70_select2", f"$PY exp20_launch.py select 2 2>&1 | tee {E}/select2.log\n", needs="! ls ~/prag_queue/pending ~/prag_queue/running | grep -q t65_")
    else:
        json.dump(sel, open(f"{E}/selection.json", "w"), indent=1)
        W, P = "wiki2026", "popqa:100:200"
        tree = f"{H}/PRAG/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/popqa/lr=0.0003_epoch=2_direct/aug_model=qwen2.5-1.5b-instruct/total"
        task("t80_final_A_wiki2026", run("final", "A", PAPER[0], [PAPER[1]], W, keep=True))
        task("t81_final_A_popqa", f"$PY exp20_eval.py --data {P} --arm lora --prag_tree {tree} --out {E}/eval/final/A_lr{PAPER[0]:g}_ep{PAPER[1]}_popqa-100-200.json {F}\n")
        for arm in sel:   # one run per selected learning rate, saved after each selected epoch count
            by_lr = {}
            for c in CONDS: by_lr.setdefault(sel[arm][c]["lr"], set()).add(sel[arm][c]["epochs"])
            for lr, eps in by_lr.items():
                for seed in ([42, 1, 2] if arm == "B" else [42]):
                    task(f"t80_final_{arm}_lr{lr:g}_wiki2026_s{seed}", run("final", arm, lr, sorted(eps), W, seed, keep=True))
                if arm in "BDF": task(f"t81_final_{arm}_lr{lr:g}_popqa", run("final", arm, lr, sorted(eps), P))
