"""Experiment 20: all tables of the README from the answer files.
Usage (repo root): python findings/2026-11-30_qwen2.5-1.5b_prag_best_effort/analysis/tables.py findings/2026-11-30_qwen2.5-1.5b_prag_best_effort/outputs

Intervals: 95% percentile bootstrap, 5000 resamples of the groups (wiki2026: the 100 facts, each with up to 3
phrasings; PopQA: the questions), seed 0. Differences are paired per question. Arm B on wiki2026 is the mean of its
three starting weights (seeds 42, 1, 2) per question."""
import glob, json, os, sys
import numpy as np
O = sys.argv[1]
sel = json.load(open(f"{O}/selection.json"))
cov = json.load(open(f"{O}/coverage.json"))
CONDS = ("oracle", "top3")
NAME = {"A": "A PRAG LoRA, paper setting", "B": "B PRAG LoRA, tuned", "C": "C vectors 28 layers, PRAG recipe", "D": "D vectors 28 layers, own recipe",
        "E": "E vectors 8 layers, own recipe", "F": "F as D, with contrast"}


def rows(f):
    d = {}
    for r in json.load(open(f))["rows"]: d.setdefault(r["cond"], {})[r["qid"]] = r
    return d


def setting(arm, c): return (3e-4, 2) if arm == "A" else (sel[arm][c]["lr"], sel[arm][c]["epochs"])


def final(arm, c, data):
    """[{cond: {qid: row}}] of the arm at the setting selected for condition c, one per seed."""
    lr, ep = setting(arm, c)
    fs = sorted(glob.glob(f"{O}/eval/final/{arm}_lr{lr:g}_ep{ep}_{data}.json") + glob.glob(f"{O}/eval/final/{arm}_lr{lr:g}_s*_ep{ep}_{data}.json"))
    return [rows(f) for f in fs]


def vec(runs, c, qids, k): return np.mean([[r[c][q][k] for q in qids] for r in runs], 0)


def boot(x, groups):
    """Mean of x and its 95% interval, resampling groups."""
    x, rng = np.asarray(x, float), np.random.default_rng(0)
    g = {}
    for i, n in enumerate(groups): g.setdefault(n, []).append(i)
    s, n = np.array([x[i].sum() for i in g.values()]), np.array([len(i) for i in g.values()])
    pick = rng.integers(0, len(s), (5000, len(s)))
    m = s[pick].sum(1) / n[pick].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def ci(x, groups, d=3):
    m, lo, hi = boot(x, groups)
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


print("## Tuning, PopQA questions 1-100: share of answers that contain the answer, right passages (control)\n")
for arm in "BCDEF":
    res = {}
    for f in glob.glob(f"{O}/eval/tune/{arm}_*.json"):
        _, lr, ep = os.path.basename(f).split("_")[:3]
        res[(float(lr[2:]), int(ep[2:]))] = json.load(open(f))["summary"]
    eps = sorted({k[1] for k in res})
    for c in CONDS:
        print(f"{NAME[arm]}, {c} (n = {next(iter(res.values()))[c]['n']}); selected: lr {sel[arm][c]['lr']:g}, {sel[arm][c]['epochs']} epochs")
        print("| lr | " + " | ".join(f"{e} ep" for e in eps) + " |\n|---|" + "---|" * len(eps))
        for lr in sorted({k[0] for k in res}):
            print(f"| {lr:g} | " + " | ".join(f"{res[(lr, e)][c]['contains']:.3f} ({res[(lr, e)]['ctrl_' + c]['contains']:.3f})" if (lr, e) in res else "" for e in eps) + " |")
        print()

for data, arms in (("wiki2026", "ABCDEF"), ("popqa-100-200", "ABDF")):
    none = rows(f"{O}/eval/none_{data}.json")["none"]
    print(f"\n## Finals, {data}: unchanged model on all {len(none)} questions: contains {np.mean([r['contains'] for r in none.values()]):.3f}, "
          f"F1 {np.mean([r['f1'] for r in none.values()]):.3f}, log-prob {np.mean([r['logp'] for r in none.values()]):.2f}\n")
    R = {}
    for c in CONDS:
        print(f"{c}\n| arm | lr, epochs | n | contains | control | unchanged | F1 | control | unchanged | log-prob | control | unchanged |\n|" + "---|" * 12)
        for arm in arms:
            runs = final(arm, c, data)
            if not runs: print(f"| {NAME[arm]} | missing |"); continue
            qids = list(runs[0][c]); R[arm, c] = (runs, qids)
            lr, ep = setting(arm, c)
            cells = []
            for k, d in (("contains", 3), ("f1", 3), ("logp", 2)):
                per = [np.mean([r[c][q][k] for q in qids]) for r in runs]
                cells += [f"{np.mean(per):.{d}f}" + (f" ({min(per):.{d}f}-{max(per):.{d}f})" if len(runs) > 1 else ""),
                          f"{vec(runs, 'ctrl_' + c, qids, k).mean():.{d}f}", f"{np.mean([none[q][k] for q in qids]):.{d}f}"]
            print(f"| {NAME[arm]} | {lr:g}, {ep} | {len(qids)} | " + " | ".join(cells) + " |")
        print()
    grp = lambda qids: [none[q]["group"] for q in qids]
    print("Paired differences [95% interval]\n| comparison | condition | contains | log-prob |\n|---|---|---|---|")
    for c in CONDS:
        for arm in arms:
            if (arm, c) not in R: continue
            runs, qids = R[arm, c]
            for other, name in (("ctrl_" + c, "control"), (None, "unchanged")):
                print(f"| {arm} - {name} | {c} | " + " | ".join(
                    ci(vec(runs, c, qids, k) - (vec(runs, other, qids, k) if other else np.array([none[q][k] for q in qids])), grp(qids), d)
                    for k, d in (("contains", 3), ("logp", 2))) + " |")
        for a, b in (("D", "E"), ("B", "D"), ("A", "D"), ("B", "C"), ("C", "D"), ("F", "D"), ("B", "E")):
            if (a, c) in R and (b, c) in R and not (a == "A" and "B" in arms and ("B", c) in R and data == "wiki2026"):
                qids = R[a, c][1]
                print(f"| {a} - {b} | {c} | " + " | ".join(ci(vec(R[a, c][0], c, qids, k) - vec(R[b, c][0], c, qids, k), grp(qids), d)
                                                         for k, d in (("contains", 3), ("logp", 2))) + " |")
    print(f"\nSingle answer passage, split by whether a generated pair of that passage asks for the answer: answers that contain it, of n")
    cv = cov[data]
    print("| arm | asked: n | right passage | control | unchanged | not asked: n | right passage | control | unchanged |\n|" + "---|" * 9)
    for arm in arms:
        if (arm, "oracle") not in R: continue
        runs, qids = R[arm, "oracle"]
        cells = []
        for a in (1, 0):
            q = [x for x in qids if cv[x] == a]
            cells += [str(len(q)), f"{vec(runs, 'oracle', q, 'contains').sum():.1f}", f"{vec(runs, 'ctrl_oracle', q, 'contains').sum():.1f}", str(sum(none[x]['contains'] for x in q))]
        print(f"| {NAME[arm]} | " + " | ".join(cells) + " |")
