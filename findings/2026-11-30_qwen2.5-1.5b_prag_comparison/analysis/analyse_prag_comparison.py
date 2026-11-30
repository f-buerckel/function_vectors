"""
All tables of the PRAG comparison (README): reproduction against the paper, controls, tuning on ComplexWebQuestions,
final comparison with seeds, paired bootstrap differences, and wiki2026 split by retrieval of the evidence passage.

Scores are PRAG's own (utils.evaluate: answer cut at the first '.', ',' or newline, token F1 against the best alias),
read from the predict.json files. 'prag' = no passages in the prompt (what the parametric storage alone gives),
'combine' = passages in the prompt and the stored passages, 'icl' = standard RAG.

Usage (from the function_vectors root):
python findings/2026-11-30_qwen2.5-1.5b_prag_comparison/analysis/analyse_prag_comparison.py \
    findings/2026-11-30_qwen2.5-1.5b_prag_comparison/outputs dataset_files/knowledge/wiki2026/prag_format_questions.json
"""
import glob, json, os, random, re, sys, unicodedata

out, wiki_q = sys.argv[1], sys.argv[2]
M = "qwen2.5-1.5b-instruct"


def load(path):
    if not os.path.exists(path):
        return None
    return [float(x["f1"]) for x in json.load(open(path))]


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def fmt(x):
    return "-" if x is None or x != x else f"{x:.3f}"


def lora_path(root, ra, ds, lr, ep, cot, method, sub):
    return f"{out}/{root}/{M}/{ra}/{ds}/lr={lr}_epoch={ep}_{cot}/aug_model={M}/{method}/{sub}/predict.json"


def vec_path(lr, ep, ds, method, sub):
    return f"{out}/vectors_output/layers=18-20-22-23-24-25-26-27_lr={lr}_epoch={ep}/{ds}/{method}/{sub}/predict.json"


# ---------------------------------------------------------------- 1. reproduction
PAPER = {  # Su et al. 2025, Table 1 (v1), Qwen2.5-1.5B-Instruct, F1: (standard RAG, PRAG, combine)
    ("2wikimultihopqa", "comparison"): (0.3875, 0.4529, 0.4053), ("2wikimultihopqa", "bridge_comparison"): (0.3884, 0.4494, 0.4420),
    ("2wikimultihopqa", "inference"): (0.1187, 0.2072, 0.1705), ("2wikimultihopqa", "compositional"): (0.0568, 0.1372, 0.1154),
    ("2wikimultihopqa", "total"): (0.2431, 0.3025, 0.2627),
    ("hotpotqa", "bridge"): (0.1619, 0.1720, 0.2383), ("hotpotqa", "comparison"): (0.3713, 0.4623, 0.5037),
    ("hotpotqa", "total"): (0.2073, 0.2165, 0.2942),
    ("popqa", "total"): (0.0999, 0.1885, 0.2261), ("complexwebquestions", "total"): (0.2823, 0.3280, 0.3495),
}
CFG = {"2wikimultihopqa": (1, "cot"), "hotpotqa": (2, "cot"), "popqa": (2, "direct"), "complexwebquestions": (1, "direct"),
       "wiki2026": (2, "direct")}
print("1. Reproduction with PRAG's code and the paper's settings (F1, ours / paper / difference)")
print(f"{'dataset':20} {'subset':18} {'standard RAG':>22} {'PRAG':>22} {'combine':>22}")
for (ds, sub), paper in PAPER.items():
    ep, cot = CFG[ds]
    cells = []
    for m, p in zip(["icl", "prag", "combine"], paper):
        o = mean(load(lora_path("prag_output", "rank=2_alpha=32", ds, "0.0003", ep, cot, m, sub)))
        cells.append(f"{o:.4f} / {p:.4f} / {o - p:+.4f}")
    print(f"{ds:20} {sub:18} " + " ".join(f"{c:>22}" for c in cells))

# ---------------------------------------------------------------- 2. controls
print("\n2. Controls without passages (F1): unchanged model; LoRAs of another question (question i gets those of i+1)")
CTRL = [("popqa", "total"), ("complexwebquestions", "total"), ("2wikimultihopqa", "comparison"),
        ("2wikimultihopqa", "compositional"), ("wiki2026", "total")]
print(f"{'dataset':34} {'unchanged':>10} {'other LoRAs':>12} {'PRAG':>8} {'standard RAG':>13}")
for ds, sub in CTRL:
    ep, cot = CFG[ds]
    c = [mean(load(f"{out}/control_output/{ds}/{m}/{sub}/predict.json")) for m in ("none", "shift")]
    p = [mean(load(lora_path("prag_output", "rank=2_alpha=32", ds, "0.0003", ep, cot, m, sub))) for m in ("prag", "icl")]
    print(f"{ds + ' ' + sub:34} {fmt(c[0]):>10} {fmt(c[1]):>12} {fmt(p[0]):>8} {fmt(p[1]):>13}")

# ---------------------------------------------------------------- 3. tuning
print("\n3. Tuning on ComplexWebQuestions (first 300 questions), F1 without / with passages")
sel = json.load(open(f"{out}/selection.json"))
for arm, g in sel["grid"].items():
    print(f"  {arm:11} " + "  ".join(f"{k}: {v[0]:.3f}/{v[1]:.3f}" for k, v in sorted(g.items(), key=lambda kv: (kv[0].split()[1], float(kv[0].split()[0][3:])))))
print("  selected (best without passages):", sel["selected"])

# ---------------------------------------------------------------- 4. final comparison
SEL = {a: re.match(r"lr=(\S+) epochs=(\d+)", s).groups() for a, s in sel["selected"].items()}
FINAL = [("popqa", "total", "direct"), ("wiki2026", "total", "direct"), ("2wikimultihopqa", "comparison", "cot"),
         ("2wikimultihopqa", "compositional", "cot")]


def arm_runs(arm, ds, sub, cot, method):
    """F1 lists per seed (seed 42 first) for one arm."""
    if arm == "vectors":
        lr, ep = SEL["vectors"]
        r = load(vec_path(lr, ep, ds, method, sub))
        return [r] if r else []
    if arm == "paper":
        ep = CFG[ds][0]
        r = load(lora_path("prag_output", "rank=2_alpha=32", ds, "0.0003", ep, cot, method, sub))
        return [r] if r else []
    ra = "rank=2_alpha=32" if arm == "lora" else "rank=1_alpha=16"
    lr, ep = SEL[arm]
    runs = [load(lora_path(root, ra, ds, lr, ep, cot, method, sub)) for root in ("prag_output", "seed1_output", "seed2_output")]
    if arm == "small_lora" and (ds, sub, method) == ("2wikimultihopqa", "comparison", "prag"):
        # finished before a parallel run deleted this run's LoRAs (its combine step then failed; not rerun)
        runs = [load(f"{out}/partial/small_lora_2wiki_comparison_prag_run1/predict.json")]
    return [r for r in runs if r]


ARMS = [("paper", "PRAG LoRA, paper settings (2.65 M numbers)"), ("lora", "PRAG LoRA, tuned"),
        ("small_lora", "small LoRA, tuned (83,968)"), ("vectors", "vectors, tuned (12,288)")]
for method, title in [("prag", "without passages (stored knowledge only)"), ("combine", "with passages (combine)")]:
    print(f"\n4. Final comparison, F1 {title}; several seeds: mean [min-max] (n)")
    print(f"{'arm':44} " + " ".join(f"{d[:5] + ' ' + s[:5]:>22}" for d, s, _ in FINAL))
    for arm, name in ARMS:
        cells = []
        for ds, sub, cot in FINAL:
            rs = [mean(r) for r in arm_runs(arm, ds, sub, cot, method)]
            cells.append("-" if not rs else (f"{rs[0]:.3f}" if len(rs) == 1 else f"{mean(rs):.3f} [{min(rs):.3f}-{max(rs):.3f}] ({len(rs)})"))
        print(f"{name:44} " + " ".join(f"{c:>22}" for c in cells))
    if method == "combine":
        cells = [fmt(mean(load(lora_path("prag_output", "rank=2_alpha=32", ds, "0.0003", CFG[ds][0], cot, "icl", sub)))) for ds, sub, cot in FINAL]
        print(f"{'standard RAG':44} " + " ".join(f"{c:>22}" for c in cells))


# ---------------------------------------------------------------- 5. paired bootstrap
def boot(a, b, n=5000):
    rng, d = random.Random(0), [x - y for x, y in zip(a, b)]
    ms = sorted(mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(n))
    return mean(d), ms[int(0.025 * n)], ms[int(0.975 * n)]


print("\n5. Paired bootstrap over questions, F1 without passages: difference [95% interval] (seed 42 runs)")
for ds, sub, cot in FINAL:
    v = arm_runs("vectors", ds, sub, cot, "prag")
    for other in ["small_lora", "lora", "paper"]:
        o = arm_runs(other, ds, sub, cot, "prag")
        if v and o:
            m, lo, hi = boot(v[0], o[0])
            print(f"  {ds[:5]} {sub[:6]:7} vectors - {other:10}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    s, p = arm_runs("small_lora", ds, sub, cot, "prag"), arm_runs("paper", ds, sub, cot, "prag")
    if s and p:
        m, lo, hi = boot(s[0], p[0])
        print(f"  {ds[:5]} {sub[:6]:7} small_lora - paper    : {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# ---------------------------------------------------------------- 6. wiki2026 by retrieval
qs = json.load(open(wiki_q))
ret = [any(q["evidence_retrieved"]) for q in qs]
print(f"\n6. wiki2026 by whether BM25 retrieved the evidence passage ({sum(ret)} yes / {len(ret) - sum(ret)} no), F1")
rows = [("unchanged model", load(f"{out}/control_output/wiki2026/none/total/predict.json")),
        ("other question's LoRAs", load(f"{out}/control_output/wiki2026/shift/total/predict.json")),
        ("standard RAG", arm_runs("paper", "wiki2026", "total", "direct", "icl")[0])]
for arm, name in ARMS:
    for method in ("prag", "combine"):
        rs = arm_runs(arm, "wiki2026", "total", "direct", method)
        if rs:
            rows.append((f"{name.split(' (')[0]} {method}", [mean(c) for c in zip(*rs)]))
print(f"{'':40} {'evidence retrieved':>19} {'not retrieved':>14}")
for name, f in rows:
    print(f"{name:40} {mean([x for x, r in zip(f, ret) if r]):19.3f} {mean([x for x, r in zip(f, ret) if not r]):14.3f}")
