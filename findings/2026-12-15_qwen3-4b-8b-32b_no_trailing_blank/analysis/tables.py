"""Experiment 23: all numbers of the README. Compares the answers without the trailing blank (this experiment) with
experiment 22's answers with it, for the same stored items.
Usage (repo root):
  python findings/2026-12-15_qwen3-4b-8b-32b_no_trailing_blank/analysis/tables.py \
         findings/2026-12-15_qwen3-4b-8b-32b_no_trailing_blank/outputs findings/2026-12-10_qwen3-4b-8b-32b_size_ladder/outputs
- share of answers that contain the answer and exact match, with and without the blank;
- split by whether one of the passage's 3 generated pairs asks for the answer (as experiment 22), and for the LoRA and
  the vectors by which pair asks (pairs 1-2 are trained with the passage in PRAG's prompt, pair 3 without);
- answers that start with a digit on questions whose answer (no alias) starts with none;
- paired differences with 95% bootstrap intervals over the 100 facts (5,000 resamples, seed 0);
- continuation after the first sentence and names/numbers in it that are neither in the passage nor in the question."""
import json, re, string, sys, random
O, O22 = sys.argv[1], sys.argv[2]
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-32b"]
RUNS = ["none", "ceiling", "L_lr0.0003_ep5", "V_lr0.01_ep20", "V_lr0.03_ep20"]
NAMES = {"none": "unchanged model", "ceiling": "passage in prompt", "L_lr0.0003_ep5": "PRAG LoRA, 5 epochs",
         "V_lr0.01_ep20": "vectors 1e-2, 20 ep", "V_lr0.03_ep20": "vectors 3e-2, 20 ep"}


def norm(s):  # PRAG's normalize_answer
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "


def head(t):  # first sentence (keeps "4.75" and "U.S" together as far as a regex can)
    t = t.strip().lstrip(':').strip()
    return re.split(r'(?<=\D)\.(?=\s|$)|\.\s|\n', t)[0]


STOP = set('the a an in of and to is was he she it they his her their at on for by as with this that which who what when where how there these those its from also however according'.split())
content = lambda s: [w for w in re.findall(r"[A-Z][\w'’\-]+|\d[\d,.:]*\d|\d", s) if w.lower() not in STOP]


def boot(a, b, qs, grp):
    facts = sorted({grp[q] for q in qs}); by = {f: [q for q in qs if grp[q] == f] for f in facts}
    f = lambda fs: (lambda s: sum(a[q] - b[q] for q in s) / len(s))([q for x in fs for q in by[x]])
    rng = random.Random(0); ds = sorted(f(rng.choices(facts, k=len(facts))) for _ in range(5000))
    return f"{f(facts):+.3f} [{ds[125]:+.3f}, {ds[4874]:+.3f}]"


for M in MODELS:
    d = json.load(open(f'{O22}/{M}/data/wiki2026.json')); P = d['passages']; Q = {q['qid']: q for q in d['questions']}
    grp = {i: q['group'] for i, q in Q.items()}
    which = {i: [k for k, x in enumerate(P[q['oracle']][f'{M}_qa']) if any(has(a, x['answer']) for a in q['answer'])] for i, q in Q.items()}
    A = [q for q in Q if which[q]]; N = [q for q in Q if not which[q]]
    W = [q for q in Q if not re.match(r'\d', Q[q]['answer'][0])]
    print(f"\n===== {M}: asked {len(A)} ({len({grp[q] for q in A})} facts), not asked {len(N)} ({len({grp[q] for q in N})} facts); "
          f"first-listed answer does not start with a digit: {len(W)}")
    print(f"{'arm':22} | with blank: contains em | without: contains em | asked  not asked | digit starts on the {len(W)}: with -> without")
    new = {}
    for r in RUNS:
        n = {x['qid']: x for x in json.load(open(f'{O}/{M}/eval/{r}.json'))['rows']}
        o = {x['qid']: x for x in json.load(open(f'{O22}/{M}/eval/{r}.json'))['rows'] if x['cond'] in ('none', 'ceiling', 'oracle')}
        assert len(n) == len(o) == 299
        if 'logp' in n[A[0]]: assert max(abs(n[q]['logp'] - o[q]['logp']) for q in Q) < 1e-6   # same stored items
        new[r] = n
        s = lambda X, S, k='contains': sum(X[q][k] for q in S)
        dg = lambda X: sum(bool(re.match(r'\s*\d', X[q]['text'])) for q in W)
        print(f"{NAMES[r]:22} | {s(o, Q) / 299:.3f} {s(o, Q, 'em') / 299:.3f} | {s(n, Q) / 299:.3f} {s(n, Q, 'em') / 299:.3f} | "
              f"{s(n, A):4} {s(n, N):4} | {dg(o):4} -> {dg(n):3}")
    C = {r: {q: new[r][q]['contains'] for q in Q} for r in RUNS}
    for v in ("V_lr0.01_ep20", "V_lr0.03_ep20"):
        print(f"LoRA - {NAMES[v]}: all {boot(C['L_lr0.0003_ep5'], C[v], list(Q), grp)} | asked {boot(C['L_lr0.0003_ep5'], C[v], A, grp)} "
              f"| not asked {boot(C['L_lr0.0003_ep5'], C[v], N, grp)}")
    for i, nm in ((0, "pair 1 (passage in PRAG's prompt)"), (1, "pair 2 (passage in PRAG's prompt)"), (2, "pair 3 (no passage)")):
        S = [q for q in A if which[q] == [i]]
        print(f"asked only by {nm}: {len(S)} questions, {len({grp[q] for q in S})} facts | LoRA {sum(C['L_lr0.0003_ep5'][q] for q in S)} "
              f"| vectors 1e-2 {sum(C['V_lr0.01_ep20'][q] for q in S)}")
    print("continuation after the first sentence | names/numbers in it | of them in neither passage nor question")
    for r in RUNS:
        c = w = u = 0
        for q, x in new[r].items():
            t = x['text'].strip(); h = head(t); rest = t[t.find(h) + len(h):] if h else t
            c += len(rest.strip(' .')) > 3
            src = norm(P[Q[q]['oracle']]['passage'] + ' ' + Q[q]['question']); ws = content(rest)
            w += len(ws); u += sum(1 for v in ws if norm(v) and f" {norm(v)} " not in f" {src} ")
        print(f"   {NAMES[r]:22} {c:3}/299 | {w:4} | {u:4} ({u / max(1, w):.0%})")
