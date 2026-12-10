"""Experiment 22: all numbers of the README from outputs/<model>/eval/*.json, outputs/<model>/data/wiki2026.json,
outputs/<model>/train/*.json and outputs/logs.
Usage (repo root): python findings/2026-12-10_qwen3-4b-8b-32b_size_ladder/analysis/tables.py findings/2026-12-10_qwen3-4b-8b-32b_size_ladder/outputs
Per model:
- share of answers that contain the answer (right passage's item = oracle, another document's = control), exact match,
  mean log-probability of the answer;
- split by whether one of the passage's 3 generated pairs asks for the answer (as exp20_coverage.py), with the median
  log-probability and the number of answers the model gives more than half of the probability;
- paired differences with 95% bootstrap intervals over the 100 facts (10,000 resamples, seed 0);
- the trailing blank of the prompt: answers that start with a digit on the questions whose answer does not;
- side effects as experiment 21's strict.py ("first segment" = the answer up to the first '.', ',' or line break).
Then training losses, job times and GPU-hours."""
import json, re, string, sys, random, glob, os, statistics
O = sys.argv[1]
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-32b"]
GPUS = {"4b": 1, "8b": 1, "32b": 2}


def norm(s):  # PRAG's normalize_answer
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def first(t):
    t = t.strip()
    for s in ['.', '\n', ',']:
        e = t.find(s)
        if e != -1: t = t[:e].strip()
    return t


for M in MODELS:
    d = json.load(open(f'{O}/{M}/data/wiki2026.json')); P = d['passages']; Q = {q['qid']: q for q in d['questions']}
    asked = {i: int(any(f" {norm(a)} " in f" {norm(x['answer'])} " for x in P[q['oracle']][f'{M}_qa'] for a in q['answer'] if norm(a))) for i, q in Q.items()}
    group = {i: q['group'] for i, q in Q.items()}
    A, N = [q for q in asked if asked[q]], [q for q in asked if not asked[q]]
    digit_gold = {i: any(re.match(r'\d', a) for a in q['answer']) for i, q in Q.items()}
    W = [q for q in Q if not digit_gold[q]]
    runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{O}/{M}/eval/*.json'), key=lambda f: (os.path.basename(f)[0], float(re.search(r'lr([\d.]+)_', f).group(1)) if 'lr' in f else 0, int(re.search(r'ep(\d+)', f).group(1)) if 'ep' in f else 0))}
    rows = lambda r, c: {x['qid']: x for x in runs[r]['rows'] if x['cond'] == c}
    arms = {}
    for r in runs:
        if r in ('none', 'ceiling'): arms[{'none': 'unchanged', 'ceiling': 'passage in prompt'}[r]] = rows(r, r)
        else:
            arms[r] = rows(r, 'oracle')
            if 'ctrl_oracle' in runs[r]['summary']: arms[r + ' control'] = rows(r, 'ctrl_oracle')
    print(f"\n===== {M}: {len(Q)} questions, {len(set(group.values()))} facts, {len({q['oracle'] for q in Q.values()})} passages; asked by a generated pair: "
          f"{len(A)} questions ({len({group[q] for q in A})} facts), not asked: {len(N)}; answer starts with a digit: {sum(digit_gold.values())}, does not: {len(W)}")
    print(f"{'run':26} contains    em   logp | asked: right em medlogp p>.5 | not asked: right em medlogp p>.5 | non-digit answers ({len(W)}): start with digit (right), other (right) | digit answers right")
    for k, R in arms.items():
        lp = 'logp' in next(iter(R.values()))
        part = lambda S: (f"{sum(R[q]['contains'] for q in S):4} {int(sum(R[q]['em'] for q in S)):3} " +
                          (f"{statistics.median(R[q]['logp'] for q in S):7.2f} {sum(R[q]['logp'] > -0.6931 for q in S):4}" if lp else f"{'':7} {'':4}"))
        dg = [q for q in W if re.match(r'\d', R[q]['text'])]; ot = [q for q in W if q not in dg]
        print(f"{k:26} {sum(x['contains'] for x in R.values()) / len(R):8.3f} {sum(x['em'] for x in R.values()) / len(R):5.3f} "
              f"{(sum(x['logp'] for x in R.values()) / len(R)) if lp else float('nan'):6.2f} | {part(A)} | {part(N)} | "
              f"{len(dg):4} ({sum(R[q]['contains'] for q in dg):3}) {len(ot):4} ({sum(R[q]['contains'] for q in ot):3}) | {sum(R[q]['contains'] for q in Q if digit_gold[q]):3}")

    print(f"\nSide effects ({M}): bare year as the whole answer | >= 2 of the passage's trained answers in the output | first segment is another trained answer: asked, not asked | a 2-12 character piece repeated 4+ times")
    for k, R in arms.items():
        tr = lambda q: [norm(y['answer']) for y in P[Q[q]['oracle']][f'{M}_qa']]
        hit = lambda q: any(f" {norm(a)} " in f" {norm(first(R[q]['text']))} " for a in Q[q]['answer'] if norm(a))
        other = lambda q: (not hit(q)) and any(a and f" {a} " in f" {norm(first(R[q]['text']))} " for a in tr(q))
        print(f"{k:26} {sum(bool(re.match(r'\s*20\d\d\s*\.?\s*$', R[q]['text'])) for q in Q):4} | {sum(sum(bool(a) and (' ' + a + ' ') in (' ' + norm(R[q]['text']) + ' ') for a in tr(q)) >= 2 for q in Q):4} | "
              f"{sum(map(other, A)):4} {sum(map(other, N)):4} | {sum(bool(re.search(r'(.{2,12}?)\1{3,}', R[q]['text'])) for q in Q):4}")

    def boot(a, b, qs=None):
        qs = qs or list(a)
        facts = sorted({group[q] for q in qs}); by = {f: [q for q in qs if group[q] == f] for f in facts}
        rng = random.Random(0); diffs = []
        for _ in range(10000):
            s = [q for f in rng.choices(facts, k=len(facts)) for q in by[f]]
            diffs.append(sum(a[q] - b[q] for q in s) / len(s))
        diffs.sort()
        return f"{sum(a[q] - b[q] for q in qs) / len(qs):+.3f} [{diffs[250]:+.3f}, {diffs[9749]:+.3f}]"

    c = lambda k: {q: arms[k][q]['contains'] for q in Q}
    vec = [k for k in arms if k.startswith('V') and 'control' not in k]
    best = max(vec, key=lambda k: sum(c(k).values()))
    print(f"\nPaired differences in `contains` ({M}; 95% bootstrap interval over facts). Highest vector setting on these test questions: {best}")
    for name, a, b in [(f'LoRA 5 ep - {best}', 'L_lr0.0003_ep5', best), ('LoRA 5 ep - V_lr0.01_ep20', 'L_lr0.0003_ep5', 'V_lr0.01_ep20'),
                       (f'{best} - its control', best, best + ' control'), (f'{best} - unchanged', best, 'unchanged'), ('LoRA 5 ep - its control', 'L_lr0.0003_ep5', 'L_lr0.0003_ep5 control')]:
        print(f"  {name:38} all {boot(c(a), c(b))} | asked {boot(c(a), c(b), A)} | not asked {boot(c(a), c(b), N)}")

    print(f"\nTraining ({M})")
    for f in sorted(glob.glob(f'{O}/{M}/train/*.json')):
        t = json.load(open(f))
        print(f"  {os.path.basename(f)[:-5]:12} {t['passages']} passages, {t['seconds']:5.0f} s, loss first step {t['loss_first_step']:.3f}, last step {t['loss_last_step']:.4f}, GPU peak {t['gpu_peak_gb']:.1f} GB")

print("\n===== Jobs (outputs/logs): seconds, GPUs")
tot = {}
for f in sorted(glob.glob(f'{O}/logs/e22_*.out')):
    m = re.search(r'rc=(\d+) after (\d+) s', open(f).read())
    name = os.path.basename(f)
    if not m: print(f"  {name}: no job script (CPU check)"); continue
    size = name.split('_')[1]; g = GPUS[size]
    peaks = re.findall(r'GPU peak per device \(GB\): (\[.*?\])', open(f).read())
    tot[size] = tot.get(size, 0) + int(m.group(2)) * g
    print(f"  {name:36} rc={m.group(1)} {int(m.group(2)):5} s x {g} GPU  peaks {' '.join(peaks)}")
print("GPU-hours:", {k: round(v / 3600, 2) for k, v in tot.items()}, "total", round(sum(tot.values()) / 3600, 2))
