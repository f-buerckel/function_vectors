"""Experiment 21: all numbers of the README from outputs/eval/*.json and the data file.
Usage (repo root): python findings/2026-12-01_qwen3-4b_prag_single_passage/analysis/tables.py findings/2026-12-01_qwen3-4b_prag_single_passage/outputs
- share of answers that contain the answer, with the right passage's item (oracle) and another document's (control)
- split by whether one of the passage's 3 generated pairs asks for the answer (as exp20_coverage.py)
- paired differences with 95% bootstrap intervals over the 100 facts (10,000 resamples, seed 0)"""
import json, re, string, sys, random, glob, os
O = sys.argv[1]
d = json.load(open('dataset_files/knowledge/wiki2026/exp21_wiki2026.json'))
M = 'qwen3-4b'


def norm(s):  # PRAG's normalize_answer
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


P = d['passages']
asked = {q['qid']: int(any(f" {norm(a)} " in f" {norm(x['answer'])} " for x in P[q['oracle']][f'{M}_qa'] for a in q['answer'] if norm(a))) for q in d['questions']}
group = {q['qid']: q['group'] for q in d['questions']}
phr = {q['qid']: q['phrasing'] for q in d['questions']}
runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{O}/eval/*.json'))}
get = lambda r, c, k='contains': {x['qid']: x[k] for x in runs[r]['rows'] if x['cond'] == c}
none = get('none', 'none')
n_a, n_n = sum(asked.values()), len(asked) - sum(asked.values())
print(f"{len(asked)} questions, {len(set(group.values()))} facts; asked by a generated pair: {n_a} questions ({len({group[q] for q in asked if asked[q]})} facts), not asked: {n_n}")
print(f"\n{'run':16} {'right':>6} {'ctrl':>6} | asked({n_a}) ctrl | not asked({n_n}) ctrl | test phrasing({sum(p == 'test' for p in phr.values())}) | logp right / ctrl")
for r in runs:
    if r == 'none':
        print(f"{'unchanged':16} {sum(none.values()) / len(none):6.3f} {'':6} | {sum(none[q] for q in none if asked[q]):5} {'':4} | {sum(none[q] for q in none if not asked[q]):5} {'':4} | {sum(none[q] for q in none if phr[q] == 'test'):3} | {sum(get('none', 'none', 'logp').values()) / len(none):.2f}")
        continue
    o, c = get(r, 'oracle'), get(r, 'ctrl_oracle')
    print(f"{r:16} {sum(o.values()) / len(o):6.3f} {sum(c.values()) / len(c):6.3f} | {sum(o[q] for q in o if asked[q]):5} {sum(c[q] for q in c if asked[q]):4} | "
          f"{sum(o[q] for q in o if not asked[q]):5} {sum(c[q] for q in c if not asked[q]):4} | {sum(o[q] for q in o if phr[q] == 'test'):3} | "
          f"{sum(get(r, 'oracle', 'logp').values()) / len(o):.2f} / {sum(get(r, 'ctrl_oracle', 'logp').values()) / len(c):.2f}")


def boot(a, b, qs=None):
    qs = qs or list(a)
    facts = sorted({group[q] for q in qs}); by = {f: [q for q in qs if group[q] == f] for f in facts}
    rng = random.Random(0); diffs = []
    for _ in range(10000):
        s = [q for f in rng.choices(facts, k=len(facts)) for q in by[f]]
        diffs.append(sum(a[q] - b[q] for q in s) / len(s))
    diffs.sort()
    return f"{sum(a[q] - b[q] for q in qs) / len(qs):+.3f} [{diffs[250]:+.3f}, {diffs[9749]:+.3f}]"


print("\nPaired differences in `contains` (95% bootstrap interval over facts)")
L5, L2, V = get('L_lr0.0003_ep5', 'oracle'), get('L_lr0.0003_ep2', 'oracle'), get('V_lr0.01_ep10', 'oracle')
A, N = [q for q in asked if asked[q]], [q for q in asked if not asked[q]]
for name, a, b in [('LoRA 5 ep - vectors 1e-2 10 ep', L5, V), ('LoRA 2 ep - vectors 1e-2 10 ep', L2, V),
                   ('vectors 1e-2 10 ep - their control', V, get('V_lr0.01_ep10', 'ctrl_oracle')), ('vectors 1e-2 10 ep - unchanged', V, none)]:
    print(f"  {name:36} all {boot(a, b)} | asked {boot(a, b, A)} | not asked {boot(a, b, N)}")
