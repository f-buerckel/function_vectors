"""Experiment 24: all numbers of the README from outputs/eval/<arm>.json.
Usage (repo root):
  python findings/2026-12-10_mistral-7b_pisco_wiki2026/analysis/tables.py findings/2026-12-10_mistral-7b_pisco_wiki2026/outputs \
         findings/2026-12-10_qwen3-4b-8b-32b_size_ladder/outputs
(the second folder gives Qwen3-4B's and 8B's training pairs of experiment 22, for the asked / not-asked split).
- contains (first 20 generated tokens), contains64 (all 64), first (the answer in the text up to the first '.', ',' or
  line break), split by whether the answer string survives in what PISCO is given (cut / split / passage);
- paired differences with 95% bootstrap intervals over the 100 facts (5,000 resamples, seed 0);
- asked / not asked by Qwen3-4B's and 8B's generated pairs; answers with digits; chunks per passage;
- wrong answers split into refusals ("does not provide", ...) and wrong content."""
import json, re, string, sys, random
O, O22 = sys.argv[1], sys.argv[2]
ARMS = ["pisco_cut", "pisco_split", "pisco_ctrl", "raw", "closed"]


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
d4 = json.load(open(f'{O22}/qwen3-4b/data/wiki2026.json')); Q = {q['qid']: q for q in d4['questions']}; grp = {i: q['group'] for i, q in Q.items()}
qs = list(Q)


def boot(a, b, S):
    facts = sorted({grp[q] for q in S}); by = {f: [q for q in S if grp[q] == f] for f in facts}
    f = lambda fs: (lambda s: sum(a[q] - b[q] for q in s) / len(s))([q for x in fs for q in by[x]])
    rng = random.Random(0); ds = sorted(f(rng.choices(facts, k=len(facts))) for _ in range(5000))
    return f"{f(facts):+.3f} [{ds[125]:+.3f}, {ds[4874]:+.3f}]"


R = {a: {r['qid']: r for r in json.load(open(f'{O}/eval/{a}.json'))['rows']} for a in ARMS}
assert all(len(R[a]) == 299 for a in ARMS)
print(f"{'arm':12} contains contains64 first | answer visible to the arm: n, contains | not visible: n, contains")
for a in ARMS:
    vis = {'pisco_cut': 'in_cut', 'pisco_split': 'in_split'}.get(a, 'in_passage')
    V = [q for q in qs if R[a][q][vis]]; N = [q for q in qs if not R[a][q][vis]]
    m = lambda k, S=qs: sum(R[a][q][k] for q in S) / max(1, len(S))
    print(f"{a:12} {m('contains'):.3f}    {m('contains64'):.3f}      {m('first'):.3f} | {len(V)} {m('contains', V):.3f} | {len(N)} {m('contains', N):.3f}")
C = lambda a, k: {q: R[a][q][k] for q in qs}
for x, y in (('pisco_split', 'raw'), ('pisco_cut', 'raw'), ('pisco_split', 'pisco_cut'), ('pisco_split', 'pisco_ctrl'), ('pisco_split', 'closed')):
    print(f"{x} - {y}: contains {boot(C(x, 'contains'), C(y, 'contains'), qs)} | contains64 {boot(C(x, 'contains64'), C(y, 'contains64'), qs)}")
for m in ('qwen3-4b', 'qwen3-8b'):
    d = json.load(open(f'{O22}/{m}/data/wiki2026.json'))
    A = [q['qid'] for q in d['questions'] if any(has(a, x['answer']) for x in d['passages'][q['oracle']][f'{m}_qa'] for a in q['answer'])]
    N = [q for q in qs if q not in A]
    print(f"{m} pairs: asked {len(A)}, not asked {len(N)} | contains64 asked / not asked:",
          {a: (round(sum(R[a][q]['contains64'] for q in A) / len(A), 3), round(sum(R[a][q]['contains64'] for q in N) / len(N), 3)) for a in ('pisco_split', 'raw')})
dig = lambda q: any(c.isdigit() for c in Q[q]['answer'][0])
for nm, S in (('first-listed answer contains a digit', [q for q in qs if dig(q)]), ('no digit', [q for q in qs if not dig(q)])):
    print(f"{nm}: {len(S)} | contains64", {a: round(sum(R[a][q]['contains64'] for q in S) / len(S), 3) for a in ('pisco_split', 'raw', 'closed')})
for k in (1, 2, 3):
    S = [q for q in qs if R['pisco_split'][q]['chunks'] == k]
    print(f"passages in {k} chunk(s): {len(S)} questions | contains64", {a: round(sum(R[a][q]['contains64'] for q in S) / max(1, len(S)), 3) for a in ('pisco_split', 'pisco_cut', 'raw')})
ref = lambda t: bool(re.search(r"not (provide|contain|mention|specif)|no information|cannot|unable|insufficient", t.lower()))
for a in ('pisco_split', 'pisco_cut', 'raw'):
    miss = [r for r in R[a].values() if not r['contains64']]; hit = [r for r in R[a].values() if r['contains64']]
    print(f"{a}: wrong (contains64) {len(miss)} = refusals {sum(ref(r['text']) for r in miss)} + wrong content {sum(not ref(r['text']) for r in miss)}; "
          f"right answers that also contain a refusal phrase {sum(ref(r['text']) for r in hit)}")
print("tokens per evidence passage (Mistral tokenizer): min/median/max",
      (lambda v: (v[0], v[len(v) // 2], v[-1]))(sorted({R['raw'][q]['tokens'] for q in qs} and [R['raw'][q]['tokens'] for q in {Q[x]['oracle']: x for x in qs}.values()])))
