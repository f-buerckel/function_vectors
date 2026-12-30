"""Experiments 32 and 34: every number of the README.
Usage (repo root): python findings/2026-12-30_qwen3-8b_transcoder_gates/analysis/tables.py findings/2026-12-30_qwen3-8b_transcoder_gates/outputs
G, L1, CG (mean of three seeds), the unchanged model, the test sets and the training pairs are read from experiment 30's
folder. Groups and scoring as experiment 30 (contains in 20 tokens main, 40 as check); 95% bootstrap over facts (5,000
resamples, seed 0). Refusals and question overlap are heuristics (see the code)."""
import json, re, string, sys, random, os, glob, statistics as st
O = sys.argv[1]; B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(O))), "2026-12-19_qwen3-8b_size_matched_lora_seeds/outputs")


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


rd = lambda p: json.load(open(p)); has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
tr = rd(f'{B}/data/train_q10.json')
Q = {s: {q['qid']: q for q in rd(f'{B}/data/{s}.json')['questions']} for s in ('wiki2026', 'heldout', 'unasked', 'general_known')}
pairs = lambda x: [p for p in tr[x['oracle']]['qa'] if any(has(a, p['answer']) for a in x['answer'])]
asked = {q for q, x in Q['wiki2026'].items() if pairs(x)}
GROUPS = {'asked': ('wiki2026', lambda q: q in asked), 'not asked': ('wiki2026', lambda q: q not in asked), 'held-out': ('heldout', lambda q: True),
          'never-asked': ('unasked', lambda q: True), 'general': ('general_known', lambda q: True)}
POOL = ['not asked', 'held-out', 'never-asked']; COLS = ['asked', *POOL, 'pooled', 'general']


def load(p_of, cond='oracle'):
    r = {}
    for g, (s, f) in GROUPS.items():
        rows = {x['qid']: (x['contains'], x.get('contains40', x['contains']), Q[s][x['qid']]['group'], x['text']) for x in rd(p_of(s))['rows']
                if x['cond'] == cond and x['qid'] in Q[s] and f(x['qid'])} if os.path.exists(p_of(s)) else {}
        if rows: r[g] = rows
    r['pooled'] = {(g, q): v for g in POOL for q, v in r[g].items()}
    return r


def seeds(a):
    rs = [load(lambda s, k=k: next(p for p in (f'{B}/base/{a}_s{k}_{s}.json', f'{B}/eval/{a}_s{k}_{s}.json') if os.path.exists(p))) for k in range(3)]
    return {g: {q: (st.mean(r[g][q][0] for r in rs), st.mean(r[g][q][1] for r in rs)) + v[2:] for q, v in rs[0][g].items()} for g in rs[0]}


R = {'unchanged': load(lambda s: f'{B}/base/none_{"general" if s == "general_known" else s}.json', 'none'),
     **{a: load(lambda s, a=a: f'{O}/eval/{a}_{s}.json') for a in 'TR'},
     **{f'{a} other doc': load(lambda s, a=a: f'{O}/eval/{a}_{s}.json', 'ctrl_oracle') for a in 'TR'}, **{a: seeds(a) for a in ('G', 'L1', 'CG')}}

c = rd(f'{O}/check.json')
print('== experiment 32:', c['verdict'], c['criteria'])
for k in ('variance_explained', 'mean_active_features', 'median_passages_per_feature', 'threshold_count', 'mean_fired', 'general_reaching', 'hit', 'hit_by_set', 'own_minus_random', 'own_minus_other', 'facts'): print(f'  {k}: {json.dumps(c[k])}')
print('\n== questions per group:', {g: len(R['T'][g]) for g in COLS})
for k, lab in ((0, '20 tokens (main)'), (1, '40 tokens (unchanged model: 20 only)')):
    print(f'\n== share right, {lab}'); print(f"{'arm':14}" + ''.join(f'{g:>13}' for g in COLS))
    for a in R: print(f'{a:14}' + ''.join(f"{st.mean(v[k] for v in R[a][g].values()):13.3f}" if g in R[a] else f"{'—':>13}" for g in COLS))


def boot(a, b, g, k, n=5000):
    A, C = R[a][g], R[b][g]; by = {}
    for q in A: by.setdefault(A[q][2], []).append(A[q][k] - C[q][k])
    v = [(sum(x), len(x)) for x in by.values()]; rnd = random.Random(0); xs = []
    for _ in range(n):
        z = [rnd.choice(v) for _ in v]; xs.append(sum(i for i, _ in z) / sum(j for _, j in z))
    xs.sort(); return f"{sum(i for i, _ in v) / len(A):+.3f} [{xs[int(.025 * n)]:+.3f}, {xs[int(.975 * n)]:+.3f}]"


for k, lab in ((0, '20'), (1, '40')):
    print(f'\n== paired differences ({lab} tokens)')
    for a, b in (('T', 'R'), ('T', 'G'), ('T', 'L1'), ('R', 'G'), ('T', 'T other doc'), ('R', 'R other doc')):
        print(f'  {a} - {b}' + ''.join(f'   {g}: {boot(a, b, g, k)}' for g in ('asked', 'pooled', 'general') if g in R[b]))

fired = {r['qid']: r for r in c['per_question']}
print('\n== asked questions in thirds by how many of the 72 gates fire on them (experiment 32), share right')
for a, k in (('T', 'own'), ('R', 'random'), ('G', 'own')):
    z = sorted((fired[q][k], q) for q in R[a]['asked']); n = len(z)
    print(f"  {a} (by the {'transcoder' if k == 'own' else 'random'} gates): " + '; '.join(f'{p[0][0]}-{p[-1][0]} fire: {st.mean(R[a]["asked"][q][0] for _, q in p):.3f} (n={len(p)})' for p in (z[i * n // 3:(i + 1) * n // 3] for i in range(3))))
def overlap(q):   # words shared with the closest training question about the same answer (Jaccard)
    x = Q['wiki2026'][q]; w = lambda t: set(norm(t).split()); return max(len(w(x['question']) & w(p['question'])) / len(w(x['question']) | w(p['question'])) for p in pairs(x))
z = sorted((overlap(q), q) for q in asked); n = len(z)
print('== asked questions in thirds by word overlap with the training question, share right')
for p in (z[i * n // 3:(i + 1) * n // 3] for i in range(3)): print(f'  {p[0][0]:.2f}-{p[-1][0]:.2f}: ' + ', '.join(f"{a} {st.mean(R[a]['asked'][q][0] for _, q in p):.3f}" for a in ('T', 'R', 'G', 'L1')))
REF = re.compile(r"not (directly|explicitly|based|provided)|no (credible|known|verified|reliable|documented|publicly|widely)|knowledge cutoff|hypothetical|fictional|there is no|did not", re.I)
print('== wrong answers on asked questions that sound like refusals (phrases such as "not directly provided", "no credible")')
for a in ('T', 'R', 'T other doc', 'R other doc', 'unchanged'):
    w = [v[3] for v in R[a]['asked'].values() if not v[0]]; print(f'  {a}: {sum(bool(REF.search(t)) for t in w)} of {len(w)}')

print('\n== training: mean / median / highest last-epoch example loss per passage')
for a, f in (('T', f'{O}/train/T.json'), ('R', f'{O}/train/R.json'), ('G seed 0', f'{B}/train/G_s0.json')):
    t = rd(f); v = [x['last_epoch_example_loss'] for x in t['per_passage'].values()]
    print(f"  {a}: {st.mean(v):.3f} / {st.median(v):.3f} / {max(v):.3f}; {t['passages']} passages, {t['seconds']:.0f} s, peak {t['gpu_peak_gb']:.1f} GB, {t['numbers_per_passage']:,} numbers")
for a in 'TR': print(f"  learning rate {a}: {rd(f'{O}/lr/{a}.json')}; smoke answering check {rd(f'{O}/smoke/{a}.json')['check_identical']}")
print('\n== jobs')
T = {}
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    x = open(f).read(); m = re.search(r'rc=(\d+) after (\d+) s', x); head = re.search(r'^[0-9a-f]{40}$', x, re.M).group()[:7]
    print(f"  {os.path.basename(f)}: commit {head}, " + (f'rc={m[1]} {m[2]} s' if m else 'stopped at its time limit')); T[os.path.basename(f)] = int(m[2]) if m else None
print(f'  finished jobs {sum(v for v in T.values() if v)} s = {sum(v for v in T.values() if v) / 3600:.2f} GPU-hours')
