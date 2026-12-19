"""Experiment 30: every number of the README from outputs/eval (30), outputs/base (experiment 28: G, CG, C seed 0,
unchanged model, passage in prompt), outputs/data, outputs/train, outputs/lr, outputs/smoke and outputs/logs.
Usage (repo root):
  python findings/2026-12-19_qwen3-8b_size_matched_lora_seeds/analysis/tables.py findings/2026-12-19_qwen3-8b_size_matched_lora_seeds/outputs
Groups and scoring as experiment 28 (contains at 20 tokens main, 40 as check). Paired differences with 95% bootstrap
intervals over facts (5,000 resamples, seed 0): per seed pair, and on the mean over the three seeds per question
("seed mean"), which averages out the run-to-run noise but not the facts' sampling."""
import json, re, string, sys, random, os, glob, statistics as st, collections
O = sys.argv[1]


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
D = f'{O}/data'
tr = json.load(open(f'{D}/train_q10.json'))
Q = {s: {q['qid']: q for q in json.load(open(f'{D}/{s}.json'))['questions']} for s in ('wiki2026', 'heldout', 'unasked', 'general_known')}
asked = {q for q, x in Q['wiki2026'].items() if any(has(a, p['answer']) for p in tr[x['oracle']]['qa'] for a in x['answer'])}
GROUPS = {'asked': ('wiki2026', lambda q: q in asked), 'not asked': ('wiki2026', lambda q: q not in asked),
          'held-out': ('heldout', lambda q: True), 'never-asked': ('unasked', lambda q: True), 'general': ('general_known', lambda q: True)}
POOL = ['not asked', 'held-out', 'never-asked']
COLS = ['asked', 'not asked', 'held-out', 'never-asked', 'pooled', 'general']
MAIN = ['asked', 'pooled', 'general']


def path(arm, seed, s):
    for p in (f'{O}/eval/{arm}_s{seed}_{s}.json', f'{O}/base/{arm}_s{seed}_{s}.json'):
        if os.path.exists(p): return p


def load(p_of, cond='oracle'):
    r, txt = {}, {}
    for g, (s, f) in GROUPS.items():
        p = p_of(s)
        if p is None or not os.path.exists(p): continue
        rows = {x['qid']: x for x in json.load(open(p))['rows'] if x['cond'] == cond and x['qid'] in Q[s] and f(x['qid'])}
        if not rows: continue
        r[g] = {q: (x['contains'], x.get('contains40', x['contains']), Q[s][q]['group']) for q, x in rows.items()}
        txt[g] = rows
    if all(g in r for g in POOL): r['pooled'] = {(g, q): v for g in POOL for q, v in r[g].items()}
    return r, txt


ARMS = ['G', 'CG', 'L1', 'L2']
NUM = {'G': 294948, 'CG': 3538944, 'L1': 294912, 'L2': 294912}
R, T = {}, {}
for a in ARMS:
    for s in (0, 1, 2):
        R[(a, s)], T[(a, s)] = load(lambda x: path(a, s, x))
        R[(a, s, 'other')], _ = load(lambda x: path(a, s, x), 'ctrl_oracle')
R[('C', 0)], T[('C', 0)] = load(lambda x: path('C', 0, x))
R[('none',)], _ = load(lambda x: f'{O}/base/none_{"general" if x == "general_known" else x}.json', 'none')
R[('ceiling',)], _ = load(lambda x: f'{O}/base/ceiling_{x}.json' if x != 'general_known' else None, 'ceiling')
share = lambda r, c, k=0: sum(v[k] for v in r[c].values()) / len(r[c])
print('== questions per group:', {c: len(R[('G', 0)][c]) for c in COLS})

for k, lab in ((0, '20 tokens (main)'), (1, '40 tokens')):
    print(f'\n== share right, {lab}, per seed (seed 0 of G, CG, C = experiment 28)')
    print(f"{'arm':14}" + ''.join(f'{c:>13}' for c in COLS))
    for key in [('none',), ('ceiling',), ('C', 0)] + [(a, s) for a in ARMS for s in (0, 1, 2)]:
        r = R[key]
        print(f"{' '.join(map(str, key)):14}" + ''.join(f'{share(r, c, k):13.3f}' if c in r else f"{'—':>13}" for c in COLS))
    print(f'\n== mean over seeds 0-2 (range), {lab}')
    for a in ARMS:
        line = f'{a:4} ({NUM[a]:>9,} numbers)'
        for c in MAIN:
            v = [share(R[(a, s)], c, k) for s in (0, 1, 2)]
            line += f'   {c} {st.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})'
        print(line)


def boot(A, B, c, k=0, n=5000):
    """A, B: {key: (value, group)} with float values (one seed's 0/1 or the seed mean)."""
    byg = {}
    for q in A: byg.setdefault(A[q][1], []).append(q)
    gs = list(byg); d = lambda qs: sum(A[q][0] - B[q][0] for q in qs) / len(qs)
    rnd = random.Random(0); xs = sorted(d([q for g in (rnd.choice(gs) for _ in gs) for q in byg[g]]) for _ in range(n))
    return f'{d(list(A)):+.3f} [{xs[int(.025 * n)]:+.3f}, {xs[int(.975 * n)]:+.3f}]'


one = lambda key, c, k=0: {q: (v[k], v[2]) for q, v in R[key][c].items()}
mean3 = lambda a, c, k=0: {q: (st.mean(R[(a, s)][c][q][k] for s in (0, 1, 2)), v[2]) for q, v in R[(a, 0)][c].items()}
for k, lab in ((0, '20'), (1, '40')):
    print(f'\n== paired differences on the seed mean ({lab} tokens), 95% bootstrap over facts')
    for a, b in (('L1', 'G'), ('L2', 'G'), ('L1', 'CG'), ('L2', 'CG'), ('G', 'CG'), ('L1', 'L2')):
        print(f'  {a:2} - {b:3}' + ''.join(f'   {c}: {boot(mean3(a, c, k), mean3(b, c, k), c)}' for c in MAIN))
print('\n== paired differences per seed (20 tokens): same seed number')
for a, b in (('L1', 'G'), ('L2', 'G'), ('G', 'CG'), ('L1', 'CG')):
    for s in (0, 1, 2):
        print(f'  {a:2} - {b:3} seed {s}' + ''.join(f'   {c}: {boot(one((a, s), c), one((b, s), c), c)}' for c in MAIN))
print('\n== seed against seed within an arm (20 tokens)')
for a in ARMS:
    for s, t in ((1, 0), (2, 0), (2, 1)):
        print(f'  {a:2} s{s} - s{t}' + ''.join(f'   {c}: {boot(one((a, s), c), one((a, t), c), c)}' for c in MAIN))
print('\n== asked questions right in 3 / 1-2 / 0 of the seeds')
for a in ARMS:
    n = collections.Counter(sum(R[(a, s)]['asked'][q][0] for s in (0, 1, 2)) for q in R[(a, 0)]['asked'])
    print(f'  {a:2}: all 3 {n[3]}, mixed {n[1] + n[2]}, none {n[0]}')
print('\n== another document\'s item (seed mean of the share): asked / pooled')
for a in ARMS:
    print(f'  {a:2}: ' + ' / '.join(f"{st.mean(share(R[(a, s, 'other')], c) for s in (0, 1, 2)):.3f}" for c in ('asked', 'pooled')))

print('\n== answer length on general questions (seed 0..2: mean tokens, answers reaching 40 tokens)')
for a in ARMS:
    print(f'  {a:2}: ' + ', '.join(f"s{s} {st.mean(x['ntok_answer'] for x in T[(a, s)]['general'].values()):.1f} / "
                                     f"{sum(x['ntok_answer'] >= 40 for x in T[(a, s)]['general'].values())}" for s in (0, 1, 2)))
REF = re.compile(r"not (directly |explicitly )?(provided|given|mentioned|stated|specified|available)|no information|does not (provide|mention|specify)", re.I)
print('  wrong general answers that refuse (seed 0..2): ' + '; '.join(
    f"{a} " + ','.join(str(sum(1 for x in T[(a, s)]['general'].values() if not x['contains'] and REF.search(x['text']))) for s in (0, 1, 2)) for a in ARMS))

print('\n== learning rate of the small LoRAs (7 smoke passages, seed 0, 20 epochs): mean last-epoch example loss')
for v in ('L1', 'L2'):
    d = json.load(open(f'{O}/lr/{v}.json')); print(f"  {v}: {d['mean_last_epoch_example_loss']} -> {d['lr']}")
print('\n== training (81 passages)')
for a in ARMS:
    for s in (0, 1, 2):
        t = json.load(open(f'{O}/train/{a}_s{s}.json')); pp = t['per_passage']
        line = (f"  {a:2} s{s}: seed {t.get('seed', 0)}, lr {t['args']['lr']}, {t['seconds']:.0f} s, peak {t['gpu_peak_gb']:.1f} GB, "
                f"{t['numbers_per_passage']:,} numbers, last-epoch example loss {st.mean(v['last_epoch_example_loss'] for v in pp.values()):.3f}")
        if a == 'G':
            line += (f", gate own {st.mean(v['gate']['own pairs'] for v in pp.values()):.2f} "
                     f"protection {st.mean(v['gate']['protection'] for v in pp.values()):.2f}")
        print(line)
print('  smoke answering checks: ' + ', '.join(f"{os.path.basename(p)[:-9]} {json.load(open(p))['check_identical']}" for p in sorted(glob.glob(f'{O}/smoke/*_ep2.json'))))
print('\n== jobs (from the logs)')
tot = 0
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    txt = open(f).read(); head = txt.splitlines()[0]; m = re.findall(r'rc=(\d+) after (\d+) s', txt)
    tot += sum(int(x[1]) for x in m)
    print(f"  {os.path.basename(f)}: {head.split(': ')[0].split(' on ')[-1]}, " + ', '.join(f'rc={r} {int(s)} s' for r, s in m))
print(f'  total {tot} s = {tot / 3600:.2f} GPU-hours (including the failed jobs)')
