"""Experiment 26b: all numbers of the README from outputs/eval (26b), outputs/exp26_eval (experiment 26's baselines),
outputs/data, outputs/train and outputs/logs.
Usage (repo root):
  python findings/2026-12-15_qwen3-4b_lora_plus_vectors/analysis/tables.py findings/2026-12-15_qwen3-4b_lora_plus_vectors/outputs
- storage check (text LoRA completes the passage at the answer) for the unchanged model and 3 snapshots;
- share of answers that contain the answer, per arm and question group: wiki2026 asked / not asked by pairs 1-10,
  held-out pairs 11-20 (78, hand-filtered), never-asked (53), the three untrained groups pooled, general (365);
- the same with the answer required in the first sentence;
- paired differences with 95% bootstrap intervals over facts (5,000 resamples, seed 0; a wiki2026 fact = its 3
  phrasings, every held-out / never-asked / general question its own fact);
- questions won and lost between arms; training times."""
import json, re, string, sys, random, glob, os
O = sys.argv[1]


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "


def first(t):   # first sentence: up to the first . ! ? followed by white space (not after a single capital) or a line break
    t = t.strip()
    m = re.search(r"(?<![A-Z])[.!?](\s|$)|\n", t)
    return t[:m.start() + 1] if m else t


D = f'{O}/data'
tr = json.load(open(f'{D}/train_q10.json'))
Q = {s: {q['qid']: q for q in json.load(open(f'{D}/{s}.json'))['questions']} for s in ('wiki2026', 'heldout', 'unasked', 'general_known')}
asked = {q for q, x in Q['wiki2026'].items() if any(has(a, p['answer']) for p in tr[x['oracle']]['qa'] for a in x['answer'])}
GROUPS = {   # name: (file set, question filter)
    'wiki asked': ('wiki2026', lambda q: q in asked), 'wiki not asked': ('wiki2026', lambda q: q not in asked),
    'held-out': ('heldout', lambda q: True), 'never-asked': ('unasked', lambda q: True),
    'general': ('general_known', lambda q: True)}
POOL = ['wiki not asked', 'held-out', 'never-asked']
E26, E = f'{O}/exp26_eval', f'{O}/eval'
ARMS = [   # name, file pattern ({s} = set), condition; None = not answered for that set
    ('unchanged model', f'{E26}/none_{{s}}.json', 'none'),
    ('passage in prompt', f'{E26}/ceiling_{{s}}.json', 'ceiling'),
    ('vectors alone (kd_text, exp 26)', f'{E26}/kd_text_ep20_{{s}}.json', 'oracle'),
    ('PRAG LoRA ep5 (exp 26)', f'{E26}/lora_ep5_{{s}}.json', 'oracle'),
    ('PRAG LoRA ep10 (exp 26)', f'{E26}/lora_ep10_{{s}}.json', 'oracle'),
    ('P+V', f'{E}/P_ep20_{{s}}.json', 'oracle'),
    ('P+V ep10', f'{E}/P_ep10_{{s}}.json', 'oracle'),
    ('P+V vectors without LoRA', f'{E}/P_ep20_vecsonly_{{s}}.json', 'oracle'),
    ('P+V vectors + other doc LoRA', f'{E}/P_ep20_{{s}}.json', 'wrong_lora'),
    ('P+V other doc (both)', f'{E}/P_ep20_{{s}}.json', 'ctrl_oracle'),
    ('text LoRA', f'{E}/textlora_{{s}}.json', 'oracle'),
    ('text LoRA other doc', f'{E}/textlora_{{s}}.json', 'ctrl_oracle'),
    ('T+V', f'{E}/T_ep20_{{s}}.json', 'oracle'),
    ('T+V ep10', f'{E}/T_ep10_{{s}}.json', 'oracle'),
    ('T+V vectors without LoRA', f'{E}/T_ep20_vecsonly_{{s}}.json', 'oracle'),
    ('T+V vectors + other doc LoRA', f'{E}/T_ep20_{{s}}.json', 'wrong_lora'),
    ('T+V other doc (both)', f'{E}/T_ep20_{{s}}.json', 'ctrl_oracle'),
]


def load(pat, cond, s):
    p = pat.format(s=s)
    if not os.path.exists(p): return None
    rows = {r['qid']: r for r in json.load(open(p))['rows'] if r['cond'] == cond and r['qid'] in Q[s]}
    if s == 'heldout': assert len(rows) == 78, (p, len(rows))   # experiment 26 answered 106; filtered here by qid
    return rows


# res[arm][group] = {qid: (contains, first-sentence)}
res = {}
for name, pat, cond in ARMS:
    res[name] = {}
    for g, (s, f) in GROUPS.items():
        rows = load(pat, cond, s)
        if not rows: continue   # not answered for this set or condition
        res[name][g] = {q: (r['contains'], int(any(has(a, first(r['text'])) for a in Q[s][q]['answer']))) for q, r in rows.items() if f(q)}
    if all(g in res[name] for g in POOL):
        res[name]['untrained (pooled)'] = {(g, q): v for g in POOL for q, v in res[name][g].items()}
COLS = ['wiki asked', 'wiki not asked', 'held-out', 'never-asked', 'untrained (pooled)', 'general']

print('== storage check: answer in 10 tokens after the passage text up to the answer (facts with the answer in the passage)')
for n in ('none', 'step50', 'step100', 'step150'):
    s = json.load(open(f'{E}/storage_{n}.json'))['summary']
    print(f"  {n:8} " + '  '.join(f"{k} {v['contains']:.3f} ({v['facts']} facts, mean logp {v['logp']:.2f})" for k, v in s.items()))
print('  gate:', json.load(open(f'{E}/gate.json')))

print('\n== questions per group:', {g: len(res['P+V'][g]) for g in COLS}, '| wiki facts asked / not asked:',
      len({Q['wiki2026'][q]['group'] for q in asked}), len({x['group'] for q, x in Q['wiki2026'].items() if q not in asked}))
for k, label in ((0, 'contains anywhere in 20 tokens'), (1, 'answer in the first sentence')):
    print(f'\n== share right ({label})')
    print(f"{'arm':32}" + ''.join(f'{c:>20}' for c in COLS))
    for name, _, _ in ARMS:
        line = f'{name:32}'
        for c in COLS:
            r = res[name].get(c)
            line += f"{'—':>20}" if not r else f"{sum(v[k] for v in r.values()):>8}/{len(r):<4} {sum(v[k] for v in r.values()) / len(r):.3f} "
        print(line)


def fact(g, q):
    if g == 'untrained (pooled)': g, q = q
    return Q['wiki2026'][q]['group'] if g.startswith('wiki') else f'{g}:{q}'


def boot(a, b, g, n=5000):
    ra, rb = res[a][g], res[b][g]
    ks = sorted(set(ra) & set(rb)); assert len(ks) == len(ra) == len(rb)
    by = {}
    for k in ks: by.setdefault(fact(g, k), []).append(ra[k][0] - rb[k][0])
    fs = sorted(by); random.seed(0)
    m = lambda sel: sum(sum(by[f]) for f in sel) / sum(len(by[f]) for f in sel)
    bs = sorted(m([random.choice(fs) for _ in fs]) for _ in range(n))
    return m(fs), bs[int(.025 * n)], bs[int(.975 * n) - 1]


print('\n== paired differences (contains), 95% bootstrap over facts')
for a, b in [('P+V', 'PRAG LoRA ep10 (exp 26)'), ('T+V', 'text LoRA'), ('T+V', 'PRAG LoRA ep10 (exp 26)'),
             ('text LoRA', 'PRAG LoRA ep10 (exp 26)'), ('T+V', 'T+V vectors + other doc LoRA'), ('P+V', 'vectors alone (kd_text, exp 26)'),
             ('T+V', 'vectors alone (kd_text, exp 26)')]:
    print(f'  {a} − {b}')
    for g in COLS:
        if g in res[a] and g in res[b]:
            d, lo, hi = boot(a, b, g); print(f'     {g:20} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]')

print('\n== won / lost (contains): first arm right and second wrong / the reverse')
for a, b in [('T+V', 'text LoRA'), ('P+V', 'PRAG LoRA ep10 (exp 26)')]:
    print(f'  {a} vs {b}: ' + '  '.join(f"{g} +{sum(res[a][g][q][0] > res[b][g][q][0] for q in res[a][g])}/−{sum(res[a][g][q][0] < res[b][g][q][0] for q in res[a][g])}"
                                       for g in COLS if g in res[a] and g in res[b] and g != 'untrained (pooled)'))

print('\n== training (81 passages, one A100 40 GB)')
for f in sorted(glob.glob(f'{O}/train/*.json')):
    t = json.load(open(f)); sec = t.get('seconds', t.get('seconds_this_job'))
    extra = ''
    if 'loss_last_step' in t: extra = f"loss first step {t['loss_first_step']:.3f}, last step {t['loss_last_step']:.4f}"
    if isinstance(t.get('passages'), dict):
        p = t['passages'].values()
        extra = f"passage loss: unchanged model {sum(x['loss_unchanged_model'] for x in p) / len(p):.3f}, step 50 {sum(x['loss_step50'] for x in p) / len(p):.4f}, step 150 {sum(x['loss_step150'] for x in p) / len(p):.4f}"
    if 'lora_effect' in t:
        le = t['lora_effect'].values()
        extra += f"; first example loss without / with LoRA {sum(x['loss_without_lora'] for x in le) / len(le):.3f} / {sum(x['loss_with_lora'] for x in le) / len(le):.3f}"
    print(f"  {os.path.basename(f):20} {sec:7.0f} s, GPU peak {t.get('gpu_peak_gb', 0):.1f} GB; {extra}")
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    last = open(f).read().strip().splitlines()[-1]
    print(f'  job {os.path.basename(f):26} {last}')
print('  reproduction check:', json.load(open(f'{O}/smoke/P_repro.json')), '| best loss:', json.load(open(f'{D}/best_loss.json'))['best'])
