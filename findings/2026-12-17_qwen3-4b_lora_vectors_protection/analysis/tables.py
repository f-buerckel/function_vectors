"""Experiment 26c: all numbers of the README from outputs/eval (26c), outputs/base (experiments 26 and 26b, copied),
outputs/data, outputs/train and outputs/logs.
Usage (repo root):
  python findings/2026-12-17_qwen3-4b_lora_vectors_protection/analysis/tables.py findings/2026-12-17_qwen3-4b_lora_vectors_protection/outputs
Same scoring and groups as experiment 26b's tables.py (share of answers containing the answer; wiki2026 asked / not asked
by pairs 1-10, held-out pairs 11-20 (78), never-asked (53), the three untrained groups pooled, general (365));
paired differences with 95% bootstrap intervals over facts (5,000 resamples, seed 0)."""
import json, re, string, sys, random, glob, os
O = sys.argv[1]


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "


def first(t):
    t = t.strip()
    m = re.search(r"(?<![A-Z])[.!?](\s|$)|\n", t)
    return t[:m.start() + 1] if m else t


D = f'{O}/data'
tr = json.load(open(f'{D}/train_q10.json'))
Q = {s: {q['qid']: q for q in json.load(open(f'{D}/{s}.json'))['questions']} for s in ('wiki2026', 'heldout', 'unasked', 'general_known')}
asked = {q for q, x in Q['wiki2026'].items() if any(has(a, p['answer']) for p in tr[x['oracle']]['qa'] for a in x['answer'])}
GROUPS = {'wiki asked': ('wiki2026', lambda q: q in asked), 'wiki not asked': ('wiki2026', lambda q: q not in asked),
          'held-out': ('heldout', lambda q: True), 'never-asked': ('unasked', lambda q: True),
          'general': ('general_known', lambda q: True)}
POOL = ['wiki not asked', 'held-out', 'never-asked']
B, E = f'{O}/base', f'{O}/eval'
ARMS = [
    ('unchanged model', f'{B}/none_{{s}}.json', 'none'),
    ('PRAG LoRA ep10 (26)', f'{B}/lora_ep10_{{s}}.json', 'oracle'),
    ('vectors alone (26)', f'{B}/kd_text_ep20_{{s}}.json', 'oracle'),
    ('P+V (26b)', f'{B}/P_ep20_{{s}}.json', 'oracle'),
    ('text LoRA (26b)', f'{B}/textlora_{{s}}.json', 'oracle'),
    ('T+V (26b)', f'{B}/T_ep20_{{s}}.json', 'oracle'),
    ('PG', f'{E}/PG_ep20_{{s}}.json', 'oracle'),
    ('PGQ', f'{E}/PGQ_ep20_{{s}}.json', 'oracle'),
    ('PGQ03', f'{E}/PGQ03_ep20_{{s}}.json', 'oracle'),
    ('PGX', f'{E}/PGX_ep20_{{s}}.json', 'oracle'),
    ('TGQ (T+V protected)', f'{E}/TGQ_ep20_{{s}}.json', 'oracle'),
    ('C fresh LoRA', f'{E}/C_ep20_{{s}}.json', 'oracle'),
    ("C' PRAG LoRA + more", f'{E}/Cp_ep20_{{s}}.json', 'oracle'),
    ('PG vectors + other LoRA', f'{E}/PG_ep20_{{s}}.json', 'wrong_lora'),
    ('PGQ vectors + other LoRA', f'{E}/PGQ_ep20_{{s}}.json', 'wrong_lora'),
    ('PGQ03 vectors + other LoRA', f'{E}/PGQ03_ep20_{{s}}.json', 'wrong_lora'),
    ('PGX vectors + other LoRA', f'{E}/PGX_ep20_{{s}}.json', 'wrong_lora'),
    ('TGQ vectors + other LoRA', f'{E}/TGQ_ep20_{{s}}.json', 'wrong_lora'),
    ('C other doc', f'{E}/C_ep20_{{s}}.json', 'ctrl_oracle'),
    ("C' other doc", f'{E}/Cp_ep20_{{s}}.json', 'ctrl_oracle'),
]


def load(pat, cond, s):
    p = pat.format(s=s)
    if s == 'general_known' and not os.path.exists(p): p = p.replace('general_known', 'general')
    if not os.path.exists(p): return None
    rows = {r['qid']: r for r in json.load(open(p))['rows'] if r['cond'] == cond and r['qid'] in Q[s]}
    if rows and s == 'heldout': assert len(rows) == 78, (p, len(rows))
    return rows


res, texts = {}, {}
for name, pat, cond in ARMS:
    res[name], texts[name] = {}, {}
    for g, (s, f) in GROUPS.items():
        rows = load(pat, cond, s)
        if not rows: continue
        res[name][g] = {q: (r['contains'], int(any(has(a, first(r['text'])) for a in Q[s][q]['answer']))) for q, r in rows.items() if f(q)}
        texts[name][g] = {q: r['text'] for q, r in rows.items() if f(q)}
    if all(g in res[name] for g in POOL):
        res[name]['untrained (pooled)'] = {(g, q): v for g in POOL for q, v in res[name][g].items()}
COLS = ['wiki asked', 'wiki not asked', 'held-out', 'never-asked', 'untrained (pooled)', 'general']

print('== questions per group:', {g: len(res['PG'][g]) for g in COLS})
for k, label in ((0, 'contains anywhere in 20 tokens'), (1, 'answer in the first sentence')):
    print(f'\n== share right ({label})')
    print(f"{'arm':28}" + ''.join(f'{c:>20}' for c in COLS))
    for name, _, _ in ARMS:
        line = f'{name:28}'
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


P, CP = 'PRAG LoRA ep10 (26)', "C' PRAG LoRA + more"
print('\n== paired differences (contains), 95% bootstrap over facts')
for a, b in [(x, P) for x in ('PG', 'PGQ', 'PGQ03', 'PGX', CP, 'C fresh LoRA', 'P+V (26b)')] + \
            [(x, CP) for x in ('PG', 'PGQ', 'PGQ03', 'PGX')] + [('TGQ (T+V protected)', 'text LoRA (26b)'), ('TGQ (T+V protected)', 'T+V (26b)'), ('PG', 'P+V (26b)'), ('PGQ', 'PG'), ('PGX', 'PG'), ('PGQ03', 'PGQ')]:
    print(f'  {a} − {b}')
    for g in COLS:
        if g in res[a] and g in res[b]:
            d, lo, hi = boot(a, b, g); print(f'     {g:20} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]')

print('\n== won / lost (contains) against the PRAG LoRA and against C\'')
for a in ('PG', 'PGQ', 'PGQ03', 'PGX', CP):
    for b in (P, CP):
        if a == b: continue
        print(f'  {a} vs {b}: ' + '  '.join(f"{g} +{sum(res[a][g][q][0] > res[b][g][q][0] for q in res[a][g])}/−{sum(res[a][g][q][0] < res[b][g][q][0] for q in res[a][g])}"
                                           for g in COLS if g != 'untrained (pooled)'))

print('\n== general questions: answers that refuse ("not ... provided/given/mentioned") and wrong answers')
REF = re.compile(r'not (directly )?(provided|given|mentioned|stated|available)', re.I)
for name, _, _ in ARMS[:13]:
    t, r = texts[name].get('general'), res[name].get('general')
    if not t: continue
    wrong = [q for q in t if not r[q][0]]
    print(f'  {name:28} wrong {len(wrong):3}, of these refusals {sum(bool(REF.search(t[q])) for q in wrong):3}')

print('\n== training (81 passages x 220 steps, one A100 40 GB); loss parts = [example, KL general x n_g, KL extra x n_q], mean over passages')
for f in sorted(glob.glob(f'{O}/train/*.json')):
    t = json.load(open(f)); pp = list(t['per_passage'].values())
    mean = lambda key: [round(sum(x[key][i] for x in pp) / len(pp), 4) for i in range(len(pp[0][key]))]
    a = t['args']
    print(f"  {os.path.basename(f)[:-5]:6} loss {a['loss']}{' +text_kl' if a['text_kl'] else ''} lam_g {a['lam_g']} lam_q {a['lam_q']} lr {a['lr']}"
          f" {'LoRA init ' + a['lora_init'].split('/')[-2] if a['lora_init'] else 'vectors on frozen LoRA'}; {t['seconds']:.0f} s, peak {t['gpu_peak_gb']:.1f} GB;"
          f" first step {mean('first_step_parts')}, last step {mean('last_step_parts')}")
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    last = open(f).read().strip().splitlines()[-1]
    print(f'  job {os.path.basename(f):26} {last[:110]}')
