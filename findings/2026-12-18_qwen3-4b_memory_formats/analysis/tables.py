"""Experiment 27: all numbers of the README from outputs/eval (27), outputs/base (experiments 26, 26b, 26c, copied),
outputs/data, outputs/train, outputs/logs and outputs/smoke.
Usage (repo root):
  python findings/2026-12-18_qwen3-4b_memory_formats/analysis/tables.py findings/2026-12-18_qwen3-4b_memory_formats/outputs
Same scoring and groups as experiment 26b/26c's tables.py; paired differences with 95% bootstrap intervals over facts
(5,000 resamples, seed 0)."""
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
    ('text LoRA (26b)', f'{B}/textlora_{{s}}.json', 'oracle'),
    ('C fresh LoRA (26c)', f'{B}/C_ep20_{{s}}.json', 'oracle'),
    ("C' (26c)", f'{B}/Cp_ep20_{{s}}.json', 'oracle'),
    ('vectors, no prot. (26)', f'{B}/kd_text_ep20_{{s}}.json', 'oracle'),
    ('V vectors', f'{E}/V_ep20_{{s}}.json', 'oracle'),
    ('S span-only vectors', f'{E}/S_ep20_{{s}}.json', 'oracle'),
    ('G gated vectors', f'{E}/G_ep20_{{s}}.json', 'oracle'),
    ('K prefix', f'{E}/K_ep20_{{s}}.json', 'oracle'),
    ('V other doc', f'{E}/V_ep20_{{s}}.json', 'ctrl_oracle'),
    ('S other doc', f'{E}/S_ep20_{{s}}.json', 'ctrl_oracle'),
    ('G other doc', f'{E}/G_ep20_{{s}}.json', 'ctrl_oracle'),
    ('K other doc', f'{E}/K_ep20_{{s}}.json', 'ctrl_oracle'),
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

print('== questions per group:', {g: len(res['V vectors'][g]) for g in COLS})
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


P, V = 'PRAG LoRA ep10 (26)', 'V vectors'
print('\n== paired differences (contains), 95% bootstrap over facts')
for a, b in [(x, V) for x in ('S span-only vectors', 'G gated vectors', 'K prefix')] + [(V, 'vectors, no prot. (26)')] + \
            [(x, P) for x in ('V vectors', 'S span-only vectors', 'G gated vectors', 'K prefix')] + [('K prefix', 'C fresh LoRA (26c)'), ('K prefix', 'text LoRA (26b)'), ('G gated vectors', 'C fresh LoRA (26c)'), ('G gated vectors', "C' (26c)"), ('G gated vectors', 'S span-only vectors'), ('G gated vectors', 'K prefix')]:
    print(f'  {a} − {b}')
    for g in COLS:
        if g in res[a] and g in res[b]:
            d, lo, hi = boot(a, b, g); print(f'     {g:20} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]')

print('\n== won / lost (contains) against V')
for a in ('S span-only vectors', 'G gated vectors', 'K prefix'):
    print(f'  {a} vs {V}: ' + '  '.join(f"{g} +{sum(res[a][g][q][0] > res[V][g][q][0] for q in res[a][g])}/−{sum(res[a][g][q][0] < res[V][g][q][0] for q in res[a][g])}"
                                       for g in COLS if g != 'untrained (pooled)'))

print('\n== general questions: answers that refuse ("not ... provided/given/mentioned") and wrong answers')
REF = re.compile(r'not (directly )?(provided|given|mentioned|stated|available)', re.I)
for name, _, _ in ARMS[:10]:
    t, r = texts[name].get('general'), res[name].get('general')
    if not t: continue
    wrong = [q for q in t if not r[q][0]]
    print(f'  {name:28} wrong {len(wrong):3}, of these refusals {sum(bool(REF.search(t[q])) for q in wrong):3}')

print('\n== training (81 passages x 220 steps, one A100 40 GB); loss parts = [example, KL general x 2], mean over passages')
for f in sorted(glob.glob(f'{O}/train/*.json')):
    t = json.load(open(f)); pp = list(t['per_passage'].values())
    mean = lambda key: [round(sum(x[key][i] for x in pp) / len(pp), 4) for i in range(len(pp[0][key]))]
    a = t['args']
    extra = ''
    if 'gate' in pp[0]:
        extra = '; mean gate: ' + ', '.join(f"{g} {sum(x['gate'][g] for x in pp) / len(pp):.3f}" for g in pp[0]['gate'])
    print(f"  {a['kind']} lr {a['lr']} lam_g {a['lam_g']}; {t['seconds']:.0f} s, peak {t['gpu_peak_gb']:.1f} GB; first step {mean('first_step_parts')}, "
          f"last step {mean('last_step_parts')}, last-epoch example loss {sum(x['last_epoch_example_loss'] for x in pp) / len(pp):.4f}{extra}")
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    last = open(f).read().strip().splitlines()[-1]
    print(f'  job {os.path.basename(f):26} {last[:110]}')
print('  K learning rate:', open(f'{O}/smoke/K_lr.txt').read().strip())
for f in sorted(glob.glob(f'{O}/smoke/*_ep2.json')):
    print('  smoke', os.path.basename(f), 'own answering identical to utils.predict:', json.load(open(f))['check_identical'])
tg = json.load(open(f'{D}/teacher_general.json'))
L = sorted(len(x['tokens']) for x in tg.values())
print(f'  general teacher: {len(tg)} answers, tokens median {L[len(L) // 2]}, at the 48-token cap {sum(x == 48 for x in L)}, '
      f'starting with "not directly provided" {sum(x["text"].strip().startswith("not ") for x in tg.values())}')
