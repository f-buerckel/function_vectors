"""Experiment 26: all numbers of the README from outputs/eval, outputs/data, outputs/train and outputs/logs.
Usage (repo root):
  python findings/2026-12-15_qwen3-4b_vector_losses/analysis/tables.py findings/2026-12-15_qwen3-4b_vector_losses/outputs
Groups: wiki2026 asked / not asked by pairs 1-10, held-out pairs 11-20 (the 78 kept after the hand filter of commit
432483a; experiment 26 answered all 106), never-asked (53), the three untrained groups pooled (181), general (365 PopQA
questions the unchanged model answers). `contains` and answer-in-first-sentence; paired differences with 95% bootstrap
intervals over facts (5,000 resamples, seed 0)."""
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
E = f'{O}/eval'
ARMS = [
    ('unchanged model', f'{E}/none_{{s}}.json', 'none'),
    ('passage in prompt', f'{E}/ceiling_{{s}}.json', 'ceiling'),
    ('vectors ce ep10', f'{E}/ce_ep10_{{s}}.json', 'oracle'),
    ('vectors ce ep20', f'{E}/ce_ep20_{{s}}.json', 'oracle'),
    ('vectors ce_text ep10', f'{E}/ce_text_ep10_{{s}}.json', 'oracle'),
    ('vectors ce_text ep20', f'{E}/ce_text_ep20_{{s}}.json', 'oracle'),
    ('vectors kd ep10', f'{E}/kd_ep10_{{s}}.json', 'oracle'),
    ('vectors kd ep20', f'{E}/kd_ep20_{{s}}.json', 'oracle'),
    ('vectors kd_text ep10', f'{E}/kd_text_ep10_{{s}}.json', 'oracle'),
    ('vectors kd_text ep20', f'{E}/kd_text_ep20_{{s}}.json', 'oracle'),
    ('PRAG LoRA ep5', f'{E}/lora_ep5_{{s}}.json', 'oracle'),
    ('PRAG LoRA ep10', f'{E}/lora_ep10_{{s}}.json', 'oracle'),
    ('ce ep20 other doc', f'{E}/ce_ep20_{{s}}.json', 'ctrl_oracle'),
    ('ce_text ep20 other doc', f'{E}/ce_text_ep20_{{s}}.json', 'ctrl_oracle'),
    ('kd ep20 other doc', f'{E}/kd_ep20_{{s}}.json', 'ctrl_oracle'),
    ('kd_text ep20 other doc', f'{E}/kd_text_ep20_{{s}}.json', 'ctrl_oracle'),
    ('PRAG LoRA ep10 other doc', f'{E}/lora_ep10_{{s}}.json', 'ctrl_oracle'),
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

print('== questions per group:', {g: len(res['vectors ce ep20'][g]) for g in COLS})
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


P = 'PRAG LoRA ep10'
print('\n== paired differences (contains), 95% bootstrap over facts')
pairs = [(f'vectors {l} ep20', 'vectors ce ep20') for l in ('ce_text', 'kd', 'kd_text')] + \
        [(f'vectors {l} ep20', 'unchanged model') for l in ('ce', 'ce_text', 'kd', 'kd_text')] + \
        [(P, 'vectors kd_text ep20'), (P, 'vectors ce ep20'), (P, 'unchanged model')]
for a, b in pairs:
    print(f'  {a} − {b}')
    for g in COLS:
        if g in res[a] and g in res[b]:
            d, lo, hi = boot(a, b, g); print(f'     {g:20} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]')

print('\n== general questions: answers that refuse ("not ... provided/given/mentioned") and wrong answers')
REF = re.compile(r'not (directly )?(provided|given|mentioned|stated|available)', re.I)
for name, _, _ in ARMS[:12]:
    t, r = texts[name].get('general'), res[name].get('general')
    if not t: continue
    wrong = [q for q in t if not r[q][0]]
    print(f'  {name:28} wrong {len(wrong):3}, of these refusals {sum(bool(REF.search(t[q])) for q in wrong):3}')

print('\n== training (81 passages, one A100 40 GB)')
for f in sorted(glob.glob(f'{O}/train/*.json')):
    t = json.load(open(f)); a = t['args']
    print(f"  {os.path.basename(f)[:-5]:8} lr {a.get('lr')} snaps {a.get('snaps')}; {t['seconds']:.0f} s, peak {t['gpu_peak_gb']:.1f} GB; "
          f"loss first step {t['loss_first_step']:.3f}, last step {t['loss_last_step']:.4f}")
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    last = open(f).read().strip().splitlines()[-1]
    print(f'  job {os.path.basename(f):26} {last[:110]}')
kd = json.load(open(f'{D}/teacher_q10.json'))
rows = [x for v in kd.values() for x in v]
print(f"  distillation teacher: {len(rows)} answers, cut after the first sentence {sum(x['cut'] == 'sentence' for x in rows)}, "
      f"contain the pair's answer {sum(x['has_answer'] for x in rows)}")
