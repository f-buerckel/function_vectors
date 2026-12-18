"""Experiment 28: every number of the README from outputs/eval, outputs/data, outputs/train, outputs/smoke and outputs/logs.
Usage (repo root):
  python findings/2026-12-18_qwen3-8b_gated_vs_lora/analysis/tables.py findings/2026-12-18_qwen3-8b_gated_vs_lora/outputs
Same groups and scoring as experiment 27's tables.py ("asked" = wiki2026 questions whose answer is the answer of one of
the passage's pairs 1-10, which Qwen3-4B wrote); contains at 20 tokens (main, comparable to 22-27) and at 40 tokens;
paired differences with 95% bootstrap intervals over facts (5,000 resamples, seed 0). The error categories are a
heuristic (first sentence of the answer), checked by reading about 5 answers per category."""
import json, re, string, sys, random, os, glob, statistics as st, collections
O = sys.argv[1]


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "


def first(t):
    t = t.strip(); m = re.search(r"(?<![A-Z])[.!?](\s|$)|\n", t)
    return t[:m.start() + 1] if m else t


D, E = f'{O}/data', f'{O}/eval'
tr = json.load(open(f'{D}/train_q10.json'))
Q = {s: {q['qid']: q for q in json.load(open(f'{D}/{s}.json'))['questions']} for s in ('wiki2026', 'heldout', 'unasked', 'general_known')}
P = json.load(open(f'{D}/wiki2026.json'))['passages']
asked = {q for q, x in Q['wiki2026'].items() if any(has(a, p['answer']) for p in tr[x['oracle']]['qa'] for a in x['answer'])}
GROUPS = {'asked': ('wiki2026', lambda q: q in asked), 'not asked': ('wiki2026', lambda q: q not in asked),
          'held-out': ('heldout', lambda q: True), 'never-asked': ('unasked', lambda q: True),
          'general': ('general_known', lambda q: True)}
POOL = ['not asked', 'held-out', 'never-asked']
COLS = ['asked', 'not asked', 'held-out', 'never-asked', 'pooled', 'general']
ARMS = {'unchanged model': ('none_{s}', 'none'), 'passage in prompt': ('ceiling_{s}', 'ceiling'),
        'G gated vectors': ('G_ep20_{s}', 'oracle'), 'C LoRA': ('C_ep20_{s}', 'oracle'), 'CG LoRA + protection': ('CG_ep20_{s}', 'oracle'),
        'G other doc': ('G_ep20_{s}', 'ctrl_oracle'), 'C other doc': ('C_ep20_{s}', 'ctrl_oracle'), 'CG other doc': ('CG_ep20_{s}', 'ctrl_oracle')}
res, rows_all = {}, {}
for a, (pat, cond) in ARMS.items():
    res[a], rows_all[a] = {}, {}
    for g, (s, f) in GROUPS.items():
        p = f'{E}/{pat.format(s=s)}.json'
        if not os.path.exists(p) and s == 'general_known': p = f'{E}/{pat.format(s="general")}.json'
        if not os.path.exists(p): continue
        rows = {r['qid']: r for r in json.load(open(p))['rows'] if r['cond'] == cond and r['qid'] in Q[s] and f(r['qid'])}
        if not rows: continue
        rows_all[a][g] = rows
        res[a][g] = {q: (r['contains'], r.get('contains40', r['contains']), Q[s][q]['group']) for q, r in rows.items()}
    if all(g in res[a] for g in POOL): res[a]['pooled'] = {(g, q): v for g in POOL for q, v in res[a][g].items()}

print('== questions per group:', {c: len(res['G gated vectors'][c]) for c in COLS},
      f"(general: {len(Q['general_known'])} of 600 PopQA rows the unchanged model gets right)")
for k, lab in ((0, 'contains in 20 tokens (main)'), (1, 'contains in 40 tokens (passage in prompt and unchanged model: 20 only)')):
    print(f'\n== share right, {lab}'); print(f"{'arm':22}" + ''.join(f'{c:>13}' for c in COLS))
    for a in ARMS:
        print(f'{a:22}' + ''.join(f"{sum(v[k] for v in res[a][c].values()) / len(res[a][c]):13.3f}" if c in res[a] else f"{'—':>13}" for c in COLS))


def boot(a, b, c, k, n=5000):
    A, B = res[a][c], res[b][c]; byg = {}
    for q in A: byg.setdefault(A[q][2], []).append(q)
    gs = list(byg); d = lambda qs: sum(A[q][k] - B[q][k] for q in qs) / len(qs)
    rnd = random.Random(0); xs = sorted(d([q for g in (rnd.choice(gs) for _ in gs) for q in byg[g]]) for _ in range(n))
    return f'{d(list(A)):+.3f} [{xs[int(.025 * n)]:+.3f}, {xs[int(.975 * n)]:+.3f}]'


PAIRS = [('G gated vectors', 'CG LoRA + protection'), ('G gated vectors', 'C LoRA'), ('CG LoRA + protection', 'C LoRA'),
         ('G gated vectors', 'G other doc'), ('CG LoRA + protection', 'CG other doc')]
for k, lab in ((0, '20'), (1, '40')):
    print(f'\n== paired differences ({lab} tokens), 95% bootstrap over facts')
    for a, b in PAIRS:
        print(f'  {a.split()[0]} - {b:22}' + ''.join(f'  {c}: {boot(a, b, c, k)}' for c in ('asked', 'pooled', 'general') if c in res[b]))

print('\n== answers that reach 40 tokens and mean answer length (tokens) on general questions')
for a in ('G gated vectors', 'C LoRA', 'CG LoRA + protection'):
    g = rows_all[a]['general']
    print(f"  {a:22} at 40 tokens {sum(r['ntok_answer'] >= 40 for r in g.values()):3} of {len(g)}, mean length {st.mean(r['ntok_answer'] for r in g.values()):.1f}")
ce = rows_all['passage in prompt']
w = [(g, q) for g in ('asked', 'not asked') for q, r in ce[g].items() if not r['contains']]
print(f"  passage in prompt, wiki2026: {len(w)} wrong, {sum(not ce[g][q]['text'].strip().endswith(('.', '!', '?')) for g, q in w)} of them end without a full stop in 20 tokens")

REF = re.compile(r"not (directly |explicitly )?(provided|given|mentioned|stated|specified|available)|no information|does not (provide|mention|specify)|unknown|cannot", re.I)
STOP = set('the a an in of and or to for on at by with from is was were be as it this that its his her their which who what when where how not'.split())


def ents(t):
    toks = re.findall(r"[A-Za-z][\w'\-]*|\d[\d,\.]*", t)
    return [w.strip('.,') for i, w in enumerate(toks) if w.lower() not in STOP and (w[0].isdigit() or (w[0].isupper() and (i > 0 or len(toks) <= 4)))]


def classify(s, q, text):
    x = Q[s][q]; f = first(text); pas = P[x['oracle']]['passage']; trained = [p['answer'] for p in tr[x['oracle']]['qa']]
    if REF.search(f): return 'refusal'
    gold = set(w for a in x['answer'] for w in norm(a).split()) - STOP
    if gold & (set(norm(f).split()) - STOP): return 'near miss'
    if any(has(a, f) for a in trained if not has(a, x['question'])): return 'trained answer'
    qn = norm(x['question']).split()
    if any(has(w, pas) for w in ents(f) if norm(w) and norm(w) not in qn): return 'passage term'
    return 'other'


CATS = ['refusal', 'near miss', 'trained answer', 'passage term', 'other']
print('\n== wrong answers (20 tokens) by kind (heuristic, first sentence): refusal, near miss (shares a word with the gold'
      ' answer), another trained answer of the passage, another term of the passage, other')
for g in ('asked', 'pooled', 'general'):
    print(f'  {g}')
    for a in ('unchanged model', 'G gated vectors', 'C LoRA', 'CG LoRA + protection'):
        if g not in rows_all[a] and g != 'pooled': continue
        items = [(gg, q, r) for gg in (POOL if g == 'pooled' else [g]) for q, r in rows_all[a][gg].items() if not r['contains']]
        c = collections.Counter(classify(GROUPS[gg][0], q, r['text']) for gg, q, r in items)
        print(f'    {a:22} wrong {len(items):3}: ' + ', '.join(f'{k} {c[k]}' for k in CATS))
G, CG = rows_all['G gated vectors']['asked'], rows_all['CG LoRA + protection']['asked']
d = [q for q in G if CG[q]['contains'] and not G[q]['contains']]
print(f"  asked, G wrong and CG right: {len(d)} (G right at 40 tokens: {sum(G[q]['contains40'] for q in d)}); "
      f"CG wrong and G right: {sum(G[q]['contains'] and not CG[q]['contains'] for q in G)}")

print('\n== training')
for a in ('G', 'C', 'CG'):
    t = json.load(open(f'{O}/train/{a}.json')); pp = t['per_passage']
    line = (f"  {a}: {t['passages']} passages, {t['seconds']:.0f} s, GPU peak {t['gpu_peak_gb']:.1f} GB, numbers per passage "
            f"{t['numbers_per_passage']:,}, mean last-epoch example loss {st.mean(v['last_epoch_example_loss'] for v in pp.values()):.3f}")
    if a == 'G':
        own = [v['gate']['own pairs'] for v in pp.values()]; pr = [v['gate']['protection'] for v in pp.values()]
        line += (f"\n     gate: own pairs mean {st.mean(own):.2f} (per passage {min(own):.2f}-{max(own):.2f}), protection questions "
                 f"mean {st.mean(pr):.2f} (median {st.median(pr):.2f}, max {max(pr):.2f})")
    print(line)
t = {a: json.load(open(f'{O}/train/{a}.json'))['numbers_per_passage'] for a in ('G', 'C')}
print(f"  LoRA / G numbers per passage: {t['C'] / t['G']:.1f}x")
tq = json.load(open(f'{D}/teacher_q10.json')); tg = json.load(open(f'{D}/teacher_general.json'))
print(f"  distillation teacher (8B with the passage): {sum(x['has_answer'] for v in tq.values() for x in v)} of "
      f"{sum(len(v) for v in tq.values())} answers contain the pair's answer")
print(f"  general teacher (8B without passage): {len(tg)} answers, {sum(len(v['tokens']) >= 48 for v in tg.values())} at the 48-token cap, "
      f"{sum(v['text'].strip().startswith('not') for v in tg.values())} start with 'not'")
for a in ('G', 'C', 'CG'):
    s = json.load(open(f'{O}/smoke/{a}_ep2.json'))
    print(f"  smoke {a}: answering check against utils.predict {s['check_identical']}")
print('\n== jobs (from the logs)')
tot = 0
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    m = re.findall(r'rc=(\d+) after (\d+) s', open(f).read())
    tot += sum(int(x[1]) for x in m); print(f'  {os.path.basename(f)}: ' + ', '.join(f'rc={r} {int(s)} s' for r, s in m))
print(f'  total {tot} s = {tot / 3600:.2f} GPU-hours')
