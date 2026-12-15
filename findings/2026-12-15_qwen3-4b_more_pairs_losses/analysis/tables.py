"""Experiment 25: all numbers of the README from outputs/eval/*.json, outputs/data/{pairs,wiki2026}.json,
outputs/train/*.json and outputs/logs.
Usage (repo root):
  python findings/2026-12-15_qwen3-4b_more_pairs_losses/analysis/tables.py findings/2026-12-15_qwen3-4b_more_pairs_losses/outputs
- groups of the 299 test questions by which of the passage's 20 generated pairs has the answer (first 3 = experiment 16's
  pairs; 4-10; 11-20; none);
- contains / exact match for every loss, pair count and epoch; the other-document control at epoch 20;
- paired differences with 95% bootstrap intervals over the facts (5,000 resamples, seed 0);
- median log-probability of the answer per group;
- side effects: answers with 2+ trained answers of the passage, continuation after the first sentence and names/numbers
  in it that are neither in the passage nor in the question;
- candidates for scoring errors: right answer only after the first sentence, near misses (judged by hand in the README);
- training losses and GPU time."""
import json, re, string, sys, random, glob, os
O = sys.argv[1]


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
d = json.load(open(f'{O}/data/wiki2026.json')); P = d['passages']; Q = {q['qid']: q for q in d['questions']}
grp = {i: q['group'] for i, q in Q.items()}; qs = list(Q)
pairs = json.load(open(f'{O}/data/pairs.json'))
asked = lambda q, n: any(has(a, x['answer']) for x in pairs[Q[q]['oracle']][:n] for a in Q[q]['answer'])
G = {'first 3': [q for q in qs if asked(q, 3)], '4-10': [q for q in qs if asked(q, 10) and not asked(q, 3)],
     '11-20': [q for q in qs if asked(q, 20) and not asked(q, 10)], 'none': [q for q in qs if not asked(q, 20)]}
n = [len(v) for v in pairs.values()]
print(f"pairs: {len(pairs)} passages, {sum(n)} pairs (min {min(n)}, max {max(n)}); new pairs by attempt:",
      {a: sum(x['attempt'] == a for v in pairs.values() for x in v[3:]) for a in (1, 2, 3, 4)},
      "| median answer words", sorted(len(x['answer'].split()) for v in pairs.values() for x in v[3:])[sum(n) // 2 - 3 * len(pairs) // 2])
print("test questions by the pairs that ask them:", {k: f"{len(v)} ({len({grp[q] for q in v})} facts)" for k, v in G.items()})


def boot(a, b, S):
    facts = sorted({grp[q] for q in S}); by = {f: [q for q in S if grp[q] == f] for f in facts}
    f = lambda fs: (lambda s: sum(a[q] - b[q] for q in s) / len(s))([q for x in fs for q in by[x]])
    rng = random.Random(0); ds = sorted(f(rng.choices(facts, k=len(facts))) for _ in range(5000))
    return f"{f(facts):+.3f} [{ds[125]:+.3f}, {ds[4874]:+.3f}]"


E = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f'{O}/eval/*.json')}
rows = lambda r, c: {x['qid']: x for x in E[r]['rows'] if x['cond'] == c}
print(f"\n{'run':18} contains   em | " + " | ".join(G) + " | control (ep 20): contains, mean logp")
order = ['none', 'ceiling'] + [f'{l}_q{k}_ep{e}' for l in ('ce', 'kd', 'ce_text') for k in (3, 10, 20) for e in (5, 10, 20)]
for r in order:
    c = r if r in ('none', 'ceiling') else 'oracle'; X = rows(r, c); assert len(X) == 299
    s = lambda S, k='contains': sum(X[q][k] for q in S)
    ctl = ''
    if 'ctrl_oracle' in E[r]['summary']:
        Y = rows(r, 'ctrl_oracle'); ctl = f" | {sum(y['contains'] for y in Y.values()) / len(Y):.3f} {sum(y['logp'] for y in Y.values()) / len(Y):.1f}"
    print(f"{r:18} {s(qs) / 299:.3f} {s(qs, 'em') / 299:.3f} | " + " | ".join(f"{s(v):3}/{len(v)}" for v in G.values()) + ctl)
C = lambda r: {q: x['contains'] for q, x in rows(r, 'oracle').items()}
print()
for a, b in (('ce_q10_ep20', 'ce_q3_ep20'), ('ce_q20_ep20', 'ce_q3_ep20'), ('kd_q20_ep20', 'ce_q20_ep20'), ('ce_text_q20_ep20', 'ce_q20_ep20'),
             ('kd_q3_ep20', 'ce_q3_ep20'), ('ce_text_q3_ep20', 'ce_q3_ep20'), ('ce_text_q10_ep20', 'ce_q10_ep20')):
    print(f"{a} - {b}: all {boot(C(a), C(b), qs)} | first 3 {boot(C(a), C(b), G['first 3'])} | 4-20 {boot(C(a), C(b), G['4-10'] + G['11-20'])} | none {boot(C(a), C(b), G['none'])}")
med = lambda v: sorted(v)[len(v) // 2]
for r in ('ce_q3_ep20', 'ce_q20_ep20', 'kd_q20_ep20', 'ce_text_q20_ep20'):
    X = rows(r, 'oracle'); print(r, 'median logp', {k: round(med([X[q]['logp'] for q in S]), 2) for k, S in (('first 3', G['first 3']), ('4-20', G['4-10'] + G['11-20']), ('none', G['none']))})
X = rows('ce_text_q20_ep20', 'oracle')
print("ce_text_q20_ep20, right on 'none':", [(Q[q]['answer'][0], X[q]['text'][:60]) for q in G['none'] if X[q]['contains']])


def head(t):
    t = t.strip().lstrip(':').strip()
    return re.split(r'(?<=\D)\.(?=\s|$)|\.\s|\n', t)[0]


STOP = set('the a an in of and to is was he she it they his her their at on for by as with this that which who what when where how there these those its from also however according'.split())
content = lambda s: [w for w in re.findall(r"[A-Z][\w'’\-]+|\d[\d,.:]*\d|\d", s) if w.lower() not in STOP]
print("answers that start with ':' or '**':", {r: sum(x['text'].lstrip().startswith((':', '*')) for x in rows(r, 'oracle').values()) for r in ('ce_q20_ep20', 'kd_q20_ep20', 'ce_text_q20_ep20')})
print(f"\n{'run':18} 2+ trained answers | continue after 1st sentence | names/numbers there, not in passage/question | right only after 1st sentence (candidates)")
for r in ('ce_q3_ep20', 'ce_q20_ep20', 'kd_q20_ep20', 'ce_text_q20_ep20', 'ceiling', 'none'):
    c = r if r in ('none', 'ceiling') else 'oracle'; X = rows(r, c); two = cont = w = u = late = 0
    for q, x in X.items():
        t = x['text'].strip(); h = head(t); rest = t[t.find(h) + len(h):] if h else t
        two += sum(has(y['answer'], t) for y in pairs[Q[q]['oracle']]) >= 2
        cont += len(rest.strip(' .')) > 3
        src = norm(P[Q[q]['oracle']]['passage'] + ' ' + Q[q]['question']); ws = content(rest)
        w += len(ws); u += sum(1 for v in ws if norm(v) and f" {norm(v)} " not in f" {src} ")
        late += x['contains'] and not any(has(a, h) for a in Q[q]['answer'])
    print(f"{r:18} {two:4} | {cont:3}/299 | {u}/{w} ({u / max(1, w):.0%}) | {late}")
print()
for f in sorted(glob.glob(f'{O}/train/*.json')):
    t = json.load(open(f)); print(f"{os.path.basename(f)[:-5]:12} {t['seconds']:6.0f} s  loss first {t['loss_first_step']:.3f} last {t['loss_last_step']:.4f} "
                                  f"answer CE last {t['answer_ce_last_step']:.4f}  peak {t['gpu_peak_gb']:.1f} GB")
secs = 0
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    m = re.search(r'rc=(\d+) after (\d+) s', open(f).read()); secs += int(m.group(2)); print(os.path.basename(f), 'rc', m.group(1), m.group(2), 's')
print(f"GPU-hours (1 GPU per job): {secs / 3600:.2f}")
