"""Experiment 33: every number of the README.
Usage (repo root): python findings/2026-12-30_qwen3-4b_doc_to_lora/analysis/tables.py findings/2026-12-30_qwen3-4b_doc_to_lora/outputs
G, L1, CG (Qwen3-8B, mean of three seeds), test sets and training pairs from experiment 30's folder. Groups as there; 64
tokens (main) and 20 for Doc-to-LoRA, 40 and 20 for the others. 95% bootstrap over facts (5,000 resamples, seed 0)."""
import json, re, string, sys, random, os, glob, statistics as st
O = sys.argv[1]; B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(O))), "2026-12-19_qwen3-8b_size_matched_lora_seeds/outputs")


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


rd = lambda p: json.load(open(p)); has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
tr = rd(f'{B}/data/train_q10.json'); Q = {s: {q['qid']: q for q in rd(f'{B}/data/{s}.json')['questions']} for s in ('wiki2026', 'heldout', 'unasked')}
asked = {q for q, x in Q['wiki2026'].items() if any(has(a, p['answer']) for p in tr[x['oracle']]['qa'] for a in x['answer'])}
D = rd(f'{O}/eval/d2l.json'); X = {}
for r in D['rows']: X.setdefault(r['arm'], {})[(r['set'], r['qid'])] = r
K = [(s, q) for s in Q for q in Q[s]]
G = {'asked': [k for k in K if k[1] in asked], 'not asked': [k for k in K if k[0] == 'wiki2026' and k[1] not in asked], 'held-out': [k for k in K if k[0] == 'heldout'],
     'never-asked': [k for k in K if k[0] == 'unasked']}
G['pooled'] = G['not asked'] + G['held-out'] + G['never-asked']
gen = [k for k in X['d2l'] if k[0] == 'general']


def seeds(a, c):
    out = {}
    for s in Q:
        fs = [next(p for p in (f'{B}/base/{a}_s{k}_{s}.json', f'{B}/eval/{a}_s{k}_{s}.json') if os.path.exists(p)) for k in range(3)]
        rs = [{x['qid']: x[c] for x in rd(f)['rows'] if x['cond'] == 'oracle'} for f in fs]
        out.update({(s, q): st.mean(r[q] for r in rs) for q in Q[s]})
    return out


print('== questions per group:', {g: len(v) for g, v in G.items()}, '; general', len(gen), 'of', len([k for k in X['closed'] if k[0] == 'general']))
for c, lab in (('contains64', '64 tokens (main)'), ('contains', '20 tokens')):
    print(f'\n== share right, {lab}'); print(f"{'arm':12}" + ''.join(f'{g:>13}' for g in G) + f"{'general':>13}")
    for a in ('closed', 'raw', 'd2l', 'd2l_ctrl'):
        print(f'{a:12}' + ''.join(f'{st.mean(X[a][k][c] for k in v):13.3f}' for v in G.values()) + (f'{st.mean(X[a][k][c] for k in gen):13.3f}' if a in ('closed', 'd2l') else f"{'—':>13}"))
print('\n== G, L1, CG on the same questions (Qwen3-8B, seed means)')
S = {(a, c): seeds(a, c) for a in ('G', 'L1', 'CG') for c in ('contains40', 'contains')}
for (a, c), m in S.items(): print(f"  {a} {'40' if c == 'contains40' else '20'} tokens: " + ', '.join(f'{g} {st.mean(m[k] for k in v):.3f}' for g, v in G.items()))


def boot(ks, x, y, n=5000):
    by = {}
    for k in ks: by.setdefault(Q[k[0]][k[1]]['group'], []).append(x[k] - y[k])
    v = [(sum(z), len(z)) for z in by.values()]; rnd = random.Random(0); xs = []
    for _ in range(n):
        z = [rnd.choice(v) for _ in v]; xs.append(sum(i for i, _ in z) / sum(j for _, j in z))
    xs.sort(); return f"{sum(i for i, _ in v) / len(ks):+.3f} [{xs[int(.025 * n)]:+.3f}, {xs[int(.975 * n)]:+.3f}]"


print('\n== paired differences')
sc = lambda a, c: {k: r[c] for k, r in X[a].items()}
for g in ('asked', 'pooled'):
    for c in ('contains64', 'contains'):
        t = c[8:] or '20'; print(f'  {g}, Doc-to-LoRA {t} tokens - passage in prompt {boot(G[g], sc("d2l", c), sc("raw", c))}, - another document {boot(G[g], sc("d2l", c), sc("d2l_ctrl", c))}')
        o = 'contains40' if c == 'contains64' else 'contains'
        print(f'     - {" ".join(f"{a} ({o[8:] or 20} tokens) {boot(G[g], sc("d2l", c), S[a, o])};" for a in ("G", "L1", "CG"))}')
REF = re.compile(r"provided (information|text|context|passage)|does not (mention|contain|provide|specify)|cannot (be|answer)|no (credible|verified|historical|evidence|official|record|information)|there is no|as of now|did not occur|inaccura", re.I)
print('\n== wrong answers that sound like refusals (phrases such as "does not mention", "no credible"), 64 tokens')
for a in ('closed', 'raw', 'd2l', 'd2l_ctrl'):
    w = [X[a][k] for k in K if not X[a][k]['contains64']]; print(f"  {a}: {sum(bool(REF.search(r['text'])) for r in w)} of {len(w)} wrong ({len(K)} questions)")
w = [k for k in K if X['d2l'][k]['contains64'] and not X['raw'][k]['contains64']]
print(f"  right with Doc-to-LoRA, wrong with the passage in the prompt: {len(w)}, of which the prompt answer sounds like a refusal: {sum(bool(REF.search(X['raw'][k]['text'])) for k in w)}")
print(f"\n== LoRA size: rank 8 on down_proj (9,728 -> 2,560) in 36 layers = {(9728 + 2560) * 8 * 36:,} numbers per passage; G on 8B 294,948; ratio {(9728 + 2560) * 8 * 36 / 294948:.1f}")
for f in sorted(glob.glob(f'{O}/logs/*.out')):
    x = open(f).read(); m = re.search(r'rc=(\d+) after (\d+) s', x); print(' ', os.path.basename(f), re.search(r'^[0-9a-f]{40}$', x, re.M).group()[:7], f'rc={m[1]} {m[2]} s' if m else 'stopped at its time limit')
