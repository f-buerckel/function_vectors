"""Experiment 21: stricter scoring of the answers with the right passage's item, because `contains` also counts an
answer that appears after other text. "First segment" = the answer up to the first '.', ',' or line break (as PRAG's
evaluate). Per run: exact match (PRAG's em) and first segment containing the answer, for asked / not asked questions;
outputs that contain at least 2 of the passage's 3 trained answers; first segments that give a trained answer of the
passage which is not the right answer.
Usage (repo root): python findings/2026-12-01_qwen3-4b_prag_single_passage/analysis/strict.py findings/2026-12-01_qwen3-4b_prag_single_passage/outputs"""
import json, re, string, sys, glob, os
O = sys.argv[1]
d = json.load(open('dataset_files/knowledge/wiki2026/exp21_wiki2026.json')); P = d['passages']; M = 'qwen3-4b'


def norm(s):
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def first(t):
    t = t.strip()
    for s in ['.', '\n', ',']:
        e = t.find(s)
        if e != -1: t = t[:e].strip()
    return t


Q = {q['qid']: q for q in d['questions']}
asked = {i: int(any(f" {norm(a)} " in f" {norm(x['answer'])} " for x in P[q['oracle']][f'{M}_qa'] for a in q['answer'] if norm(a))) for i, q in Q.items()}
na = sum(asked.values()); nn = len(asked) - na
print(f"{'run':16} | exact match: asked({na}) not asked({nn}) | first segment has answer: asked, not asked | >= 2 trained answers in output (299) | "
      f"first segment has another trained answer: asked, not asked")
for f in sorted(glob.glob(f'{O}/eval/*.json')):
    rows = [x for x in json.load(open(f))['rows'] if x['cond'] in ('oracle', 'none')]
    hit = lambda x: int(any(f" {norm(a)} " in f" {norm(first(x['text']))} " for a in Q[x['qid']]['answer'] if norm(a)))
    tr = lambda x: [norm(y['answer']) for y in P[Q[x['qid']]['oracle']][f'{M}_qa']]
    other = lambda x: (not hit(x)) and any(f" {a} " in f" {norm(first(x['text']))} " for a in tr(x))
    A = [x for x in rows if asked[x['qid']]]; N = [x for x in rows if not asked[x['qid']]]
    print(f"{os.path.basename(f)[:-5]:16} | {int(sum(x['em'] for x in A)):4} {int(sum(x['em'] for x in N)):4} | {sum(map(hit, A)):4} {sum(map(hit, N)):4} | "
          f"{sum(sum((' ' + a + ' ') in (' ' + norm(x['text']) + ' ') for a in tr(x)) >= 2 for x in rows):4} | {sum(map(other, A)):4} {sum(map(other, N)):4}")
