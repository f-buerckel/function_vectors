"""wiki2026 in PRAG's format, step 1 (questions and retrieval; no model).
Questions: the test phrasing of each of the 100 facts in filtered_v2.json (70 'trained' + 30 'held_out' there; the split
does not matter here, every question gets its own passages as in PRAG). Answers: the fact's answer and aliases.
Passages: the 215 passages of prag_augmented.json (the documents split at section and length boundaries, experiment 16).
Retrieval: BM25 (k1 1.2, b 0.75, Elasticsearch's defaults, as PRAG retrieves with Elasticsearch) over all 215 passages
of all 10 documents, top 3 per question. Also records whether the fact's evidence sentence is in a retrieved passage.
Usage: python prepare_wiki2026.py <wiki2026 dir> <out.json>"""
import json, math, re, sys, unicodedata, collections

D, out = sys.argv[1], sys.argv[2]


def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


passages = [(a['doc_id'], p['pid'], p['text']) for a in json.load(open(f'{D}/prag_augmented.json')) for p in a['passages']]
docs = [norm(t).split() for _, _, t in passages]
N, avg = len(docs), sum(map(len, docs)) / len(docs)
df = collections.Counter(w for d in docs for w in set(d))
tf = [collections.Counter(d) for d in docs]


def bm25(query, k1=1.2, b=0.75):
    q = norm(query).split()
    scores = []
    for i, d in enumerate(docs):
        s = 0.0
        for w in q:
            if w in tf[i]:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[i][w] * (k1 + 1) / (tf[i][w] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return sorted(range(N), key=lambda i: -scores[i])[:3]


rows, hits = [], collections.Counter()
for q in json.load(open(f'{D}/filtered_v2.json')):
    for f in q['facts']:
        top = bm25(f['test'])
        ev = norm(f['evidence'])[:60]
        found = [ev in norm(passages[i][2]) for i in top]
        same_doc = [passages[i][0] == q['doc_id'] for i in top]
        hits['evidence in top 3'] += any(found); hits['evidence at rank 1'] += found[0]
        hits['all 3 from the right document'] += all(same_doc)
        rows.append({'question': f['test'], 'answer': [f['answer']] + f.get('aliases', []), 'fact_id': f['fact_id'],
                     'doc_id': q['doc_id'], 'split_in_filtered_v2': f['split'],
                     'passages': [passages[i][2] for i in top], 'passage_ids': [f'{passages[i][0]}_{passages[i][1]}' for i in top],
                     'evidence_retrieved': found})
json.dump(rows, open(out, 'w'), indent=1, ensure_ascii=False)
print(f"{len(rows)} questions, {N} passages, {len({p for r in rows for p in r['passage_ids']})} distinct passages retrieved")
print({k: f"{v}/{len(rows)}" for k, v in hits.items()})
