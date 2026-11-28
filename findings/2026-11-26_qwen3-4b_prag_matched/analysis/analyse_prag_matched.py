"""
Tables for experiment 17 (vectors and LoRAs on the generated PRAG question-answer pairs, on equal terms), together with
the comparable runs of experiments 15 and 16.

Held-out facts are split by whether the generated pairs cover them:
- 'evidence passage': a pair generated from the passage that contains the fact's evidence sentence has a matching
  answer (the fact is very likely among the training pairs);
- 'other passage': only pairs from other passages have a matching answer (maybe the same fact, maybe not);
- 'none': no generated pair of the document has a matching answer (truly held out).
Matching answer: the pair's answer contains the fact's answer or an alias, or the reverse with a pair answer of at least
4 characters (normalised as in src/filter_wiki2026_questions.py).

Usage (from the function_vectors root):
python findings/2026-11-26_qwen3-4b_prag_matched/analysis/analyse_prag_matched.py findings/2026-11-26_qwen3-4b_prag_matched/outputs
"""
import json, os, random, re, sys, unicodedata

import pandas as pd

out_dir = sys.argv[1]
EXP15 = 'findings/2026-11-20_qwen3-4b_wiki2026_coverage/outputs'
EXP16 = 'findings/2026-11-23_qwen3-4b_prag_baseline/outputs'
DATA = 'dataset_files/knowledge/wiki2026'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None); pd.set_option('display.max_colwidth', 100)


def normalise(s):  # as in src/filter_wiki2026_questions.py
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def contains(text, answers):
    return any(f" {normalise(a)} " in f" {normalise(text)} " for a in answers if normalise(a))


def interval(rows):
    """95% bootstrap interval of the accuracy, resampling facts (phrasings of one fact aren't independent)."""
    groups = [g.modified_right.tolist() for _, g in rows.groupby('item_id')]
    rng, means = random.Random(0), []
    for _ in range(2000):
        s = [x for _ in groups for x in rng.choice(groups)]
        means.append(sum(s) / len(s))
    means.sort()
    return f"{means[50]:.2f}-{means[1949]:.2f}"


# Coverage of the subagent-written facts by the generated pairs
aug = {a['doc_id']: a for a in json.load(open(f'{DATA}/prag_augmented.json'))}
filt = json.load(open(f'{DATA}/filtered_v2.json'))
cov_rows = []
for q in filt:
    passages = aug[q['doc_id']]['passages']
    for f in q['facts']:
        ans = [f['answer']] + f.get('aliases', [])
        match = lambda x: contains(x['answer'], ans) or (len(normalise(x['answer'])) >= 4 and contains(' '.join(ans), [x['answer']]))
        evidence = [p for p in passages if normalise(f['evidence'])[:60] in normalise(p['text'])]
        in_evidence = any(match(x) for p in evidence for x in p['qa'])
        anywhere = any(match(x) for p in passages for x in p['qa'])
        cov_rows.append({'item_id': f['fact_id'], 'split': f['split'], 'evidence_found': bool(evidence),
                         'coverage': 'evidence passage' if in_evidence else ('other passage' if anywhere else 'none')})
cov = pd.DataFrame(cov_rows)
print("Facts by coverage through the generated pairs (facts)")
print(cov.groupby(['split', 'coverage']).size().unstack(fill_value=0).to_string())
print(f"Evidence sentence found in a passage: {cov.evidence_found.sum()}/{len(cov)}")
coverage = cov.set_index('item_id').coverage

runs = {}
for r in ['qa_layers8_all', 'qa_doc_layers8_all']:
    runs[f'exp15 {r}'] = pd.read_csv(f'{EXP15}/{r}/results.csv')
for r in ['lora_prag', 'lora_qdoc_c1']:
    df = pd.read_csv(f'{EXP16}/{r}/results.csv')
    runs[f'exp16 {r}'] = df[df.format == 'qa']
summaries = {}
for r in sorted(os.listdir(out_dir)):
    if os.path.exists(f'{out_dir}/{r}/results.csv'):
        df = pd.read_csv(f'{out_dir}/{r}/results.csv')
        runs[r] = df[df.format == 'qa'] if 'format' in df else df
        summaries[r] = json.load(open(f'{out_dir}/{r}/summary.json'))
        if 'format' in df and (df.format == 'chat').any():
            runs[f'{r} chat'] = df[df.format == 'chat']

titles = {json.loads(l)['doc_id']: json.loads(l)['title'] for l in open(f'{DATA}/documents.jsonl')}


def bleeds(r):
    """General answer mentions a title word (>3 letters, no digits, not in the question) of the active document."""
    words = {w for w in normalise(titles[r.doc_id]).split() if len(w) > 3 and not w.isdigit()} - set(normalise(r.question).split())
    return bool(words & set(normalise(str(r.modified)).split()))


rows = []
for name, df in runs.items():
    own = df[df.split == 'own']
    test, held, hop = [own[own.kind == k] for k in ('test', 'held_out_fact', 'two_hop')]
    held = held.assign(coverage=held.item_id.map(coverage))
    test = test.assign(coverage=test.item_id.map(coverage))
    t_cov = test.groupby('coverage').modified_right.agg(['sum', 'count'])
    tc = lambda k: f"{int(t_cov.loc[k, 'sum'])}/{int(t_cov.loc[k, 'count'])}" if k in t_cov.index else '-'
    other, gen = df[df.split == 'held_out_doc'], df[df.split == 'general']
    by_cov = held.groupby('coverage').modified_right.agg(['sum', 'count'])
    c = lambda k: f"{int(by_cov.loc[k, 'sum'])}/{int(by_cov.loc[k, 'count'])}" if k in by_cov.index else '-'
    rows.append({'run': name, 'train': round(df[df.split == 'train'].modified_right.mean(), 3),
                 'test': f"{test.modified_right.sum()}/{len(test)}", 'test_95%': interval(test),
                 'test_ev': tc('evidence passage'), 'test_other': tc('other passage'), 'test_none': tc('none'),
                 'held_out': f"{held.modified_right.sum()}/{len(held)}", 'held_95%': interval(held),
                 'held_ev': c('evidence passage'), 'held_other': c('other passage'), 'held_none': c('none'),
                 'two_hop': f"{hop.modified_right.sum()}/{len(hop)}", 'leak': round(other.gives_own_answer.mean(), 3),
                 'general': round(gen.modified_right.mean(), 3), 'general_unchanged': round(gen.unchanged.mean(), 3),
                 'general_bleed': f"{gen.apply(bleeds, axis=1).sum()}/{len(gen)}"})
print("\nMain table (qa format unless marked chat; test_* / held_*: test and held-out phrasings by coverage)")
print(pd.DataFrame(rows).to_string(index=False))
print("\nNumbers per document and training length")
for r, s in summaries.items():
    print(r, s['numbers_per_document'], {k: s[k] for k in ('mean_steps', 'final_own_loss_max') if k in s},
          s.get('n_examples_per_document', ''))

for name in runs:
    if name.startswith('exp15'):
        continue
    own = runs[name][runs[name].split == 'own']
    right = own[(own.kind == 'held_out_fact') & own.modified_right]
    print(f"\nHeld-out phrasings answered right, {name}: {len(right)} phrasings of {right.item_id.nunique()} facts")
    print(right.assign(coverage=right.item_id.map(coverage), modified=right.modified.str[:90])
          [['item_id', 'coverage', 'answers', 'modified']].to_string(index=False))

print("\nScoring check: right answers that stay right if only the first 12 words count")
for name, df in runs.items():
    own = df[df.split == 'own']
    out = []
    for kind in ['test', 'held_out_fact']:
        s = own[own.kind == kind]
        strict = s.apply(lambda r: contains(' '.join(str(r.modified).split()[:12]), r.answers.split('|')), axis=1)
        out.append(f"{kind} {s.modified_right.sum()} -> {strict.sum()} of {len(s)}")
        if kind == 'held_out_fact':
            by = strict.groupby(s.item_id.map(coverage)).sum().to_dict()
            out.append('held-out strict by coverage ' + ', '.join(f"{k}: {v}" for k, v in by.items()))
    print(name, '; '.join(out))

print("\nGeneral answers (first 3 that changed)")
for name in runs:
    g = runs[name][(runs[name].split == 'general') & ~runs[name].unchanged].head(3)
    if len(g):
        print(f"--- {name}")
        print(g.assign(modified=g.modified.str[:90], unmodified=g.unmodified.str[:40])[['question', 'unmodified', 'modified']].to_string(index=False))
