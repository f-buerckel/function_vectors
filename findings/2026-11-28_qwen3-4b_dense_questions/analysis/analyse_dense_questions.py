"""Experiment 18: accuracy of the runs on the dense generated pairs, and test accuracy by coverage of the trained facts.
Usage (repo root): python findings/2026-11-28_qwen3-4b_dense_questions/analysis/analyse_dense_questions.py findings/2026-11-28_qwen3-4b_dense_questions/outputs
The vector run scored only the original wording of each training pair (--eval_train_original_only), the LoRA runs
all three wordings; training accuracy is therefore also given on the original wordings alone."""
import json, re, sys, unicodedata
import pandas as pd

out = sys.argv[1]
DATA = 'dataset_files/knowledge/wiki2026'
RUNS = ['vec_dense_layers8_all', 'lora_dense_small_lr3e-4_c1', 'lora_dense_small_lr1e-3_c1']
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 110)


def normalise(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def contains(text, answers):
    return any(f" {normalise(a)} " in f" {normalise(text)} " for a in answers if normalise(a))


aug = {a['doc_id']: a for a in json.load(open(f'{DATA}/dense_augmented.json'))}
filt = json.load(open(f'{DATA}/filtered_v2.json'))
original = {f"{a['doc_id']}_{p['pid']}_qa{j}" for a in aug.values() for p in a['passages']
            for j, x in enumerate(p['qa']) if x.get('variant', 0) == 0}
print('training pairs:', sum(len(p['qa']) for a in aug.values() for p in a['passages']), 'original wordings:', len(original))
cov, fact_pairs = [], {}
for q in filt:
    passages = aug[q['doc_id']]['passages']
    for f in q['facts']:
        ans = [f['answer']] + f.get('aliases', [])
        match = lambda x: contains(x['answer'], ans) or (len(normalise(x['answer'])) >= 4 and contains(' '.join(ans), [x['answer']]))
        evidence = [p for p in passages if normalise(f['evidence'])[:60] in normalise(p['text'])]
        ev_pairs = [f"{q['doc_id']}_{p['pid']}_qa{j}" for p in evidence for j, x in enumerate(p['qa']) if match(x)]
        any_pairs = [f"{q['doc_id']}_{p['pid']}_qa{j}" for p in passages for j, x in enumerate(p['qa']) if match(x)]
        fact_pairs[f['fact_id']] = ev_pairs or any_pairs
        cov.append({'item_id': f['fact_id'], 'split': f['split'],
                    'coverage': 'evidence passage' if ev_pairs else ('other passage' if any_pairs else 'none'),
                    'n_pairs': len(any_pairs)})
cov = pd.DataFrame(cov).set_index('item_id')
print("Facts by coverage through the dense pairs")
print(cov.groupby(['split', 'coverage']).size().unstack(fill_value=0).to_string())
print("Matching pairs per covered trained fact (median):",
      cov[(cov.split == 'trained') & (cov.coverage != 'none')].n_pairs.median())

for run in RUNS:
    df = pd.read_csv(f'{out}/{run}/results.csv')
    own = df[df.split == 'own']
    train = df[df.split == 'train'].set_index('item_id')
    test = own[own.kind == 'test'].assign(coverage=lambda d: d.item_id.map(cov.coverage))
    print(f"\n== {run}")
    gen, leak = df[df.split == 'general'], df[df.split == 'held_out_doc']
    print(f"general right {gen.modified_right.mean():.3f}, unchanged {gen.unchanged.mean():.3f}; "
          f"other documents' questions answered with an own answer {leak.gives_own_answer.mean():.3f}")
    print("train right (all scored wordings):", f"{train.modified_right.mean():.3f} of {len(train)}",
          "| original wordings only:", f"{train[train.index.isin(original)].modified_right.mean():.3f}", "| test:", test.modified_right.sum(), "/", len(test),
          "| held-out:", own[own.kind == 'held_out_fact'].modified_right.sum(), "/", (own.kind == 'held_out_fact').sum(),
          "| two-hop:", own[own.kind == 'two_hop'].modified_right.sum(), "/", (own.kind == 'two_hop').sum())
    print("test by coverage (right / phrasings):",
          test.groupby('coverage').modified_right.agg(['sum', 'count']).to_dict('index'))
    # covered trained facts: are the fact's own training pairs answered, and is the test phrasing?
    rows = []
    for _, r in test[test.coverage == 'evidence passage'].iterrows():
        ids = [i for i in fact_pairs[r.item_id] if i in train.index and i in original]
        rows.append({'fact': r.item_id, 'pairs_right': train.loc[ids].modified_right.mean() if ids else float('nan'),
                     'test_right': r.modified_right})
    rows = pd.DataFrame(rows)
    print(f"evidence-covered trained facts: their training pairs (original wording) right {rows.pairs_right.mean():.2f}, "
          f"test phrasing right {rows.test_right.sum()}/{len(rows)}; "
          f"facts with all pairs right but test wrong: {((rows.pairs_right == 1) & ~rows.test_right).sum()}")
