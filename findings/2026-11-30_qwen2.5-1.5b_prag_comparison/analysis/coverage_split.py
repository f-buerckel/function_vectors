"""wiki2026: F1 without passages, split by whether a generated question-answer pair of the question's 3 passages has
a matching answer (answer contains the fact's answer or an alias, or the reverse for pair answers of >= 4 characters;
normalised as in src/filter_wiki2026_questions.py).
Usage (repo root): python findings/2026-11-30_qwen2.5-1.5b_prag_comparison/analysis/coverage_split.py \
    findings/2026-11-30_qwen2.5-1.5b_prag_comparison/outputs dataset_files/knowledge/wiki2026/prag_format_augmented.json"""
import json, re, sys, unicodedata
O, aug = sys.argv[1], sys.argv[2]
K = 'qwen2.5-1.5b-instruct'


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def contains(t, answers):
    return any(f" {norm(a)} " in f" {norm(t)} " for a in answers if norm(a))


d = json.load(open(aug))
cov = [any(contains(x['answer'], q['answer']) or (len(norm(x['answer'])) >= 4 and contains(' '.join(q['answer']), [x['answer']]))
           for a in q['augment'] for x in a[f'{K}_qa']) for q in d]
runs = {'unchanged model': f'{O}/control_output/wiki2026/none/total',
        "another question's LoRAs": f'{O}/control_output/wiki2026/shift/total',
        'PRAG LoRA, paper settings': f'{O}/prag_output/{K}/rank=2_alpha=32/wiki2026/lr=0.0003_epoch=2_direct/aug_model={K}/prag/total',
        'PRAG LoRA, tuned (seed 42)': f'{O}/prag_output/{K}/rank=2_alpha=32/wiki2026/lr=0.0001_epoch=2_direct/aug_model={K}/prag/total',
        'small LoRA, tuned (seed 42)': f'{O}/prag_output/{K}/rank=1_alpha=16/wiki2026/lr=0.001_epoch=1_direct/aug_model={K}/prag/total',
        'vectors': f'{O}/vectors_output/layers=18-20-22-23-24-25-26-27_lr=0.003_epoch=1/wiki2026/prag/total'}
for n, p in runs.items():
    f = [float(x['f1']) for x in json.load(open(p + '/predict.json'))]
    a = [x for x, c in zip(f, cov) if c]; b = [x for x, c in zip(f, cov) if not c]
    print(f"{n:28} covered ({len(a)}): {sum(a) / len(a):.3f}   not covered ({len(b)}): {sum(b) / len(b):.3f}")
