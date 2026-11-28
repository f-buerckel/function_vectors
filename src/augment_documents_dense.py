"""
Dense question-answer pairs for the wiki2026 documents (experiment 18): more questions per passage than PRAG's three, and
every question in three wordings.

Starts from the passages of prag_augmented.json (experiment 16), so passages, ids and rewrites stay the same. For every
passage the model (Qwen3-4B, chat template, thinking off, greedy) writes
- for every sentence one question-answer pair, or two if the sentence states two distinct facts (QA_PROMPT), and
- for every question two rewordings that ask for the same answer (REWORD_PROMPT).
A passage whose output can't be parsed is retried with sampling (temperature 0.7, top-k 50), at most --retries times.

Held-out facts stay held out: every pair (with its rewordings) whose answer matches the answer or an alias of a
held-out fact of filtered_v2.json is removed, with the same answer match as the coverage measure of experiment 17
(the pair's answer contains the fact's answer or an alias, or the reverse with a pair answer of at least 4 characters).
Removed pairs are kept under 'removed_qa' of their passage. This can't remove a pair that asks about a held-out fact
with a differently worded answer.

Usage (from src/): python augment_documents_dense.py [--max_docs 1 --out dense_test.json]
Writes ../dataset_files/knowledge/wiki2026/dense_augmented.json in the format of prag_augmented.json; each pair in
'qa' has the extra keys 'base' (id of the original question within the passage) and 'variant' (0 original, 1-2
rewordings), so make_train_items('prag', ...) uses all wordings as training items.
"""
import argparse, json, re

from augment_documents_prag import chat
from filter_wiki2026_questions import normalise
from utils.model_utils import load_gpt_model_and_tokenizer, set_seed

import torch

QA_PROMPT = """The following passage is from the Wikipedia article "{title}". Its sentences are numbered.

{sentences}

For every sentence, write one question about a fact it states; if the sentence states two distinct facts, write one question for each (at most two per sentence). Skip a sentence only if it states no fact at all.

Each question must be self-contained: it is read without the passage, so it must name the subject of the article explicitly, for example "In the {title}, …", never "the passage", "the article" or "this event". Each answer must be short (a name, place, number, date or a few words) and copied from the sentence.

Output only a JSON list of objects with the keys "sentence" (its number), "question" and "answer"."""

REWORD_PROMPT = """Rewrite the following question in two different ways. Each rewritten question must ask for exactly the same answer, keep the names needed to understand it, and be understandable on its own. Change the wording and sentence structure, not the meaning.

Question: {question}
Answer: {answer}

Output only a JSON list of two strings."""

SENTENCE_SPLIT = r'(?<=[.!?])\s+(?=[A-Z0-9"“(])'  # as in augment_documents_prag.split_passages


def json_list(text):
    try:
        start, end = text.index('['), text.rindex(']') + 1
        items = json.loads(text[start:end])
    except ValueError:
        return None
    return items if isinstance(items, list) else None


def parse_qa(text, n_sentences):
    items = json_list(text)
    if items is None:
        return None
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q, a = str(it.get('question', '')).strip(), str(it.get('answer', '')).strip()
        try:
            s = int(it.get('sentence'))
        except (TypeError, ValueError):
            s = None
        if q and a:
            out.append({'question': q, 'answer': a, 'sentence': s if s is not None and 1 <= s <= n_sentences else None})
    return out or None


def parse_rewordings(text):
    items = json_list(text)
    if items is None:
        return None
    items = [str(x).strip() for x in items if isinstance(x, str) and str(x).strip()]
    return items[:2] if len(items) >= 2 else None


def contains(text, answers):
    return any(f" {normalise(a)} " in f" {normalise(text)} " for a in answers if normalise(a))


def matches(pair_answer, answers):
    """The answer match of the experiment-17 coverage measure."""
    return contains(pair_answer, answers) or (len(normalise(pair_answer)) >= 4 and contains(' '.join(answers), [pair_answer]))


def generate(model, tokenizer, prompts, parse, args):
    """[parsed or None] per prompt; greedy first, then up to --retries sampled attempts for the failures."""
    results, todo = [None] * len(prompts), list(range(len(prompts)))
    for attempt in range(args.retries + 1):
        texts = chat(model, tokenizer, [prompts[i] for i in todo], args.max_new_tokens, args.batch_size, sample=attempt > 0)
        for i, t in zip(todo, texts):
            results[i] = parse(i, t)
        todo = [i for i in todo if results[i] is None]
        print(f"attempt {attempt + 1}: {len(todo)} without valid output", flush=True)
        if not todo:
            break
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-4B')
    parser.add_argument('--data_dir', type=str, default='../dataset_files/knowledge/wiki2026')
    parser.add_argument('--passages', type=str, default='prag_augmented.json')
    parser.add_argument('--questions', type=str, default='filtered_v2.json', help='held-out facts to remove')
    parser.add_argument('--out', type=str, default='dense_augmented.json')
    parser.add_argument('--max_new_tokens', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--max_docs', type=int, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model, tokenizer, _ = load_gpt_model_and_tokenizer(args.model_name, device=args.device)
    set_seed(args.seed)
    source = json.load(open(f'{args.data_dir}/{args.passages}'))[:args.max_docs]
    held_out = {q['doc_id']: [[f['answer']] + f.get('aliases', []) for f in q['facts'] if f['split'] == 'held_out']
                for q in json.load(open(f'{args.data_dir}/{args.questions}'))}

    records = [{'doc_id': r['doc_id'], 'title': r['title'],
                'passages': [{k: p[k] for k in ('pid', 'section', 'text', 'rewrite')} for p in r['passages']]}
               for r in source]
    flat = [(r, p) for r in records for p in r['passages']]
    for _, p in flat:
        p['sentences'] = [s for s in re.split(SENTENCE_SPLIT, p['text']) if s.strip()]
    print(f"{len(records)} documents, {len(flat)} passages, {sum(len(p['sentences']) for _, p in flat)} sentences",
          flush=True)

    print("Questions", flush=True)
    prompts = [QA_PROMPT.format(title=r['title'], sentences='\n'.join(f"{k + 1}. {s}" for k, s in enumerate(p['sentences'])))
               for r, p in flat]
    qa = generate(model, tokenizer, prompts, lambda i, t: parse_qa(t, len(flat[i][1]['sentences'])), args)
    bases = [(p, k, a) for (_, p), pairs in zip(flat, qa) for k, a in enumerate(pairs or [])]
    print(f"{len(bases)} questions; {sum(x is None for x in qa)} passages without questions", flush=True)

    print("Rewordings", flush=True)
    rewordings = generate(model, tokenizer, [REWORD_PROMPT.format(question=a['question'], answer=a['answer'])
                                             for _, _, a in bases], lambda i, t: parse_rewordings(t), args)

    for _, p in flat:
        p['qa'], p['removed_qa'] = [], []
    removed = 0
    for (p, k, a), rw in zip(bases, rewordings):
        doc_id = next(r['doc_id'] for r in records if p in r['passages'])
        wordings = [a['question']] + (rw or [])
        pairs = [{'question': w, 'answer': a['answer'], 'sentence': a['sentence'], 'base': k, 'variant': v}
                 for v, w in enumerate(wordings)]
        hit = any(matches(a['answer'], ans) for ans in held_out.get(doc_id, []))
        p['removed_qa' if hit else 'qa'].extend(pairs)
        removed += hit

    json.dump(records, open(f'{args.data_dir}/{args.out}', 'w'), indent=1, ensure_ascii=False)
    n = sum(len(p['qa']) for _, p in flat)
    print(f"{len(bases)} questions, {sum(r is None for r in rewordings)} without rewordings; "
          f"{removed} removed as held-out answers; {n} training pairs (all wordings) in {args.out}")
    for r in records:
        print(r['doc_id'], sum(len(p['qa']) for p in r['passages']), 'pairs', flush=True)
