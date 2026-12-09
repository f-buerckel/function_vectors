"""Experiment 22: each model writes its own training data, with experiment 16's script (src/augment_documents_prag.py:
same passages, prompts, greedy decoding, retries with sampling, thinking off), imported unchanged. Only the model
loading differs: bfloat16 and device_map="auto" (32B does not fit on one 40 GB card; experiment 16 loaded Qwen3-4B in
float16 on one GPU). Writes the same format as prag_augmented.json.

Usage: python exp22_augment.py <HF model name> <out.json> [--batch_size 16]
       (run from anywhere; needs function_vectors/src and dataset_files/knowledge/wiki2026)"""
import argparse, json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import augment_documents_prag as A
from utils.model_utils import set_seed

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("out")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--max_new_tokens", type=int, default=512)   # as augment_documents_prag.py
p.add_argument("--max_words", type=int, default=120)
p.add_argument("--retries", type=int, default=5)
p.add_argument("--max_docs", type=int, default=None)
args = p.parse_args()
D = os.path.join(REPO, "dataset_files", "knowledge", "wiki2026")

torch.set_grad_enabled(False)
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto")
print(args.model, model.config.num_hidden_layers, "layers", sorted({str(q.device) for q in model.parameters()}), flush=True)
set_seed(42)
docs = {d['doc_id']: d for d in map(json.loads, open(f'{D}/documents.jsonl'))}
doc_ids = sorted(q['doc_id'] for q in json.load(open(f'{D}/filtered_v2.json')))[:args.max_docs]
records = [{'doc_id': d, 'title': docs[d]['title'],
            'passages': [{'pid': f'p{k:02d}', 'section': sec, 'text': text}
                         for k, (sec, text) in enumerate(A.split_passages(docs[d]['text'], args.max_words))]}
           for d in doc_ids]
flat = [(r, q) for r in records for q in r['passages']]
print(f"{len(records)} documents, {len(flat)} passages", flush=True)
print("Rewrites", flush=True)
for (r, q), text in zip(flat, A.chat(model, tokenizer, [A.REWRITE_PROMPT.format(title=r['title'], passage=q['text']) for r, q in flat],
                                     args.max_new_tokens, args.batch_size)):
    q['rewrite'] = text
print("Questions", flush=True)
todo = flat
for attempt in range(args.retries + 1):
    texts = A.chat(model, tokenizer, [A.QA_PROMPT.format(title=r['title'], passage=q['text']) for r, q in todo],
                   args.max_new_tokens, args.batch_size, sample=attempt > 0)
    for (r, q), text in zip(todo, texts):
        q['qa'], q['qa_attempts'] = A.parse_qa(text), attempt + 1
    todo = [(r, q) for r, q in todo if q['qa'] is None]
    print(f"attempt {attempt + 1}: {len(todo)} passages without valid questions", flush=True)
    if not todo: break
for r, q in todo: q['qa'] = []
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(records, open(args.out, 'w'), indent=1, ensure_ascii=False)
print(f"{sum(len(q['qa']) for _, q in flat)} question-answer pairs from {len(flat)} passages; {len(todo)} passages without questions")
