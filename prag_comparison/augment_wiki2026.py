"""wiki2026 in PRAG's format, step 2: PRAG's own augmentation (src/augment.py: get_rewrite, get_qa, fix_qa, its prompts
and sampling settings) with Qwen2.5-1.5B-Instruct for every retrieved passage. A passage retrieved for several
questions is augmented once and shared (PRAG augments per question; same prompts, fewer calls). As in augment.py, a
passage whose question-answer list can't be parsed is skipped and the next-ranked one is not available here, so the
question keeps fewer passages (counted in the output). Writes data_aug/wiki2026/qwen2.5-1.5b-instruct/total.json.
Usage: python augment_wiki2026.py <questions from prepare_wiki2026.py>"""
import json, os, sys, types
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
sys.modules["retrieve"] = types.ModuleType("retrieve")          # augment.py imports the Elasticsearch retriever,
sys.modules["retrieve.retriever"] = types.ModuleType("retrieve.retriever")  # which isn't needed here
sys.modules["retrieve.retriever"].bm25_retrieve = None
import torch, augment
from root_dir_path import ROOT_DIR
from utils import get_model

M = "qwen2.5-1.5b-instruct"
torch.manual_seed(42)
rows = json.load(open(sys.argv[1]))
model, tokenizer, _ = get_model(M)
gen = dict(max_new_tokens=512, return_dict_in_generate=True, temperature=0.7, top_k=50,   # as augment.main
           pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
cache, skipped = {}, 0
for n, r in enumerate(rows):
    r["augment"], kept = [], []
    for pid_text, psg in zip(r["passage_ids"], r["passages"]):
        if pid_text not in cache:
            rew = augment.get_rewrite(psg, M, model, tokenizer, gen)
            qa = augment.get_qa(psg, M, model, tokenizer, gen)
            cache[pid_text] = (rew, qa if augment.fix_qa(qa)[0] else None)
        rew, qa = cache[pid_text]
        if qa is None:
            skipped += 1; continue
        r["augment"].append({"pid": len(kept), "passage": psg, f"{M}_rewrite": rew, f"{M}_qa": qa, "passage_id": pid_text})
        kept.append(psg)
    r["passages"] = kept
    print(n, len(cache), "passages augmented", flush=True)
out = os.path.join(ROOT_DIR, "data_aug", "wiki2026", M)
os.makedirs(out, exist_ok=True)
json.dump(rows, open(os.path.join(out, "total.json"), "w"), indent=4, ensure_ascii=False)
print(f"done: {len(rows)} questions, {len(cache)} distinct passages, {skipped} passage slots skipped (unparsable QA), "
      f"questions with <3 passages: {sum(len(r['passages']) < 3 for r in rows)}")
