"""Experiment 20, wiki2026: PRAG's own augmentation (src/augment.py: get_rewrite, get_qa, its prompts and sampling
settings, as augment_wiki2026.py) with Qwen2.5-1.5B-Instruct for every passage a question uses that has none yet
(experiment 19 augmented the 131 passages retrieved for the test phrasings; those are kept).
Usage: python exp20_augment.py <exp20_wiki2026.json from exp20_prepare.py>   (rewrites the file in place)"""
import json, os, sys, types
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
sys.modules["retrieve"] = types.ModuleType("retrieve")
sys.modules["retrieve.retriever"] = types.ModuleType("retrieve.retriever")
sys.modules["retrieve.retriever"].bm25_retrieve = None
import torch, augment
from utils import get_model

M = "qwen2.5-1.5b-instruct"
torch.manual_seed(42)
d = json.load(open(sys.argv[1]))
used = sorted({k for r in d["questions"] for c in ("top3", "ctrl_top3") for k in r[c]} | {r[c] for r in d["questions"] for c in ("oracle", "ctrl_oracle")})
todo = [k for k in used if d["passages"][k][f"{M}_qa"] is None]
print(len(used), "used passages,", len(todo), "to augment", flush=True)
model, tokenizer, _ = get_model(M)
gen = dict(max_new_tokens=512, return_dict_in_generate=True, temperature=0.7, top_k=50,   # as augment.main
           pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
for n, k in enumerate(todo):
    p = d["passages"][k]
    p[f"{M}_rewrite"] = augment.get_rewrite(p["passage"], M, model, tokenizer, gen)
    qa = augment.get_qa(p["passage"], M, model, tokenizer, gen)
    assert augment.fix_qa(qa)[0], f"unparsable question-answer list for {k}"
    p[f"{M}_qa"] = qa
    print(n, k, [x["answer"] for x in qa], flush=True)
    json.dump(d, open(sys.argv[1] + ".tmp", "w"), indent=1, ensure_ascii=False)
os.replace(sys.argv[1] + ".tmp", sys.argv[1]) if todo else None
print("done:", sum(d["passages"][k][f"{M}_qa"] is not None for k in used), "of", len(used), "used passages augmented")
