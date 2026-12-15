"""Experiment 26b, step 0: are the facts stored in the text-only LoRA?

For every test fact (held-out, unasked, wiki2026; one fact = passage + answer, so wiki2026's 3 phrasings count once)
whose answer or an alias occurs in its passage (whole words, case ignored; the first occurrence), the model gets the
passage text up to that occurrence (trailing white space removed, no chat template, as in training) and generates 10
greedy tokens. Scores: `contains` (the found alias in the continuation, normalised as PRAG's F1, whole words) and the
log-probability of the alias's tokens after the prefix. Facts whose answer starts the passage are skipped.
--store none: the unchanged model; otherwise a folder with <key>/adapter_model.safetensors (exp26b_textlora.py).
Go bar of the brief: held-out `contains` of the text LoRA at least 0.30 above the unchanged model (printed at the end
by exp26b_steps.sh, not decided here).
Usage: python exp26b_storage.py --data_dir <exp26b data> --store <dir|none> --out <file.json>"""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import BaseDataset

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True); p.add_argument("--store", required=True)
p.add_argument("--sets", nargs="+", default=["heldout", "unasked", "wiki2026"])
p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--max_new", type=int, default=10)
p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
norm = BaseDataset.normalize_answer

facts, passages = [], {}
for s in args.sets:
    d = json.load(open(f"{args.data_dir}/{s}.json"))
    seen = set()
    for q in d["questions"]:
        k, text = q["oracle"], d["passages"][q["oracle"]]["passage"]
        passages[k] = text
        hits = [(m.start(), m.end(), a) for a in q["answer"] if a.strip()
                for m in [re.search(r"(?<!\w)" + re.escape(a.strip()) + r"(?!\w)", text, re.I)] if m]
        if not hits: continue
        st, en, a = min(hits)
        if (k, st) in seen or not text[:st].strip(): continue
        seen.add((k, st))
        facts.append({"set": s, "qid": q["qid"], "key": k, "alias": text[st:en], "start": st, "end": en})
print({s: sum(f["set"] == s for f in facts) for s in args.sets}, "facts with the answer in the passage", flush=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
dev = model.device


def run(m, f):
    text = passages[f["key"]]
    pre = tok(text[:f["start"]].rstrip(), add_special_tokens=False).input_ids
    full = tok(text[:f["end"]], add_special_tokens=False).input_ids
    n = next((i for i, (x, y) in enumerate(zip(pre, full)) if x != y), len(pre))
    assert 1 <= n < len(full), (f["qid"], n, len(pre), len(full))
    with torch.no_grad():
        out = m.generate(input_ids=torch.tensor([pre], device=dev), max_new_tokens=args.max_new, do_sample=False,
                         num_beams=1, pad_token_id=tok.pad_token_id or 0)
        cont = tok.decode(out[0, len(pre):], skip_special_tokens=True)
        lg = m(input_ids=torch.tensor([full], device=dev)).logits[0, n - 1:-1].float().log_softmax(-1)
        lp = lg.gather(1, torch.tensor(full[n:], device=dev)[:, None]).sum().item()
    return {**f, "prefix_end": text[max(0, f["start"] - 60):f["start"]], "text": cont,
            "contains": int(f" {norm(f['alias'])} " in f" {norm(cont)} "), "logp": lp, "ntok": len(full) - n}


rows, t0 = [], time.time()
for k in sorted({f["key"] for f in facts}):
    m = model if args.store == "none" else PeftModel.from_pretrained(model, os.path.join(args.store, k), is_trainable=False)
    rows += [run(m, f) for f in facts if f["key"] == k]
    if args.store != "none": model = m.unload()
summary = {s: {"facts": sum(r["set"] == s for r in rows),
               "contains": round(sum(r["contains"] for r in rows if r["set"] == s) / max(1, sum(r["set"] == s for r in rows)), 4),
               "logp": round(sum(r["logp"] for r in rows if r["set"] == s) / max(1, sum(r["set"] == s for r in rows)), 4)} for s in args.sets}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump({"args": vars(args), "seconds": time.time() - t0, "summary": summary, "rows": rows}, open(args.out, "w"), indent=1, ensure_ascii=False)
print(f"== {args.out} ({time.time() - t0:.0f} s)")
for s, v in summary.items(): print(f"   {s:10} " + "  ".join(f"{a} {b}" for a, b in v.items()), flush=True)
