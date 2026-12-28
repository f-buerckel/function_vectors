"""Experiment 33: the released Doc-to-LoRA hypernetwork (SakanaAI/doc-to-lora, qwen_4b_d2l; reads a document once and
writes a rank-8 LoRA on down_proj for Qwen3-4B-Instruct-2507) on the wiki2026 questions. Nothing is trained.
Runs in its own environment, with the Doc-to-LoRA repository as working directory (its chat template is found there).

Arms (greedy, 64 new tokens, one question at a time):
  closed    the base model without a passage; also on the 600 PopQA rows, of which the right ones are the general set
  raw       the base model with the passage in the prompt (Doc-to-LoRA's own passage prompt)
  d2l       the LoRA written from the question's passage; general questions: the LoRA of the row's passage
  d2l_ctrl  the LoRA written from a passage of another document
Question text: "Answer without any explanation.\\n\\nQuestion: ..." (one of the templates it was trained with; it does not
mention a passage). Score `contains`: answer or alias as whole words (PRAG's normalisation), at 64 tokens (main) and 20.
Usage: python exp33_d2l.py --ckpt <pytorch_model.bin> --data <exp28 data dir> --out <dir> [--limit 8]"""
import argparse, contextlib, io, json, os, re, string, time
import torch
import ctx_to_lora.configs as C
from ctx_to_lora.data.self_gen_template import QA_PROMPT_TEMPLATE
from ctx_to_lora.model_loading import get_tokenizer
from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--limit", type=int, default=-1)
args = p.parse_args(); print(args, flush=True)
assert os.path.exists("chat_templates/Qwen/Qwen3-4B-Instruct-2507.jinja"), "run inside the doc-to-lora repository"


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


has = lambda q, t: int(any(f" {norm(a)} " in f" {norm(t)} " for a in q["answer"] if norm(a)))
sets = {s: json.load(open(f"{args.data}/{s}.json")) for s in ("wiki2026", "heldout", "unasked", "general")}
PSG = {k: v["passage"] for d in sets.values() for k, v in d["passages"].items()}
Q = [{**q, "set": s} for s, d in sets.items() for q in (d["questions"][:args.limit] if args.limit > 0 else d["questions"])]

torch.serialization.add_safe_globals([C.CtxEncoderArguments, C.CtxEncoderType] if hasattr(C, "CtxEncoderType") else [C.CtxEncoderArguments])
state = torch.load(args.ckpt, weights_only=True, map_location="cpu")
model = ModulatedPretrainedModel.from_state_dict(state, train=False, use_sequence_packing=False)
model.eval(); tok = get_tokenizer(model.base_model.name_or_path)
print("base", model.base_model.name_or_path, "| template end", repr(tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False)[-60:]), flush=True)
model.reset()   # plain base model until a passage is internalised
rows, t0 = [], time.time()


def ask(q, arm, passage=None):
    text = "Answer without any explanation.\n\nQuestion: " + q["question"]
    if arm == "raw": text = QA_PROMPT_TEMPLATE.format(context=passage, question=text)
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt").to(model.device)
    kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        out = (model if arm.startswith("d2l") else model.base_model).generate(**kw)[0, ids.shape[1]:]
    t = tok.decode(out, skip_special_tokens=True); t20 = tok.decode(out[:20], skip_special_tokens=True)
    rows.append({"qid": q["qid"], "set": q["set"], "group": q["group"], "arm": arm, "text": t, "contains64": has(q, t), "contains": has(q, t20)})
    if len(rows) % 200 == 1: print(len(rows), f"{time.time() - t0:.0f}s", arm, repr(q["question"][:70]), "->", repr(t[:80]), flush=True)
    return rows[-1]


known = []
for q in Q:
    r = ask(q, "closed")
    if q["set"] == "general":
        if r["contains64"]: known.append(q)
    else: ask(q, "raw", PSG[q["oracle"]])
facts = [q for q in Q if q["set"] != "general"]
jobs = {}   # passage -> questions, so every passage is read once
for q in facts:
    jobs.setdefault(q["oracle"], []).append((q, "d2l")); jobs.setdefault(q["ctrl_oracle"], []).append((q, "d2l_ctrl"))
for q in known: jobs.setdefault(q["oracle"], []).append((q, "d2l"))
first, diffs = None, []   # the LoRA must depend on the passage (its norm may not: the outputs can be normalised)
for k, todo in jobs.items():
    model.reset(); model.internalize(PSG[k])
    v = torch.cat([x[m].float().flatten() for x in model.generated_loras.values() for m in "AB"])
    if first is None: first = v
    else: diffs.append(((v - first).norm() / first.norm()).item())
    for q, arm in todo: ask(q, arm)
print(f"LoRAs differ from the first passage's by {min(diffs):.3f} to {max(diffs):.3f} of its norm", flush=True)
assert max(diffs) > 1e-3, "every passage gives the same LoRA"
kq = {q["qid"] for q in known}
summary = {}
for s in list(sets):
    for arm in ("closed", "raw", "d2l", "d2l_ctrl"):
        r = [x for x in rows if x["set"] == s and x["arm"] == arm and (s != "general" or x["qid"] in kq)]
        if r: summary[f"{s}/{arm}"] = {"n": len(r), **{c: round(sum(x[c] for x in r) / len(r), 4) for c in ("contains64", "contains")}}
os.makedirs(args.out, exist_ok=True)
json.dump({"args": vars(args), "seconds": time.time() - t0, "summary": summary, "rows": rows}, open(f"{args.out}/d2l.json", "w"), indent=1, ensure_ascii=False)
for k, v in summary.items(): print(f"{k:22} {v}", flush=True)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
