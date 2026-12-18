"""Experiment 28: answers with one passage's item, for any Qwen3 size (EXP22_MODEL), as exp27_eval.py, plus kind L
(a PEFT adapter per passage: --store <dir with <key>/>). Answers are generated to 40 tokens; the main fields (text, em,
f1, contains) use the first 20 tokens, which greedy decoding makes identical to a 20-token answer, so they compare
with experiments 22-27; text40 / contains40 use all 40 (the check for answers cut off by a preamble).
--check compares the 40-token answer with PRAG's utils.predict (HF generate, 40 tokens) for V, S without span, G, L.

Conditions: oracle = the passage's own item; ctrl_oracle = the item of a passage of another document.
Usage: EXP22_MODEL=qwen3-8b EXP22_ROOT=... python exp28_eval.py --data heldout --store <dir/ep20> --conds oracle ctrl_oracle --out <f.json> [--check]"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import exp20_common as c, prompt_template, utils
from exp28_common import MODELS, Mem, LoraMem, greedy_ids, answer_start

c.M = os.environ["EXP22_MODEL"]; HF = MODELS[c.M]
c.E = os.path.join(os.environ["EXP22_ROOT"], c.M)

_get_prompt = prompt_template.get_prompt   # exp23_run.py: drop the trailing blank of PRAG's answering prompt
count = {"prompts": 0, "blank removed": 0}


def get_prompt(tokenizer, question, passages=None, answer=None, with_cot=False):
    ids = _get_prompt(tokenizer, question, passages, answer, with_cot)
    if answer is not None: return ids
    count["prompts"] += 1
    if tokenizer.decode(ids[-1:]).strip() == "" and tokenizer.decode(ids[-2:-1]).strip() == "is":
        count["blank removed"] += 1
        return ids[:-1]
    return ids


for m in (prompt_template, utils):
    if getattr(m, "get_prompt", None) is _get_prompt: m.get_prompt = get_prompt
assert utils.get_prompt is get_prompt, "utils.predict does not use prompt_template.get_prompt as expected"

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--store", required=True)
p.add_argument("--conds", nargs="+", required=True, choices=["oracle", "ctrl_oracle"])
p.add_argument("--check", action="store_true"); p.add_argument("--limit", type=int, default=-1); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, HF, flush=True)
_, questions = c.load(args.data)
if args.limit > 0: questions = questions[:args.limit]
model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
tok = AutoTokenizer.from_pretrained(HF)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda messages, **kw: _tpl(messages, **{"enable_thinking": False, **kw})
probe = tok.decode(tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True))
assert probe.rstrip().endswith("</think>"), probe
gen = dict(num_beams=1, do_sample=False, max_new_tokens=40, return_dict_in_generate=True,
           pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else 0)
eos = model.generation_config.eos_token_id
eos = set(eos if isinstance(eos, list) else [eos])
norm = utils.BaseDataset.normalize_answer
LORA = not os.path.exists(os.path.join(args.store, "mem.pt"))
if LORA:
    from peft import PeftModel
    from exp20_common import check_lora_keys
    mem, kind = LoraMem(model), "L"
else:
    st = torch.load(os.path.join(args.store, "mem.pt"))
    row = {k: i for i, k in enumerate(st["keys"])}
    mem, kind = Mem(model, tok, st["kind"], st["k"]), st["kind"]
S = kind == "S"


def logp(question, answer):   # exp20_eval.py's, through the item
    question = prompt_template._get_prompt(question)[0]
    chat = tok.apply_chat_template([{"role": "user", "content": prompt_template.USER_PROMPT.format(question=question, passages="")}],
                                   add_generation_prompt=True)
    pre = chat + tok.encode("The answer is", add_special_tokens=False)
    ids = chat + tok.encode("The answer is " + answer.strip(), add_special_tokens=False)
    assert ids[:len(pre)] == pre and len(ids) > len(pre)
    with torch.no_grad():
        h, _ = mem.run(torch.tensor([ids], device=model.device), starts=[answer_start(tok, pre)] if S else None)
        lg = model.lm_head(h[0, len(pre) - 1:-1]).float().log_softmax(-1)
    return lg.gather(1, torch.tensor(ids[len(pre):], device=lg.device)[:, None]).sum().item(), len(ids) - len(pre)


checks = []
has = lambda text, answers: int(any(f" {norm(a)} " in f" {norm(text)} " for a in answers if norm(a)))


def score(q, cond):
    ids = get_prompt(tok, q["question"], None, None)
    out = greedy_ids(mem, ids, 40, eos, start=answer_start(tok, ids) if S else None)
    text, text40 = tok.decode(out[:20], skip_special_tokens=True), tok.decode(out, skip_special_tokens=True)
    if args.check and kind in ("V", "S", "G", "L"):   # HF generate with the item active (S: every position, so both without span)
        ref = utils.predict(model, tok, gen, q["question"], with_cot=False, passages=None)
        mine = tok.decode(greedy_ids(mem, ids, 40, eos), skip_special_tokens=True) if S else text40
        checks.append(ref.strip() == mine.strip())
        if not checks[-1]: print(f"   check differs: {ref!r} vs {mine!r}", flush=True)
    lp, nt = logp(q["question"], q["answer"][0])
    return {"qid": q["qid"], "group": q["group"], "cond": cond, "text": text,
            **{k: float(v) for k, v in utils.evaluate(text, q["answer"]).items() if k != "eval_predict"},
            "contains": has(text, q["answer"]), "text40": text40, "contains40": has(text40, q["answer"]),
            "ntok_answer": len(out), "logp": lp, "ntok": nt}


rows, t0 = [], time.time()
for n, q in enumerate(questions):
    for cond in args.conds:
        if LORA:
            path = os.path.join(args.store, q[cond]); check_lora_keys(path)
            pm = PeftModel.from_pretrained(model, path, is_trainable=False)
            rows.append(score(q, cond))
            model = pm.unload(); mem.model = model
        else:
            mem.load({name: x[row[q[cond]]] for name, x in st["params"].items()})
            rows.append(score(q, cond))
    if n % 25 == 0: print(n, f"{time.time() - t0:.0f}s", flush=True)
if args.check:
    assert checks, "nothing checked"
    print(f"check against utils.predict: {sum(checks)}/{len(checks)} identical", flush=True)
    assert sum(checks) >= 0.95 * len(checks), "greedy answering differs from utils.predict"
assert count["prompts"] and count["blank removed"] == count["prompts"], count
mean = lambda cd, k: sum(r[k] for r in rows if r["cond"] == cd) / sum(r["cond"] == cd for r in rows)
summary = {cd: {"n": sum(r["cond"] == cd for r in rows), **{k: round(mean(cd, k), 4) for k in ("f1", "em", "contains", "contains40", "logp")},
                "at_40_tokens": sum(r["ntok_answer"] == 40 for r in rows if r["cond"] == cd)} for cd in args.conds}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump({"args": vars(args), "model": HF, "kind": kind, "seconds": time.time() - t0, "prompts": count,
           "check_identical": [sum(checks), len(checks)], "summary": summary, "rows": rows},
          open(args.out, "w"), indent=1, ensure_ascii=False)
print(f"== {args.out} ({len(questions)} questions, {time.time() - t0:.0f} s)")
for cd, s in summary.items(): print(f"   {cd:12} " + "  ".join(f"{k} {v}" for k, v in s.items()), flush=True)
