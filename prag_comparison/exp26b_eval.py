"""Experiment 26b: answers with a passage's LoRA and vectors active together. Scoring, prompt and model setup as the
answering of experiment 26 (exp23_run.py -> exp22_run.py -> exp20_eval.py): PRAG's prompt without the passage and
without the trailing blank, greedy, 20 new tokens; text, em, f1 (PRAG's), contains, logp of the first-listed answer.
LoRAs are loaded as exp20_eval.py does (PRAG's inference: `cat` merge, here of a single adapter).

Conditions (per question; oracle = the passage that holds the answer, ctrl_oracle = a passage of another document):
  oracle       LoRA[oracle] + vectors[oracle]
  ctrl_oracle  LoRA[ctrl] + vectors[ctrl]
  wrong_lora   LoRA[ctrl] + vectors[oracle]    (do the vectors read the LoRA, or carry the answer themselves?)
  lora_only    LoRA[oracle], no vectors        (check: must reproduce exp20_eval.py's --arm lora answers)
Vectors alone on the plain model are answered by exp23_run.py --arm vectors (unchanged code).
Usage: python exp26b_eval.py --data heldout --lora_store <dir> --vec_store <dir/ep20> --conds oracle wrong_lora --out <f.json>
Environment: EXP22_ROOT (data under $EXP22_ROOT/qwen3-4b/data), as exp23_run.py."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import exp20_common as c, prompt_template, utils

c.M = "qwen3-4b"; HF = "Qwen/Qwen3-4B"
c.E = os.path.join(os.environ["EXP22_ROOT"], c.M)

# exp23_run.py: drop the trailing blank of PRAG's answering prompt
_get_prompt = prompt_template.get_prompt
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


def get_model():   # exp22_run.py's
    model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(HF)
    template = tokenizer.apply_chat_template
    tokenizer.apply_chat_template = lambda messages, **kw: template(messages, **{"enable_thinking": False, **kw})
    probe = tokenizer.decode(tokenizer.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True))
    assert probe.rstrip().endswith("</think>"), probe
    gen = dict(num_beams=1, do_sample=False, max_new_tokens=20, return_dict_in_generate=True,
               pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    return model, tokenizer, gen


p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--lora_store", required=True); p.add_argument("--vec_store")
p.add_argument("--conds", nargs="+", required=True, choices=["oracle", "ctrl_oracle", "wrong_lora", "lora_only"])
p.add_argument("--limit", type=int, default=-1); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
assert args.vec_store or args.conds == ["lora_only"]
_, questions = c.load(args.data)
if args.limit > 0: questions = questions[:args.limit]
model, tokenizer, gen = get_model()
norm = utils.BaseDataset.normalize_answer
if args.vec_store:
    st = torch.load(os.path.join(args.vec_store, "vectors.pt"))
    row = {k: i for i, k in enumerate(st["keys"])}


def logp(question, answer):   # exp20_eval.py's
    question = prompt_template._get_prompt(question)[0]
    chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt_template.USER_PROMPT.format(question=question, passages="")}],
                                         add_generation_prompt=True)
    pre = chat + tokenizer.encode("The answer is", add_special_tokens=False)
    ids = chat + tokenizer.encode("The answer is " + answer.strip(), add_special_tokens=False)
    assert ids[:len(pre)] == pre and len(ids) > len(pre)
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, len(pre) - 1:-1].float().log_softmax(-1)
    return lg.gather(1, torch.tensor(ids[len(pre):], device=lg.device)[:, None]).sum().item(), len(ids) - len(pre)


def score(q, cond):   # exp20_eval.py's
    text = utils.predict(model, tokenizer, gen, q["question"], with_cot=False, passages=None)
    lp, nt = logp(q["question"], q["answer"][0])
    t = f" {norm(text)} "
    return {"qid": q["qid"], "group": q["group"], "cond": cond, "text": text,
            **{k: float(v) for k, v in utils.evaluate(text, q["answer"]).items() if k != "eval_predict"},
            "contains": int(any(f" {norm(a)} " in t for a in q["answer"] if norm(a))), "logp": lp, "ntok": nt}


from peft import PeftModel
items = {"oracle": ("oracle", "oracle"), "ctrl_oracle": ("ctrl_oracle", "ctrl_oracle"),
         "wrong_lora": ("ctrl_oracle", "oracle"), "lora_only": ("oracle", None)}   # cond: (LoRA from, vectors from)
rows, t0 = [], time.time()
for n, q in enumerate(questions):
    for cond in args.conds:
        lk, vk = items[cond]
        model = PeftModel.from_pretrained(model, os.path.join(args.lora_store, q[lk]), adapter_name="0", is_trainable=False)
        model.add_weighted_adapter(adapters=["0"], weights=[1], adapter_name="merge", combination_type="cat")
        model.set_adapter("merge")
        vec = c.Vectors(model.base_model.model, st["layers"], value=st["v"][[row[q[vk]]]].sum(0)) if vk else None
        rows.append(score(q, cond))
        if vec: vec.remove()
        model.delete_adapter("merge")
        model = model.unload()
    if n % 25 == 0: print(n, f"{time.time() - t0:.0f}s", flush=True)

assert count["prompts"] and count["blank removed"] == count["prompts"], count
mean = lambda cd, k: sum(r[k] for r in rows if r["cond"] == cd) / sum(r["cond"] == cd for r in rows)
summary = {cd: {"n": sum(r["cond"] == cd for r in rows), **{k: round(mean(cd, k), 4) for k in ("f1", "em", "contains", "logp")}} for cd in args.conds}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump({"args": vars(args), "seconds": time.time() - t0, "prompts": count, "summary": summary, "rows": rows},
          open(args.out, "w"), indent=1, ensure_ascii=False)
print(f"== {args.out} ({len(questions)} questions, {time.time() - t0:.0f} s)")
for cd, s in summary.items(): print(f"   {cd:12} " + "  ".join(f"{k} {v}" for k, v in s.items()), flush=True)
