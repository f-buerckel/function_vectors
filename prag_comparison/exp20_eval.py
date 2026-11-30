"""Experiment 20: answers every question of a dataset without passages in the prompt, with the stored items of
  top3         its 3 retrieved passages, merged (PRAG's setting: LoRAs by PRAG's `cat`, vectors by their sum)
  ctrl_top3    the 3 passages of a control question (PopQA: the next question; wiki2026: a question of another document)
  oracle       only the passage that holds the fact (wiki2026: the evidence passage; PopQA: the first retrieved passage
               that states the answer, for the questions that have one)
  ctrl_oracle  only that passage of the control question
or, with --arm none, the unchanged model. Per question and condition:
  text, em, f1   PRAG's utils.predict (greedy, 20 new tokens) and utils.evaluate
  contains       1 if the answer or an alias occurs in the generated text (normalised as PRAG's F1, whole words)
  logp, ntok     log-probability of the first-listed answer after PRAG's prompt + "The answer is", and its token count
Usage: python exp20_eval.py --data wiki2026 --arm vectors --store ~/exp20/items/<name>/ep10 --out ~/exp20/eval/<name>_ep10_wiki2026.json
       --arm lora --store: folder with <key>/adapter_model.safetensors; --prag_tree: PRAG's own offline/.../<subset>
       folder instead (PopQA only; keys q<i>_p<j> are read from data_<i>/passage_<j>)."""
import argparse, json, os, time
import torch
from exp20_common import M, load, Vectors
import prompt_template
from utils import get_model, evaluate, predict, BaseDataset

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--arm", required=True, choices=["none", "lora", "vectors"])
p.add_argument("--store"); p.add_argument("--prag_tree")
p.add_argument("--conds", nargs="+")
p.add_argument("--limit", type=int, default=-1)
p.add_argument("--out", required=True)
args = p.parse_args()
for a in ("store", "prag_tree", "out"):
    if getattr(args, a): setattr(args, a, os.path.expanduser(getattr(args, a)))
print(args, flush=True)

_, questions = load(args.data)
if args.limit > 0: questions = questions[:args.limit]
conds = ["none"] if args.arm == "none" else args.conds or ["top3", "ctrl_top3", "oracle", "ctrl_oracle"]
model, tokenizer, gen = get_model(M, max_new_tokens=20)
norm = BaseDataset.normalize_answer
if args.arm == "vectors":
    st = torch.load(os.path.join(args.store, "vectors.pt"))
    row = {k: i for i, k in enumerate(st["keys"])}


def adapter(key):
    if args.prag_tree:
        q, pid = key[1:].split("_p")
        return os.path.join(args.prag_tree, f"data_{q}", f"passage_{pid}")
    return os.path.join(args.store, key)


def logp(question, answer):
    question = prompt_template._get_prompt(question)[0]
    chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt_template.USER_PROMPT.format(question=question, passages="")}],
                                         add_generation_prompt=True)
    pre = chat + tokenizer.encode("The answer is", add_special_tokens=False)
    ids = chat + tokenizer.encode("The answer is " + answer.strip(), add_special_tokens=False)
    assert ids[:len(pre)] == pre and len(ids) > len(pre)
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, len(pre) - 1:-1].float().log_softmax(-1)
    return lg.gather(1, torch.tensor(ids[len(pre):], device=lg.device)[:, None]).sum().item(), len(ids) - len(pre)


def score(q, cond):
    text = predict(model, tokenizer, gen, q["question"], with_cot=False, passages=None)
    lp, nt = logp(q["question"], q["answer"][0])
    t = f" {norm(text)} "
    return {"qid": q["qid"], "group": q["group"], "cond": cond, "text": text, **{k: float(v) for k, v in evaluate(text, q["answer"]).items() if k != "eval_predict"},
            "contains": int(any(f" {norm(a)} " in t for a in q["answer"] if norm(a))), "logp": lp, "ntok": nt}


rows, t0 = [], time.time()
for n, q in enumerate(questions):
    for cond in conds:
        if cond != "none" and cond not in q: continue   # PopQA questions without an answer passage
        keys = [] if cond == "none" else q[cond] if isinstance(q[cond], list) else [q[cond]]
        if args.arm == "none":
            rows.append(score(q, cond))
        elif args.arm == "vectors":
            vec = Vectors(model, st["layers"], value=st["v"][[row[k] for k in keys]].sum(0))
            rows.append(score(q, cond))
            vec.remove()
        else:  # as PRAG's inference.py
            from peft import PeftModel
            for i, k in enumerate(keys):
                if i == 0: model = PeftModel.from_pretrained(model, adapter(k), adapter_name="0", is_trainable=False)
                else: model.load_adapter(adapter(k), adapter_name=str(i))
            model.add_weighted_adapter(adapters=[str(i) for i in range(len(keys))], weights=[1] * len(keys),
                                       adapter_name="merge", combination_type="cat")
            model.set_adapter("merge")
            rows.append(score(q, cond))
            model.delete_adapter("merge")
            model = model.unload()
    if n % 25 == 0: print(n, f"{time.time() - t0:.0f}s", flush=True)

mean = lambda c, k: sum(r[k] for r in rows if r["cond"] == c) / sum(r["cond"] == c for r in rows)
summary = {c: {"n": sum(r["cond"] == c for r in rows), **{k: round(mean(c, k), 4) for k in ("f1", "em", "contains", "logp")}} for c in conds}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump({"args": vars(args), "seconds": time.time() - t0, "summary": summary, "rows": rows}, open(args.out, "w"), indent=1, ensure_ascii=False)
print(f"== {args.out} ({len(questions)} questions, {time.time() - t0:.0f} s)")
for c, s in summary.items(): print(f"   {c:12} " + "  ".join(f"{k} {v}" for k, v in s.items()), flush=True)
