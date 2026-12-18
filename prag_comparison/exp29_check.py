"""Experiment 29: checks before the run (one GPU job). Every check prints its result; the job fails if one misses.
  1. G, S with one item (the answer passage, 'sum') in batches against experiment 27's one-at-a-time answers
     (wiki2026, oracle, 20 tokens): identical text on >= 95% of the first 96 asked questions.
  2. G soft0 with one item against G sum with one item: identical on >= 95% (the null-option softmax is sigmoid).
  3. PRAG's LoRA and C with one item through the own LoRA hooks, against experiment 26's / 26c's answers (PEFT):
     >= 95% identical.
  4. PRAG's LoRA, 3 items summed through the hooks, against PEFT's own merge (add_weighted_adapter 'cat', weights 1,
     HF generate via PRAG's utils.predict, 40 tokens) on 24 A3 tasks: >= 90% identical.
  5. Standard RAG (5 passages in the prompt) in batches against utils.predict, 24 A5 tasks, 40 tokens: >= 90%.
  6. Worst cases for memory and time: a batch of the 32 longest RAG prompts (5 passages); a batch of 32 with 5 LoRAs.
Usage: python exp29_check.py --sets sets.json --e27 $WORK/exp27/qwen3-4b --e26 $WORK/exp26/qwen3-4b --e26c $WORK/exp26c/qwen3-4b --out check.json"""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
import exp29_eval as ev
from exp29_common import Mix, greedy_batch

p = argparse.ArgumentParser()
for a in ("sets", "e27", "e26", "e26c", "out"): p.add_argument(f"--{a}", required=True)
args = p.parse_args(); print(args, flush=True)
data = json.load(open(args.sets)); P = data["passages"]
A5 = [t for t in data["tasks"] if t["group"] == "A5"]; A3 = [t for t in data["tasks"] if t["group"] == "A3"]
model, tok, eos, pad = ev.load_model()
res, ok = {}, True
same = lambda a, b: a.strip() == b.strip()


def answer(mix, tasks, sets, max_new, weights=None, mode=None, span=False, rag=False, bs=32):
    out = []
    for i in range(0, len(tasks), bs):
        b, s = tasks[i:i + bs], sets[i:i + bs]
        prompts = [ev.get_prompt(tok, t["question"], [P[k] for k in ks] if rag else None, None) for t, ks in zip(b, s)]
        o = greedy_batch(model, mix, prompts, max_new, eos, pad, sets=[[] if rag else ks for ks in s],
                         weights=None if weights is None else weights[i:i + bs], mode=mode, span=span, tok=tok)
        out += [tok.decode(x, skip_special_tokens=True) for x in o]
    return out


def report(name, hits, n, need):
    global ok
    res[name] = [hits, n]; good = hits >= need * n; ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {name}: {hits}/{n} identical (need {need:.0%})", flush=True)


def old_texts(path):
    r = json.load(open(path))["rows"]
    return {x["qid"]: x["text"] for x in r if x["cond"] == "oracle"}


tasks = A5[:96]; gold = [t["gold"] for t in tasks]
for k in ("G", "S"):
    mix = Mix(model, k, f"{args.e27}/items/{k}/ep20")
    new = answer(mix, tasks, gold, 20, weights=[[1.0]] * len(tasks) if k == "S" else None, mode="sum" if k == "G" else None, span=k == "S")
    old = old_texts(f"{args.e27}/eval/{k}_ep20_wiki2026.json")
    report(f"1 {k} one item vs exp 27", sum(same(a, old[t["qid"]]) for a, t in zip(new, tasks)), len(tasks), .95)
    if k == "G":
        soft = answer(mix, tasks, gold, 20, mode="soft0")
        report("2 G soft0 vs sum, one item", sum(same(a, b) for a, b in zip(soft, new)), len(tasks), .95)
    mix.remove()

for name, store, ref in (("PRAG", f"{args.e26}/items/lora/ep10", f"{args.e26}/eval/lora_ep10_wiki2026.json"),
                         ("C", f"{args.e26c}/items/C/ep20", f"{args.e26c}/eval/C_ep20_wiki2026.json")):
    mix = Mix(model, "L", store, keys=sorted(P))
    new = answer(mix, tasks, gold, 20, weights=[[1.0]] * len(tasks))
    old = old_texts(ref)
    report(f"3 {name} one item (hooks) vs PEFT answers", sum(same(a, old[t["qid"]]) for a, t in zip(new, tasks)), len(tasks), .95)
    if name == "PRAG":
        t3 = A3[:24]
        mine = answer(mix, t3, [t["set"] for t in t3], 40, weights=[[1.0] * 3] * len(t3))
        mix.remove()
        from peft import PeftModel
        import utils
        gen = dict(num_beams=1, do_sample=False, max_new_tokens=40, return_dict_in_generate=True, pad_token_id=pad)
        peft = []
        for t in t3:
            m = model
            for j, k in enumerate(t["set"]):
                m = PeftModel.from_pretrained(m, os.path.join(store, k), adapter_name=str(j), is_trainable=False) if j == 0 else m
                if j > 0: m.load_adapter(os.path.join(store, k), adapter_name=str(j))
            m.add_weighted_adapter(adapters=[str(j) for j in range(3)], weights=[1] * 3, adapter_name="merge", combination_type="cat")
            m.set_adapter("merge")
            peft.append(utils.predict(m, tok, gen, t["question"], with_cot=False, passages=None))
            model = m.unload()
        report("4 PRAG 3 items summed: hooks vs PEFT cat merge", sum(same(a, b) for a, b in zip(mine, peft)), len(t3), .90)
        print("   examples:", list(zip(mine[:3], peft[:3])), flush=True)
    else:
        mix.remove()

import utils
none = Mix(model, "none")
t5 = A5[:24]
mine = answer(none, t5, [t["set"] for t in t5], 40, rag=True)
gen = dict(num_beams=1, do_sample=False, max_new_tokens=40, return_dict_in_generate=True, pad_token_id=pad)
ref = [utils.predict(model, tok, gen, t["question"], with_cot=False, passages=[P[k] for k in t["set"]]) for t in t5]
report("5 RAG 5 passages: batched vs utils.predict", sum(same(a, b) for a, b in zip(mine, ref)), len(t5), .90)

torch.cuda.reset_peak_memory_stats(); s = time.time()
longest = sorted(A5, key=lambda t: -sum(len(P[k]) for k in t["set"]))[:32]
answer(none, longest, [t["set"] for t in longest], 40, rag=True)
res["6 rag worst batch"] = {"s": round(time.time() - s, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
mix = Mix(model, "L", f"{args.e26}/items/lora/ep10", keys=sorted(P))
torch.cuda.reset_peak_memory_stats(); s = time.time()
answer(mix, A5[:32], [t["set"] for t in A5[:32]], 40, weights=[[1.0] * 5] * 32)
res["6 lora 5 items batch"] = {"s": round(time.time() - s, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
print("worst cases:", res["6 rag worst batch"], res["6 lora 5 items batch"], flush=True)
json.dump({"ok": ok, "results": res}, open(args.out, "w"), indent=1)
assert ok, "a check failed"
