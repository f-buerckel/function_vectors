"""Experiment 29: answers to the tasks of exp29_prepare.py (sets.json) with several passages' items combined
(exp29_common.Mix), one arm per call. Prompt as experiments 26-28: PRAG's answering prompt without the passage and
without the trailing blank (with the passages for standard RAG), greedy, 40 new tokens, scored at 20 (main, = a
20-token answer under greedy decoding) and 40.

Conditions per arm (name = <combination>_<set>):
  G      sum / mean / argmax / soft0 on the full set (groups A3 A5 Bv Br C D)
  S      sum / mean / bm25 (weights = BM25 score / sum) / top1 (best BM25 rank) / pairsim (passage whose training
         questions match the question best) on the full set
  PRAG,C sum / mean / top1 on the full set
  G, S, PRAG, C also: sum_gold (only the answer passages' items; A1 = A5's tasks with the one answer passage) and
         sum_distract (only the BM25 distractors; A5 Bv Br)
  none   base (no items; all groups), rag_all (the set's passages in the prompt, order shuffled per task with a fixed
         seed; A3 A5 Bv Br C), rag_gold (only the answer passages; A1 Bv Br C)
Output: one JSON per arm with rows {tid, group, cond, text (20 tokens), text40, ntok, contains (per part, 20),
contains40 (per part, 40)}; contains = normalised answer or alias as whole words (exp 26-28's rule).
Usage: python exp29_eval.py --arm G --store $WORK/exp27/qwen3-4b/items/G/ep20 --sets sets.json --out G.json [--limit N] [--conds ...]"""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import prompt_template, utils
from exp29_common import Mix, greedy_batch, MODES_G

HF = "Qwen/Qwen3-4B"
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
norm = utils.BaseDataset.normalize_answer
has = lambda text, aliases: int(any(f" {norm(a)} " in f" {norm(text)} " for a in aliases if norm(a)))


def load_model():
    model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    tok = AutoTokenizer.from_pretrained(HF)
    tpl = tok.apply_chat_template
    tok.apply_chat_template = lambda messages, **kw: tpl(messages, **{"enable_thinking": False, **kw})
    probe = tok.decode(tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True))
    assert probe.rstrip().endswith("</think>"), probe
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    return model, tok, eos, pad


FULL = ("A3", "A5", "Bv", "Br", "C", "D")


def conditions(arm):
    """[(cond, groups, set choice, combination)]"""
    combos = {"G": MODES_G, "S": ("sum", "mean", "bm25", "top1", "pairsim"), "L": ("sum", "mean", "top1")}
    if arm == "none":
        return [("base", FULL, "none", None), ("rag_all", FULL[:5], "full", "rag"), ("rag_gold", ("A1", "Bv", "Br", "C"), "gold", "rag")]
    k = "L" if arm in ("PRAG", "C") else arm
    return ([(f"{c}_full", FULL, "full", c) for c in combos[k]]
            + [("sum_gold", ("A1", "Bv", "Br", "C"), "gold", "sum"), ("sum_distract", ("A5", "Bv", "Br"), "distract", "sum")])


def weights(t, keys, comb):
    n = len(keys)
    if comb == "sum": return [1.0] * n
    if comb == "mean": return [1.0 / n] * n
    if comb == "bm25":
        s = [t["bm25"][t["set"].index(k)] for k in keys]; z = sum(s)
        return [x / z for x in s] if z > 0 else [1.0 / n] * n
    if comb == "top1": return [1.0 if k == t["set"][0] else 0.0 for k in keys]
    if comb == "pairsim": return [1.0 if k == t["pairsim"] else 0.0 for k in keys]
    raise ValueError(comb)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["G", "S", "PRAG", "C", "none"]); p.add_argument("--store")
    p.add_argument("--sets", required=True); p.add_argument("--out", required=True)
    p.add_argument("--conds", nargs="*"); p.add_argument("--limit", type=int, default=-1); p.add_argument("--bs", type=int, default=32)
    args = p.parse_args(); print(args, flush=True)
    data = json.load(open(args.sets)); P = data["passages"]
    by = {}
    for t in data["tasks"]:
        by.setdefault(t["group"], []).append(t)
    by["A1"] = by["A5"]
    model, tok, eos, pad = load_model()
    kind = {"PRAG": "L", "C": "L"}.get(args.arm, args.arm)
    mix = Mix(model, kind, args.store, keys=sorted(P) if kind == "L" else None)
    if kind in ("G", "S", "L"): assert set(mix.keys) == set(P), "items do not cover the 81 passages"
    rows, t0 = [], time.time()
    for cond, groups, choice, comb in conditions(args.arm):
        if args.conds and cond not in args.conds: continue
        jobs = []
        for g in groups:
            for t in (by[g][:args.limit] if args.limit > 0 else by[g]):
                keys = {"full": t["set"], "gold": t["gold"], "distract": t["distract"], "none": []}[choice]
                if g == "A1": keys = t["gold"]
                if comb == "rag":
                    ps = list(keys); random.Random(t["tid"]).shuffle(ps)
                    ids = get_prompt(tok, t["question"], [P[k] for k in ps], None)
                    keys = []
                else:
                    ids = get_prompt(tok, t["question"], None, None)
                jobs.append((g, t, keys, ids))
        jobs.sort(key=lambda j: len(j[3]))
        tc = time.time()
        for i in range(0, len(jobs), args.bs):
            b = jobs[i:i + args.bs]
            ws = [weights(t, k, comb) for g, t, k, _ in b] if kind in ("S", "L") and comb not in (None, "rag") else None
            outs = greedy_batch(model, mix, [j[3] for j in b], 40, eos, pad, sets=[j[2] for j in b], weights=ws,
                                mode=comb if kind == "G" else None, span=(kind == "S"), tok=tok)
            for (g, t, keys, _), o in zip(b, outs):
                text, text40 = tok.decode(o[:20], skip_special_tokens=True), tok.decode(o, skip_special_tokens=True)
                rows.append({"tid": t["tid"], "group": g, "cond": cond, "items": keys, "text": text, "text40": text40, "ntok": len(o),
                             "contains": [has(text, a) for a in t["parts"]], "contains40": [has(text40, a) for a in t["parts"]]})
        r = [x for x in rows if x["cond"] == cond]
        summ = {g: round(sum(all(x["contains"]) for x in r if x["group"] == g) / max(1, sum(x["group"] == g for x in r)), 3) for g in groups}
        print(f"{cond:14} {len(jobs)} answers, {time.time() - tc:.0f} s; all parts right (20 tokens): {summ}", flush=True)
    assert count["prompts"] and count["blank removed"] == count["prompts"], count
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"args": vars(args), "seconds": time.time() - t0, "prompts": count, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
               "rows": rows}, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"== {args.out}: {len(rows)} answers, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
