"""Experiment 35, training pairs: Qwen3-4B writes question-answer pairs for the 200 new passages; the first 10 valid ones
per passage are kept (train_q10.json). Same model, validity rule and retries as experiment 25 (answer in the passage,
no repeated question; greedy, then up to 3 sampled attempts, then up to 6 more asking for 10 pairs instead of 14 for
passages still below --min; answers that are not valid JSON as a whole are read object by object); all 10 come from one prompt here, because these passages
have no pairs of experiment 16. The test questions are never shown to the model.
Usage: python exp35_pairs.py --data <dir> [--model Qwen/Qwen3-4B]"""
import argparse, json, os, sys, re, string
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import augment_documents_prag as A

PROMPT = """The following passage is from {source}.

Write {k} different questions about facts stated in this passage, so that together they cover every fact of the passage (every name, place, number, date and event). Each question must be self-contained: it is read without the passage, so every question must name its subject explicitly, never "the passage", "the article", "he" or "this event". Each answer must be short (a name, place, number, date or a few words) and copied from the passage.

Output only a JSON list of {k} objects with the keys "question" and "answer".

Passage:
{passage}"""


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def parse(text):
    try: items = json.loads(text[text.index("["):text.rindex("]") + 1])
    except ValueError:   # cut off or one broken object: keep the objects that are valid on their own
        items = []
        for o in re.findall(r"\{[^{}]*\}", text):
            try: items.append(json.loads(o))
            except ValueError: pass
    return [{"question": str(i["question"]).strip(), "answer": str(i["answer"]).strip()} for i in items
            if isinstance(i, dict) and i.get("question") and i.get("answer")] if isinstance(items, list) else []


p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--n", type=int, default=10); p.add_argument("--ask", type=int, default=14); p.add_argument("--min", type=int, default=5)
p.add_argument("--max_new_tokens", type=int, default=1200)
a = p.parse_args()
P = json.load(open(f"{a.data}/passages.json")); keys = sorted(P)
torch.manual_seed(42); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda" if torch.cuda.is_available() else "cpu")
pr = lambda k, ask: PROMPT.format(source=f'the Wikipedia article "{P[k]["title"]}"' if P[k]["title"] else "Wikipedia", k=ask, passage=P[k]["passage"])
pairs, todo = {k: [] for k in keys}, keys
for t in range(10):
    for k, text in zip(todo, A.chat(model, tok, [pr(k, a.ask if t < 4 else a.n) for k in todo], a.max_new_tokens, 32, sample=t > 0)):
        seen = {norm(x["question"]) for x in pairs[k]}
        for x in parse(text):
            if len(pairs[k]) < a.n and norm(x["answer"]) and f" {norm(x['answer'])} " in f" {norm(P[k]['passage'])} " and norm(x["question"]) not in seen:
                pairs[k].append(x); seen.add(norm(x["question"]))
        if t >= 3 and len(pairs[k]) < a.min: print(f"{k} has {len(pairs[k])} pairs; the model wrote:\n{text[:1500]}", flush=True)
    todo = [k for k in todo if len(pairs[k]) < (a.n if t < 3 else a.min)]
    print(f"attempt {t + 1}: {len(todo)} passages with fewer than {a.n if t < 3 else a.min} pairs", flush=True)
    if not todo: break
n = [len(v) for v in pairs.values()]; print(f"pairs per passage: min {min(n)}, mean {sum(n) / len(n):.1f}", flush=True)
for x in pairs[keys[0]] + pairs[keys[-1]]: print("  ", x, flush=True)
assert min(n) >= a.min, f"passages with fewer than {a.min} pairs: {[k for k in keys if len(pairs[k]) < a.min]}"
json.dump({k: {"passage": P[k]["passage"], "qa": pairs[k]} for k in keys}, open(f"{a.data}/train_q10.json", "w"), indent=1, ensure_ascii=False)
