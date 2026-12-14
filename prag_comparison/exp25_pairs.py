"""Experiment 25, training data: Qwen3-4B writes up to 17 more question-answer pairs for each of the 81 evidence
passages of wiki2026, in addition to the 3 pairs of experiment 16 it already wrote. Nested pair sets:
3 = experiment 16's pairs, 10 = those + the first 7 new ones, 20 = those + the next 10.

Prompt: passage, article title, the 3 existing questions; asks for 17 more self-contained questions that together
cover every fact of the passage, short answers copied from the passage. Greedy first; passages with fewer than 17
valid new pairs get up to 3 more attempts with sampling (temperature 0.7, top-k 50, as experiment 16), valid pairs
added in order. Valid: question and answer not empty, the answer occurs in the passage (normalised as PRAG's F1,
whole words), the question is not one already kept (normalised). The test questions are never shown to the model.

Writes <out>/pairs.json and <out>/train_q{3,10,20}.json {key: {"passage", "qa"}}; copies wiki2026.json and
smoke.json from --src (used for answering, unchanged).
Usage: python exp25_pairs.py --src $WORK/exp22/qwen3-4b/data --out $WORK/exp25/qwen3-4b/data [--limit n]"""
import argparse, json, os, re, shutil, string, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import augment_documents_prag as A   # chat(): batched generation, thinking off (experiment 16)

PROMPT = """The following passage is from the Wikipedia article "{title}".

These questions about the passage already exist:
{existing}

Write {k} more different questions about facts stated in this passage, so that together with the existing questions they cover every fact of the passage (every name, place, number, date and event). Do not repeat an existing question. Each question must be self-contained: it is read without the passage, so every question must name the subject of the article explicitly, for example "In the {title}, …", never "the passage", "the article" or "this event". Each answer must be short (a name, place, number, date or a few words) and copied from the passage.

Output only a JSON list of {k} objects with the keys "question" and "answer".

Passage:
{passage}"""


def norm(s):   # PRAG's normalize_answer
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def parse(text):
    try:
        items = json.loads(text[text.index("["):text.rindex("]") + 1])
    except ValueError:
        return []
    if not isinstance(items, list): return []
    return [{"question": str(it["question"]).strip(), "answer": str(it["answer"]).strip()} for it in items
            if isinstance(it, dict) and str(it.get("question", "")).strip() and str(it.get("answer", "")).strip()]


p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--out", required=True)
p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--name", default="qwen3-4b")
p.add_argument("--k", type=int, default=17); p.add_argument("--retries", type=int, default=3)
p.add_argument("--batch_size", type=int, default=16); p.add_argument("--max_new_tokens", type=int, default=1500)
p.add_argument("--limit", type=int, default=-1, help="tests: only the first n passages")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
for f in ("wiki2026.json", "smoke.json"): shutil.copy(os.path.join(args.src, f), os.path.join(args.out, f))
d = json.load(open(os.path.join(args.src, "wiki2026.json")))
keys = sorted({q["oracle"] for q in d["questions"]} | {q["ctrl_oracle"] for q in d["questions"]})
if args.limit > 0:
    smoke = json.load(open(os.path.join(args.src, "smoke.json")))
    keys = sorted({q["oracle"] for q in smoke["questions"]} | {q["ctrl_oracle"] for q in smoke["questions"]})
titles = {r["doc_id"]: r["title"] for r in map(json.loads, open(os.path.join(REPO, "dataset_files", "knowledge", "wiki2026", "documents.jsonl")))}
P = {k: d["passages"][k] for k in keys}
old = {k: [{"question": x["question"], "answer": x["answer"], "attempt": 0} for x in P[k][f"{args.name}_qa"]] for k in keys}
assert all(len(v) == 3 for v in old.values()), "every passage should have experiment 16's 3 pairs"
print(f"{len(keys)} passages", flush=True)

torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
torch.set_grad_enabled(False)
prompts = {k: PROMPT.format(title=titles[k.split("_")[0]], k=args.k, passage=P[k]["passage"],
                            existing="\n".join(f"- {x['question']}" for x in old[k])) for k in keys}
print(prompts[keys[0]], flush=True)
pairs = {k: list(old[k]) for k in keys}
todo = keys
for attempt in range(1, args.retries + 2):
    texts = A.chat(model, tok, [prompts[k] for k in todo], args.max_new_tokens, args.batch_size, sample=attempt > 1)
    for k, t in zip(todo, texts):
        seen = {norm(x["question"]) for x in pairs[k]}
        for x in parse(t):
            if len(pairs[k]) >= 3 + args.k: break
            if norm(x["answer"]) and f" {norm(x['answer'])} " in f" {norm(P[k]['passage'])} " and norm(x["question"]) not in seen:
                pairs[k].append({**x, "attempt": attempt}); seen.add(norm(x["question"]))
    todo = [k for k in todo if len(pairs[k]) < 3 + args.k]
    print(f"attempt {attempt}: {len(todo)} passages with fewer than {3 + args.k} pairs", flush=True)
    if not todo: break
n = [len(v) for v in pairs.values()]
print(f"pairs per passage: min {min(n)}, mean {sum(n) / len(n):.1f}, max {max(n)}; example {keys[0]}:", flush=True)
for x in pairs[keys[0]]: print("   ", x, flush=True)
print(f"passages with fewer than 10 pairs: {sum(x < 10 for x in n)}, fewer than 20: {sum(x < 20 for x in n)}", flush=True)
json.dump(pairs, open(os.path.join(args.out, "pairs.json"), "w"), indent=1, ensure_ascii=False)
for m in (3, 10, 20):
    json.dump({k: {"passage": P[k]["passage"], "qa": pairs[k][:m]} for k in keys},
              open(os.path.join(args.out, f"train_q{m}.json"), "w"), indent=1, ensure_ascii=False)
print("done", flush=True)
