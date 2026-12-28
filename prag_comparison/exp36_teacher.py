"""Experiment 36, training data of the hypernetwork (Qwen3-4B, unchanged): distillation targets on SQuAD 1.1's training set.
Passages: every paragraph of <= 300 words, up to 4 of its human-written questions (random.Random(0)). 20 articles are kept
apart: 200 of their paragraphs are the validation set. Per question the model with the passage in PRAG's prompt answers
greedily (48 tokens, cut after the first sentence as experiment 26); only answers containing a gold answer are kept.
Protection (shard 0): the model WITHOUT a passage on the 300 general PopQA training questions and on 2,000 SQuAD training
questions (uncut, as experiment 27). Stored per target token: the 64 most likely next tokens with their
log-probabilities (protection: also after the last token). Work is split into --shards by passage.
Usage: python exp36_teacher.py --squad train-v1.1.json --protect protect.json --shard 0 --shards 4 --out <dir> [--limit n]"""
import argparse, json, os, random, re, string, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt

p = argparse.ArgumentParser()
p.add_argument("--squad", required=True); p.add_argument("--protect", required=True); p.add_argument("--shard", type=int, required=True)
p.add_argument("--shards", type=int, required=True); p.add_argument("--out", required=True); p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--limit", type=int, default=-1); p.add_argument("--bs", type=int, default=64); p.add_argument("--n_prot", type=int, default=2000)
p.add_argument("--max_new", type=int, default=48)
a = p.parse_args(); print(a, flush=True)
CUT = re.compile(r"(?<!\b[A-Z])[.!?](?=\s)|\n")   # experiment 26's


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


rnd = random.Random(0); arts = json.load(open(a.squad))["data"]; order = list(range(len(arts))); rnd.shuffle(order)
val_art, items, val = set(order[:20]), [], []
for ai, art in enumerate(arts):
    for pi, par in enumerate(art["paragraphs"]):
        if len(par["context"].split()) > 300: continue
        qs = [x for x in par["qas"] if x["answers"]]
        if not qs: continue
        qs = rnd.sample(qs, min(4, len(qs)))
        (val if ai in val_art else items).append({"key": f"{'val' if ai in val_art else 'tr'}{ai:03d}_{pi:03d}", "passage": par["context"],
                                                  "qs": [(x["question"].strip(), [y["text"] for y in x["answers"]]) for x in qs]})
rnd.shuffle(items); rnd.shuffle(val); val = val[:200]   # the order of `items` defines the nested training subsets
prot = sorted({q for v in json.load(open(a.protect)).values() for q in v["general"]})
prot += [x["qs"][0][0] for x in items[-a.n_prot:]]
todo = (val + items)[a.shard::a.shards]; rank = {x["key"]: i for i, x in enumerate(items)}
if a.limit > 0: todo, prot = todo[:a.limit], prot[:a.limit]
if a.shard: prot = []
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev)
torch.set_grad_enabled(False)
END, PAD = tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id


def prompt(q, psg=None):
    ids = get_prompt(tok, q, psg, None)
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    return ids[:-1]


def cut_first(g):
    text = tok.decode(g); m = CUT.search(text)
    if not m: return g
    c = next(g[:i] for i in range(1, len(g) + 1) if len(tok.decode(g[:i])) >= m.end()); t = tok.decode(c)
    return tok.encode(t.rstrip(), add_special_tokens=False) if t != t.rstrip() else c


def run(jobs, cut):   # jobs: (id, prompt ids, gold answers or None) -> {id: tokens, top ids, top log-probabilities}
    jobs = sorted(jobs, key=lambda j: len(j[1])); out, kept, t0 = {}, 0, time.time()
    for s in range(0, len(jobs), a.bs):
        B = jobs[s:s + a.bs]; T = max(len(j[1]) for j in B)
        ids = torch.tensor([[PAD] * (T - len(j[1])) + j[1] for j in B], device=dev)
        mask = torch.tensor([[0] * (T - len(j[1])) + [1] * len(j[1]) for j in B], device=dev)
        g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=a.max_new, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None, pad_token_id=PAD)[:, T:].tolist()
        keep = []
        for j, x in zip(B, g):
            x = x[:next((i for i, t in enumerate(x) if t in tok.all_special_ids), len(x))]
            if cut: x = cut_first(x)
            if x and (j[2] is None or any(norm(y) and f" {norm(y)} " in f" {norm(tok.decode(x))} " for y in j[2])): keep.append((j, x))
        if not keep: continue
        T = max(len(j[1]) + len(x) for j, x in keep)   # right-padded forward pass for the distributions
        ids = torch.tensor([j[1] + x + [PAD] * (T - len(j[1]) - len(x)) for j, x in keep], device=dev)
        mask = torch.tensor([[1] * (len(j[1]) + len(x)) + [0] * (T - len(j[1]) - len(x)) for j, x in keep], device=dev)
        h = model.model(input_ids=ids, attention_mask=mask)[0]
        for b, (j, x) in enumerate(keep):
            n = len(x) + (0 if cut else 1); lp, ti = model.lm_head(h[b, len(j[1]) - 1:len(j[1]) - 1 + n]).float().log_softmax(-1).topk(64)
            out[j[0]] = {"tokens": x, "top": ti.int().cpu(), "lp": lp.half().cpu()}
        kept += len(keep)
        if s // a.bs % 25 == 0: print(f"{s + len(B)}/{len(jobs)} {time.time() - t0:.0f}s kept {kept}, e.g. {tok.decode(keep[0][1])!r}", flush=True)
    return out


R = run([((x["key"], i), prompt(q, [x["passage"]]), g) for x in todo for i, (q, g) in enumerate(x["qs"])], True)
data = {}
for x in todo:
    qs = [{"question": q, "pre": prompt(q), **R[x["key"], i]} for i, (q, _) in enumerate(x["qs"]) if (x["key"], i) in R]
    if qs: data[x["key"]] = {"passage": tok(x["passage"], add_special_tokens=False).input_ids, "qs": qs, "rank": rank.get(x["key"], -1)}
PR = run([(q, prompt(q), None) for q in dict.fromkeys(prot)], False) if prot else {}
os.makedirs(a.out, exist_ok=True)
torch.save({"data": data, "protect": [{"question": q, "pre": prompt(q), **v} for q, v in PR.items()]}, f"{a.out}/teacher_{a.shard}.pt")
nq = sum(len(x["qs"]) for x in todo)
print(f"shard {a.shard}: {len(data)}/{len(todo)} passages, {len(R)}/{nq} questions kept, {len(PR)} protection answers", flush=True)
