"""Experiment 24: the released PISCO compressor (naver/pisco-mistral, Louis et al. 2025; Mistral-7B-Instruct-v0.2 with
LoRA adapters for compressing and for answering, 8 memory tokens per passage of at most 128 tokens) on the 299
wiki2026 questions of experiments 20-22, single-passage condition. Nothing is trained here.

Arms (all greedy, 64 new tokens, one question at a time):
  pisco_cut    PISCO, the question's answer passage (`oracle`) compressed as one document: PISCO cuts it at 128 tokens
  pisco_split  PISCO, the passage split at sentence ends into chunks of at most 128 tokens, each compressed on its own
               (8 memory tokens per chunk), all chunks of the passage given together
  pisco_ctrl   as pisco_split with the passage of a question of another document (`ctrl_oracle`)
  raw          unchanged Mistral-7B-Instruct-v0.2 with the whole passage as text, in PISCO's prompt
  closed       unchanged Mistral-7B-Instruct-v0.2 without a passage (PISCO's prompt without the Background part)
Scores per answer: `contains` (the answer or an alias occurs as whole words, normalised as PRAG's F1) over the first
20 generated tokens (the rule of experiments 20-22, there 20 new tokens) and over all 64; `first` = the same on the
answer up to the first '.', ',' or line break. Also per question: whether the answer string is in the passage at all,
in its first 128 tokens (what pisco_cut sees) and in the chunks (what pisco_split sees; a single sentence longer than
128 tokens is cut).

Usage: python exp24_pisco.py --out $WORK/exp24 [--limit 8] [--arms pisco_cut pisco_split pisco_ctrl raw closed]
Needs the models in the Hugging Face cache (exp24_setup.sh) and a CUDA GPU (PISCO's code moves its inputs to 'cuda')."""
import argparse, json, os, re, string, time
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "mistralai/Mistral-7B-Instruct-v0.2"
SYSTEM = ("You are a helpful assistant. Your task is to extract relevant information from provided documents and to "
          "answer to questions as briefly as possible.")   # PISCO's system prompt (modelling_pisco.py)
ARMS = ["pisco_cut", "pisco_split", "pisco_ctrl", "raw", "closed"]

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(REPO, "dataset_files", "knowledge", "wiki2026", "exp21_wiki2026.json"))
p.add_argument("--out", required=True)
p.add_argument("--limit", type=int, default=-1)
p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
p.add_argument("--max_new_tokens", type=int, default=64)
args = p.parse_args()
print(args, flush=True)
d = json.load(open(args.data))
P, Q = d["passages"], d["questions"]
if args.limit > 0: Q = Q[:args.limit]
os.makedirs(os.path.join(args.out, "eval"), exist_ok=True)


def norm(s):  # PRAG's normalize_answer
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def has(q, text):
    t = f" {norm(text)} "
    return int(any(f" {norm(a)} " in t for a in q["answer"] if norm(a)))


def first(t):
    t = t.strip()
    for s in [".", "\n", ","]:
        e = t.find(s)
        if e != -1: t = t[:e].strip()
    return t


tok = AutoTokenizer.from_pretrained(BASE)
ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
head = lambda s, n: tok.decode(tok(s, add_special_tokens=False).input_ids[:n], skip_special_tokens=True)


def chunks(text, limit=128):
    """Sentences packed into chunks of at most `limit` tokens (a longer single sentence stays one chunk and is cut by PISCO)."""
    out, cur = [], ""
    for s in [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])', text) if s.strip()]:
        if cur and ntok(cur + " " + s) > limit: out.append(cur); cur = s
        else: cur = (cur + " " + s).strip()
    return out + [cur]


keys = sorted({q[c] for q in Q for c in ("oracle", "ctrl_oracle")})
CH = {k: chunks(P[k]["passage"]) for k in keys}
info = {q["qid"]: {"in_passage": has(q, P[q["oracle"]]["passage"]), "in_cut": has(q, head(P[q["oracle"]]["passage"], 128)),
                   "in_split": has(q, " ".join(head(c, 128) for c in CH[q["oracle"]])), "chunks": len(CH[q["oracle"]]),
                   "tokens": ntok(P[q["oracle"]]["passage"])} for q in Q}
print(f"{len(Q)} questions, {len(keys)} passages; passages over 128 tokens: {sum(ntok(P[k]['passage']) > 128 for k in keys)}; "
      f"chunks per passage: {sorted(len(c) for c in CH.values())[::max(1, len(CH) // 10)]}; answer string in the passage: "
      f"{sum(i['in_passage'] for i in info.values())}, in its first 128 tokens: {sum(i['in_cut'] for i in info.values())}, "
      f"in the chunks: {sum(i['in_split'] for i in info.values())}", flush=True)


def run(arm, answer):
    f = os.path.join(args.out, "eval", f"{arm}.json")
    if os.path.exists(f): print("done:", f); return
    rows, t0 = [], time.time()
    for n, q in enumerate(Q):
        text = answer(q)
        t20 = head(text, 20)
        rows.append({"qid": q["qid"], "group": q["group"], "arm": arm, "text": text, "contains": has(q, t20), "contains64": has(q, text),
                     "first": has(q, first(text)), **info[q["qid"]]})
        if n % 25 == 0: print(arm, n, f"{time.time() - t0:.0f}s", repr(text[:80]), flush=True)
    m = lambda k, rs=rows: round(sum(r[k] for r in rs) / max(1, len(rs)), 4)
    summary = {"n": len(rows), "contains": m("contains"), "contains64": m("contains64"), "first": m("first"),
               "contains_answer_visible": m("contains", [r for r in rows if r["in_cut" if arm == "pisco_cut" else "in_split" if arm == "pisco_split" else "in_passage"]])}
    json.dump({"args": vars(args), "arm": arm, "seconds": time.time() - t0, "summary": summary, "rows": rows}, open(f, "w"), indent=1, ensure_ascii=False)
    print(f"== {arm}: {summary} ({time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)


torch.set_grad_enabled(False)
if any(a.startswith("pisco") for a in args.arms):
    pisco = AutoModel.from_pretrained("naver/pisco-mistral", trust_remote_code=True).to("cuda").eval()
    gc = getattr(pisco, "generation_config", None)
    print("PISCO loaded; generation config:", gc.to_dict() if gc is not None else None, flush=True)
    if gc is not None: gc.do_sample = False   # greedy, as PISCO's own text path
    cut, split = {}, {}

    def emb(k, whole):  # (documents, 8 memory tokens, hidden); cached per passage
        store = cut if whole else split
        if k not in store: store[k] = pisco.compress_documents(documents=[P[k]["passage"]] if whole else CH[k])
        return store[k]

    def ask(q, e):
        return pisco.generate_from_compressed_documents_and_questions(questions=[q["question"]], compressed_documents=e,
                                                                      max_new_tokens=args.max_new_tokens)[0]

    e0 = emb(Q[0]["oracle"], True); print("compressed passage:", tuple(e0.shape), e0.dtype, flush=True)
    if "pisco_cut" in args.arms: run("pisco_cut", lambda q: ask(q, emb(q["oracle"], True)))
    if "pisco_split" in args.arms: run("pisco_split", lambda q: ask(q, emb(q["oracle"], False)))
    if "pisco_ctrl" in args.arms: run("pisco_ctrl", lambda q: ask(q, emb(q["ctrl_oracle"], False)))
    del pisco, cut, split
    torch.cuda.empty_cache()

if "raw" in args.arms or "closed" in args.arms:
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).to("cuda").eval()

    def prompt(user):  # PISCO's blend_prompt_and_memory_tokens: system + user, merged if the template has no system role
        try:
            return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        except Exception as e:
            assert "System role not supported" in str(e) or "roles must alternate" in str(e), e
            return tok.apply_chat_template([{"role": "user", "content": SYSTEM + "\n" + user}], tokenize=False, add_generation_prompt=True)

    def gen(user):
        ids = tok(prompt(user), return_tensors="pt", add_special_tokens=False).to("cuda")
        out = base.generate(**ids, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)

    print("prompt of `raw`:", repr(prompt("Background:\n<passage>\n\nQuestion:<question>")), flush=True)
    if "raw" in args.arms: run("raw", lambda q: gen(f"Background:\n{P[q['oracle']]['passage']}\n\nQuestion:{q['question']}"))
    if "closed" in args.arms: run("closed", lambda q: gen(f"Question:{q['question']}"))
print("ALL DONE", flush=True)
