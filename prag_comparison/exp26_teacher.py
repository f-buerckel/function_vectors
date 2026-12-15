"""Experiment 26: the teacher's own answers for distillation. The unchanged model with the passage in PRAG's prompt
(trailing blank removed, as experiment 23) answers each training question greedily (48 new tokens, stops at the
end-of-turn token). The answer is cut after its first sentence: at the first '.', '!' or '?' followed by white space
(not after a single capital letter, so "U.S." and "J. K." stay) or at the first line break; if neither occurs, the
whole answer is kept. Token level: the shortest prefix of the generated tokens whose text reaches the cut; if its
last token carries trailing white space (".\n\n" is one token), the cut text without it is tokenised again.

Writes {key: [{question, answer (the pair's), text (teacher, full), tokens (cut), text_cut, cut ("sentence" |
"none"), has_answer (the pair's answer in text_cut, normalised whole words)}]}.
Usage: python exp26_teacher.py --train <train_q10.json> [--keys_from <smoke.json>] --out <teacher.json>"""
import argparse, json, os, re, string, sys, time
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt

p = argparse.ArgumentParser()
p.add_argument("--train", required=True); p.add_argument("--keys_from"); p.add_argument("--out", required=True)
p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--max_new", type=int, default=48)
args = p.parse_args()
print(args, flush=True)
CUT = re.compile(r"(?<!\b[A-Z])[.!?](?=\s)|\n")


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


data = json.load(open(args.train))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
END = tok.convert_tokens_to_ids("<|im_end|>")
out, t0, n = {}, time.time(), 0
for k in keys:
    out[k] = []
    for qa in data[k]["qa"]:
        ids = get_prompt(tok, qa["question"], [data[k]["passage"]], None)
        assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
        ids = ids[:-1]
        with torch.no_grad():
            g = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=args.max_new, do_sample=False,
                               num_beams=1, pad_token_id=tok.pad_token_id or 0)[0, len(ids):].tolist()
        if END in g: g = g[:g.index(END)]
        text = tok.decode(g)
        m = CUT.search(text)
        cut = g
        if m:
            cut = next(g[:i] for i in range(1, len(g) + 1) if len(tok.decode(g[:i])) >= m.end())
        tc = tok.decode(cut)
        if tc != tc.rstrip():   # the last token carries a line break (".\n\n"): tokenise the text without it
            cut = tok.encode(tc.rstrip(), add_special_tokens=False); tc = tok.decode(cut)
        out[k].append({"question": qa["question"], "answer": qa["answer"], "text": text, "tokens": cut, "text_cut": tc,
                       "cut": "sentence" if m else "none", "has_answer": f" {norm(qa['answer'])} " in f" {norm(tc)} "})
        n += 1
    if len(out) % 10 == 1: print(f"{len(out)}/{len(keys)} passages {time.time() - t0:.0f}s, e.g. {out[k][0]['text_cut']!r}", flush=True)
rows = [x for v in out.values() for x in v]
print(f"{n} answers in {time.time() - t0:.0f} s; cut after a sentence {sum(x['cut'] == 'sentence' for x in rows)}, "
      f"contain the pair's answer {sum(x['has_answer'] for x in rows)}, tokens median "
      f"{sorted(len(x['tokens']) for x in rows)[len(rows) // 2]} max {max(len(x['tokens']) for x in rows)}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
