"""Experiment 27: the unchanged model's own answers to the general protection questions (the 20 PopQA questions per
passage of experiment 26c's protect.json, 300 distinct). PRAG's prompt without the passage and without the trailing
blank, greedy, up to 48 new tokens, stop at the end-of-turn token; the answer is kept whole (not cut after its first
sentence as in 26c: the protection KL also covers the position after the answer, so a cut would teach stopping).
Writes {question: {"tokens": [...], "text": str}}.
Usage: python exp27_teacher.py --protect protect.json --out teacher_general.json"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt

p = argparse.ArgumentParser()
p.add_argument("--protect", required=True); p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--max_new", type=int, default=48); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
qs = sorted({q for v in json.load(open(args.protect)).values() for q in v["general"]})
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
END = tok.convert_tokens_to_ids("<|im_end|>")
out, t0 = {}, time.time()
for n, q in enumerate(qs):
    ids = get_prompt(tok, q, None, None)
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    ids = ids[:-1]
    with torch.no_grad():
        g = model.generate(input_ids=torch.tensor([ids], device="cuda"), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device="cuda"),
                           max_new_tokens=args.max_new, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id or 0)[0, len(ids):].tolist()
    if END in g: g = g[:g.index(END)]
    g = [t for t in g if t not in tok.all_special_ids]
    out[q] = {"tokens": g, "text": tok.decode(g)}
    if n % 50 == 0: print(f"{n + 1}/{len(qs)} {time.time() - t0:.0f}s {q!r} -> {out[q]['text']!r}", flush=True)
L = sorted(len(x["tokens"]) for x in out.values())
print(f"{len(out)} answers in {time.time() - t0:.0f} s; empty {sum(not x for x in L)}, tokens median {L[len(L) // 2]} max {L[-1]}, "
      f"at the 48-token cap {sum(x == args.max_new for x in L)}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
