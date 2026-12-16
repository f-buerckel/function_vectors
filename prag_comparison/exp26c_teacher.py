"""Experiment 26c: the LoRA-only model's own answers to the protection questions (general and extra; exp26c_prepare.py).
Per passage its LoRA is loaded frozen; each question is answered greedily in PRAG's prompt without the passage and
without the trailing blank (48 new tokens, stop at the end-of-turn token), and the answer is cut after its first
sentence exactly as exp26_teacher.py does. The answers' log-probabilities are computed during training
(exp26c_train.py), with the same LoRA and no vectors.
Writes {key: {"general": [{question, tokens, text, text_cut}], "extra": [...]}}.
Usage: python exp26c_teacher.py --protect <protect.json> --lora_store <dir with <key>/> --out <file.json> [--keys_from <smoke.json>]"""
import argparse, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt
from exp20_common import check_lora_keys

p = argparse.ArgumentParser()
p.add_argument("--protect", required=True); p.add_argument("--lora_store", required=True); p.add_argument("--keys_from")
p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--max_new", type=int, default=48)
p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
CUT = re.compile(r"(?<!\b[A-Z])[.!?](?=\s)|\n")   # exp26_teacher.py's

prot = json.load(open(args.protect))
keys = sorted(prot)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
END = tok.convert_tokens_to_ids("<|im_end|>")


def answer(m, question):
    ids = get_prompt(tok, question, None, None)
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    ids = ids[:-1]
    with torch.no_grad():
        g = m.generate(input_ids=torch.tensor([ids], device="cuda"), max_new_tokens=args.max_new, do_sample=False,
                       num_beams=1, pad_token_id=tok.pad_token_id or 0)[0, len(ids):].tolist()
    if END in g: g = g[:g.index(END)]
    text = tok.decode(g)
    mt = CUT.search(text)
    cut = g
    if mt: cut = next(g[:i] for i in range(1, len(g) + 1) if len(tok.decode(g[:i])) >= mt.end())
    tc = tok.decode(cut)
    if tc != tc.rstrip():
        cut = tok.encode(tc.rstrip(), add_special_tokens=False); tc = tok.decode(cut)
    return {"question": question, "tokens": cut, "text": text, "text_cut": tc}


out, t0 = {}, time.time()
for n, k in enumerate(keys):
    path = os.path.join(args.lora_store, k); check_lora_keys(path)
    pm = PeftModel.from_pretrained(model, path, is_trainable=False)
    out[k] = {"general": [answer(pm, q) for q in prot[k]["general"]],
              "extra": [answer(pm, e["question"]) for e in prot[k]["extra"]]}
    model = pm.unload()
    if n % 10 == 0:
        print(f"{n + 1}/{len(keys)} {time.time() - t0:.0f}s, e.g. {out[k]['general'][0]['question']!r} -> {out[k]['general'][0]['text_cut']!r}; "
              f"{out[k]['extra'][0]['question'][-60:]!r} -> {out[k]['extra'][0]['text_cut']!r}", flush=True)
rows = [x for v in out.values() for s in v.values() for x in s]
print(f"{len(rows)} answers in {time.time() - t0:.0f} s; empty {sum(not x['tokens'] for x in rows)}, tokens median "
      f"{sorted(len(x['tokens']) for x in rows)[len(rows) // 2]} max {max(len(x['tokens']) for x in rows)}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
