"""Experiment 26b: experiment 26's vectors (exp26_train.py: one per layer, all layers, added at every position; losses
ce / ce_text / kd / kd_text on pairs 1-10, end token in the targets, AdamW from zero, one example per step, no passage in
the student prompt), trained with the passage's own frozen LoRA active in every forward pass.

Differences from exp26_train.py, nothing else changed (the example building and the losses are copied from it):
- --lora_store <dir>: <dir>/<key>/ holds the passage's LoRA (experiment 26's PRAG LoRA, or exp26b_textlora.py's);
  it is loaded frozen (is_trainable=False) before the passage's vectors train and removed after;
- passages train one at a time (one LoRA per forward pass), so the gradient of each passage's vectors is the same as
  in experiment 26's batches; the order of examples within a passage is unchanged;
- kd teacher: the unchanged model with the passage in the prompt (as experiment 26), computed before any LoRA is loaded;
- a check on the first passage that the LoRA changes the loss (PRAG's nested-key bug loads LoRAs without effect).
Saves <out>/ep<k>/vectors.pt {keys, layers, v, args} (read by exp20_eval.py and exp26b_eval.py) and <out>/train.json.
Usage: python exp26b_train.py --train <train_q10.json> --loss ce --lora_store <dir> --snaps 10 20 --out <dir>"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt
from exp20_common import check_lora_keys

p = argparse.ArgumentParser()
p.add_argument("--train", required=True); p.add_argument("--loss", required=True, choices=["ce", "ce_text", "kd", "kd_text"])
p.add_argument("--teacher", help="kd, kd_text: exp26_teacher.py output")
p.add_argument("--lora_store", required=True)
p.add_argument("--lr", type=float, default=0.01); p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--keys_from", help="tests: only the passages of this question file (oracle, ctrl_oracle)")
p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
assert not os.path.exists(f"{args.out}/ep{max(args.snaps)}/vectors.pt"), "output exists"

KD = args.loss.startswith("kd"); TEXT = args.loss.endswith("_text")
assert bool(args.teacher) == KD, "--teacher goes with kd and kd_text only"
data = json.load(open(args.train))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
for k in keys: check_lora_keys(os.path.join(args.lora_store, k))
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})   # thinking off, as exp22_run
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
for w in model.parameters(): w.requires_grad_(False)
dev = model.device
END = tok.convert_tokens_to_ids("<|im_end|>")
assert tok.decode([END]) == "<|im_end|>"
teacher = json.load(open(args.teacher)) if KD else None


def no_blank(ids):
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    return ids[:-1]
layers = list(range(model.config.num_hidden_layers))
H = model.config.hidden_size


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


# examples as exp26_train.py
exs, teach, t0 = [], [], time.time()
for k in keys:
    ex, te = [], []
    if KD:
        assert [t["question"] for t in teacher[k]] == [qa["question"] for qa in data[k]["qa"]], k
    for j, qa in enumerate(data[k]["qa"]):
        if not KD:
            ids = get_prompt(tok, qa["question"], None, qa["answer"]); pre = get_prompt(tok, qa["question"], None, None)
            n = first_diff(ids, pre)
            assert len(pre) - 1 <= n < len(ids), (n, len(pre), len(ids))
            ids = ids + [END]
            ex.append((ids, [-100] * n + ids[n:]))
        else:
            ans = teacher[k][j]["tokens"]
            assert ans, (k, j)
            pre = no_blank(get_prompt(tok, qa["question"], None, None))
            ids = pre + ans + [END]
            ex.append((ids, [-100] * len(pre) + ans + [END]))
            tpre = no_blank(get_prompt(tok, qa["question"], [data[k]["passage"]], None))
            with torch.no_grad():
                hid = model.model(input_ids=torch.tensor([tpre + ans], device=dev))[0][0, len(tpre) - 1:len(tpre) + len(ans) - 1]
                te.append(model.lm_head(hid).float().log_softmax(-1).half().cpu())
    if TEXT:
        pids = tok(data[k]["passage"], add_special_tokens=False).input_ids
        ex.append((pids, [-100] + pids[1:]))
    exs.append(ex); teach.append(te)
print(f"{len(keys)} passages, examples per passage {sorted({len(e) for e in exs})}, longest {max(len(i) for e in exs for i, _ in e)} tokens, "
      f"teacher {'yes' if KD else 'no'} ({time.time() - t0:.0f} s)", flush=True)
ex0 = exs[0][0]
print("first example:", repr(tok.decode(ex0[0])), "| loss on:", repr(tok.decode([t for t in ex0[1] if t != -100])), flush=True)


class Vectors:   # exp26_train.py's, for one passage
    def __init__(self):
        self.v = torch.nn.Parameter(torch.zeros(1, len(layers), H, device=dev, dtype=torch.float32))
        self.handles = [model.model.layers[l].register_forward_hook(self.hook(i)) for i, l in enumerate(layers)]

    def hook(self, i):
        def f(module, inputs, output):
            if not isinstance(output, tuple):
                return output + self.v[:, i].unsqueeze(1).to(output.dtype)
            return (output[0] + self.v[:, i].unsqueeze(1).to(output[0].dtype),) + tuple(output[1:])
        return f

    def remove(self):
        for h in self.handles: h.remove()


def step_loss(q, j):
    """Loss of passage q's example j (exp26_train.py's loss for one sequence); returns (loss, answer CE)."""
    ids, lab = exs[q][j]
    hid = model.model(input_ids=torch.tensor([ids], device=dev))[0][0]
    lab = torch.tensor(lab, device=dev)
    pos = (lab[1:] != -100).nonzero().squeeze(1)
    logq = model.lm_head(hid[pos]).float().log_softmax(-1)
    ce = -logq.gather(1, lab[pos + 1][:, None]).mean()
    if not KD or j >= len(teach[q]):
        return ce, ce
    logp = teach[q][j].to(dev).float()
    assert logp.shape[0] == len(pos) - 1 and lab[pos[-1] + 1] == END, (logp.shape, len(pos))
    kl = (logp.exp() * (logp - logq[:-1])).sum(-1)
    return torch.cat([kl, -logq[-1:, END]]).mean(), ce


out = {e: torch.zeros(len(keys), len(layers), H) for e in args.snaps}
first, last, last_ce, lora_effect, t0 = [], [], [], {}, time.time()
for q, k in enumerate(keys):
    with torch.no_grad(): before = step_loss(q, 0)[0].item()
    pm = PeftModel.from_pretrained(model, os.path.join(args.lora_store, k), is_trainable=False)
    assert not any(w.requires_grad for w in pm.parameters())
    with torch.no_grad(): after = step_loss(q, 0)[0].item()
    lora_effect[k] = {"loss_without_lora": before, "loss_with_lora": after}
    if q == 0: assert abs(after - before) > 1e-4, f"the LoRA of {k} changes nothing ({before} {after})"
    vec = Vectors()
    opt = torch.optim.AdamW([vec.v], lr=args.lr)
    for epoch in range(1, max(args.snaps) + 1):
        for j in range(len(exs[q])):
            loss, ce = step_loss(q, j)
            opt.zero_grad(); loss.backward(); opt.step()
            if epoch == 1 and j == 0: first.append(loss.item())
        if epoch in args.snaps: out[epoch][q] = vec.v.detach().float().cpu()[0]
    last.append(loss.item()); last_ce.append(ce.item())
    vec.remove()
    model = pm.unload()
    print(f"{q + 1}/{len(keys)} {k}: loss without/with LoRA before training {before:.3f}/{after:.3f}, "
          f"first step {first[-1]:.3f}, last step {last[-1]:.4f} ({time.time() - t0:.0f} s)", flush=True)
for e, v in out.items():
    os.makedirs(f"{args.out}/ep{e}", exist_ok=True)
    torch.save({"keys": keys, "layers": layers, "v": v, "args": vars(args)}, f"{args.out}/ep{e}/vectors.pt")
    print(f"epoch {e}: largest value {v.abs().max():.4f}, mean norm per layer vector {v.norm(dim=-1).mean():.3f}", flush=True)
json.dump({"args": vars(args), "passages": len(keys), "seconds": time.time() - t0, "loss_first_step": sum(first) / len(first),
           "loss_last_step": sum(last) / len(last), "answer_ce_last_step": sum(last_ce) / len(last_ce), "lora_effect": lora_effect,
           "note": "last step = the last example of the last epoch (the passage text for *_text)",
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
