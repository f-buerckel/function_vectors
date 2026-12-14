"""Experiment 25: vectors (one per layer, all layers, added at every position; format of experiments 20-23) trained
on 3, 10 or 20 question-answer pairs per passage, with one of two losses:
  ce  cross-entropy on the answer tokens of the generated pair (experiments 20-23, own recipe);
  ce_text  ce, plus per passage one more example per epoch: the passage text itself (no chat template, loss on every
      token after the first), as the last example of the epoch. The model learns to predict the text from the vectors.
  kd  distillation: KL(teacher || student) over the whole vocabulary at the same answer tokens. Teacher = the same
      unchanged model with the passage in PRAG's prompt, run on the same question and the same answer tokens (teacher
      forcing); student = the model with the vectors and without the passage.
Training as exp22_run.train_vectors: AdamW from zero, one example per step in a fixed order, vectors of several
passages trained together in one forward pass (each gets only its own gradient). No passage in the student prompt.
Saves <out>/ep<k>/vectors.pt {keys, layers, v} (format of exp20_train.py, read by exp20_eval.py).
Usage: python exp25_train.py --train <train_q20.json> --loss kd --lr 0.01 --snaps 5 10 20 --out <dir>"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt

p = argparse.ArgumentParser()
p.add_argument("--train", required=True); p.add_argument("--loss", required=True, choices=["ce", "ce_text", "kd"])
p.add_argument("--lr", type=float, default=0.01); p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--max_tokens", type=int, default=600, help="padded tokens per forward pass (memory only)")
p.add_argument("--keys_from", help="tests: only the passages of this question file (oracle, ctrl_oracle)")
p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
assert not os.path.exists(f"{args.out}/ep{max(args.snaps)}/vectors.pt"), "output exists"

data = json.load(open(args.train))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})   # thinking off, as exp22_run
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
for w in model.parameters(): w.requires_grad_(False)
dev = model.device
layers = list(range(model.config.num_hidden_layers))
H = model.config.hidden_size


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


# examples: per passage [(ids, labels)], labels -100 before the answer (as exp20_common.examples, recipe own)
exs, teach, t0 = [], [], time.time()
for k in keys:
    ex, te = [], []
    for qa in data[k]["qa"]:
        ids = get_prompt(tok, qa["question"], None, qa["answer"]); pre = get_prompt(tok, qa["question"], None, None)
        n = first_diff(ids, pre)
        assert len(pre) - 1 <= n < len(ids), (n, len(pre), len(ids))
        ex.append((ids, [-100] * n + ids[n:]))
        if args.loss == "kd":
            tids = get_prompt(tok, qa["question"], [data[k]["passage"]], qa["answer"])
            m = first_diff(tids, get_prompt(tok, qa["question"], [data[k]["passage"]], None))
            assert tids[m:] == ids[n:], (k, qa, tids[m:], ids[n:])   # the same answer tokens for teacher and student
            with torch.no_grad():
                hid = model.model(input_ids=torch.tensor([tids], device=dev))[0][0, m - 1:len(tids) - 1]
                te.append(model.lm_head(hid).float().log_softmax(-1).half().cpu())   # answer positions x vocabulary
    if args.loss == "ce_text":
        pids = tok(data[k]["passage"], add_special_tokens=False).input_ids
        ex.append((pids, [-100] + pids[1:]))
    exs.append(ex); teach.append(te)
print(f"{len(keys)} passages, examples per passage {sorted({len(e) for e in exs})}, longest {max(len(i) for e in exs for i, _ in e)} tokens, "
      f"teacher {'yes' if args.loss == 'kd' else 'no'} ({time.time() - t0:.0f} s)", flush=True)
ex0 = exs[0][0]
print("first example:", repr(tok.decode(ex0[0])), "| loss on:", repr(tok.decode([t for t in ex0[1] if t != -100])), flush=True)


class Vectors:
    def __init__(self, n):
        self.v = torch.nn.Parameter(torch.zeros(n, len(layers), H, device=dev, dtype=torch.float32))
        self.handles = [model.model.layers[l].register_forward_hook(self.hook(i)) for i, l in enumerate(layers)]

    def hook(self, i):
        def f(module, inputs, output):
            return (output[0] + self.v[:, i].unsqueeze(1).to(output[0].dtype),) + tuple(output[1:])
        return f

    def remove(self):
        for h in self.handles: h.remove()


order = sorted(range(len(keys)), key=lambda q: (len(exs[q]), max(len(i) for i, _ in exs[q])))
chunks, cur = [], []
for q in order:
    longest = max(len(i) for i, _ in exs[q])
    if cur and (len(exs[q]) != len(exs[cur[0]]) or (len(cur) + 1) * longest > args.max_tokens): chunks.append(cur); cur = []
    cur.append(q)
chunks.append(cur)
out = {e: torch.zeros(len(keys), len(layers), H) for e in args.snaps}
first, last, last_ce, t0 = [], [], [], time.time()
for ci, chunk in enumerate(chunks):
    nb = len(chunk)
    vec = Vectors(nb)
    opt = torch.optim.AdamW([vec.v], lr=args.lr)
    for epoch in range(1, max(args.snaps) + 1):
        for j in range(len(exs[chunk[0]])):
            seqs = [exs[q][j] for q in chunk]
            T = max(len(i) for i, _ in seqs)
            ids = torch.tensor([i + [0] * (T - len(i)) for i, _ in seqs], device=dev)
            mask = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i, _ in seqs], device=dev)
            lab = torch.tensor([l + [-100] * (T - len(l)) for _, l in seqs], device=dev)
            hid = model.model(input_ids=ids, attention_mask=mask)[0]
            hd = hid.detach().requires_grad_(True)
            grad, losses, ces = torch.zeros_like(hd), [], []
            for b in range(nb):
                pos = (lab[b, 1:] != -100).nonzero().squeeze(1)
                logq = model.lm_head(hd[b, pos]).float().log_softmax(-1)
                ce = -logq.gather(1, lab[b, pos + 1][:, None]).mean()
                if args.loss != "kd":
                    loss = ce
                else:
                    logp = teach[chunk[b]][j].to(dev).float()
                    assert logp.shape[0] == len(pos), (logp.shape, len(pos))
                    loss = (logp.exp() * (logp - logq)).sum(-1).mean()
                losses.append(loss.item()); ces.append(ce.item())
                grad += torch.autograd.grad(loss, hd)[0]
            opt.zero_grad()
            hid.backward(grad)
            opt.step()
            if epoch == 1 and j == 0: first += losses
        if epoch in args.snaps: out[epoch][chunk] = vec.v.detach().float().cpu()
    last += losses; last_ce += ces
    vec.remove()
    print(f"chunk {ci + 1}/{len(chunks)} ({nb} passages, {len(exs[chunk[0]])} examples) {time.time() - t0:.0f}s "
          f"loss first step {sum(first) / len(first):.3f} last step {sum(last) / len(last):.4f} (answer CE {sum(last_ce) / len(last_ce):.4f})", flush=True)
for e, v in out.items():
    os.makedirs(f"{args.out}/ep{e}", exist_ok=True)
    torch.save({"keys": keys, "layers": layers, "v": v, "args": vars(args)}, f"{args.out}/ep{e}/vectors.pt")
    print(f"epoch {e}: largest value {v.abs().max():.4f}, mean norm per layer vector {v.norm(dim=-1).mean():.3f}", flush=True)
json.dump({"args": vars(args), "passages": len(keys), "seconds": time.time() - t0, "loss_first_step": sum(first) / len(first),
           "loss_last_step": sum(last) / len(last), "answer_ce_last_step": sum(last_ce) / len(last_ce),
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
