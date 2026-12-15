"""Experiment 26: vectors (one per layer, all layers, added at every position; format of experiments 20-25) trained on
pairs 1-10 per passage, with one of four losses. Every question example ends with the end-of-turn token <|im_end|>,
which is part of the loss (new against experiment 25).
  ce       cross-entropy on the answer tokens of "The answer is <answer>." and the end token (experiment 25's ce + end);
  ce_text  ce, plus the passage text as one more example at the end of each epoch (no chat template, loss on every
           token after the first; as experiment 25);
  kd       distillation on the teacher's own answer (exp26_teacher.py: the unchanged model with the passage in PRAG's
           prompt, trailing blank removed, first sentence). Student example: the question prompt without the passage
           and without the trailing blank, then the teacher's tokens, then the end token. Loss: KL(teacher || student)
           over the whole vocabulary at each of the teacher's tokens (teacher forced on its own tokens, passage in
           prompt), cross-entropy on the end token; mean over these positions. The pair's own answer is not used;
  kd_text  kd, plus the passage text as in ce_text.
Training as experiment 25: AdamW from zero, one example per step in a fixed order, vectors of several passages trained
together in one forward pass (each gets only its own gradient). No passage in the student prompt.
Saves <out>/ep<k>/vectors.pt {keys, layers, v} (read by exp20_eval.py) and <out>/train.json.
Usage: python exp26_train.py --train <train_q10.json> --loss kd --teacher <teacher_q10.json> --snaps 10 20 --out <dir>"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt

p = argparse.ArgumentParser()
p.add_argument("--train", required=True); p.add_argument("--loss", required=True, choices=["ce", "ce_text", "kd", "kd_text"])
p.add_argument("--teacher", help="kd, kd_text: exp26_teacher.py output")
p.add_argument("--lr", type=float, default=0.01); p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--max_tokens", type=int, default=600, help="padded tokens per forward pass (memory only)")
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


# examples: per passage [(ids, labels)], labels -100 before the answer; teach: per passage, per example, teacher
# log-probabilities at the answer positions (kd), the end token's position excluded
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
                te.append(model.lm_head(hid).float().log_softmax(-1).half().cpu())   # teacher's answer tokens x vocabulary
    if TEXT:
        pids = tok(data[k]["passage"], add_special_tokens=False).input_ids
        ex.append((pids, [-100] + pids[1:]))
    exs.append(ex); teach.append(te)
print(f"{len(keys)} passages, examples per passage {sorted({len(e) for e in exs})}, longest {max(len(i) for e in exs for i, _ in e)} tokens, "
      f"teacher {'yes' if KD else 'no'} ({time.time() - t0:.0f} s)", flush=True)
ex0 = exs[0][0]
print("first example:", repr(tok.decode(ex0[0])), "| loss on:", repr(tok.decode([t for t in ex0[1] if t != -100])), flush=True)


class Vectors:
    def __init__(self, n):
        self.v = torch.nn.Parameter(torch.zeros(n, len(layers), H, device=dev, dtype=torch.float32))
        self.handles = [model.model.layers[l].register_forward_hook(self.hook(i)) for i, l in enumerate(layers)]

    def hook(self, i):
        def f(module, inputs, output):
            if not isinstance(output, tuple):   # newer transformers return the hidden state alone (cluster: 4.51.3, a tuple)
                return output + self.v[:, i].unsqueeze(1).to(output.dtype)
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
                if not KD or j >= len(teach[chunk[b]]):   # question examples of ce/ce_text, and the passage-text example
                    loss = ce
                else:
                    logp = teach[chunk[b]][j].to(dev).float()
                    assert logp.shape[0] == len(pos) - 1 and lab[b, pos[-1] + 1] == END, (logp.shape, len(pos))
                    kl = (logp.exp() * (logp - logq[:-1])).sum(-1)
                    loss = torch.cat([kl, -logq[-1:, END]]).mean()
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
           "note": "loss and answer CE of the last step of each chunk = the last example of the epoch (the passage text for *_text)",
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
