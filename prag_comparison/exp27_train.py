"""Experiment 27: one memory item per passage (exp27_common.py: V, S, G or K), trained from its start on the plain model
(no LoRA), one passage at a time, 20 epochs over the passage's 11 examples (pairs 1-10 and the passage text) = 220 steps.

Every step: one example plus --n_g general protection questions, in one padded forward pass:
  L = L_example + lam_g * mean_j KL_G(j)
  L_example  pair: KL(unchanged model with the passage in its prompt || student) at the teacher's answer tokens plus
             cross-entropy on the end token, mean over these positions (experiment 26's kd);
             passage text: cross-entropy on every passage token after the first (kd_text);
  KL_G       KL(unchanged model without the passage || student) at the unchanged model's own answer tokens
             (exp27_teacher.py, uncut) and at the position after the answer, mean over these positions.
Protection questions: the passage's 20 of 26c's protect.json, cycled in fixed order (step s uses s*n .. s*n+n-1 mod 20).
S: the vectors enter pair and protection sequences from "The answer is" on, the passage text at every position.
Saves <out>/ep<k>/mem.pt {keys, kind, k, params: {name: tensor (passages x ...)}, args} and <out>/train.json.
Usage: python exp27_train.py --kind K --train train_q10.json --teacher teacher_q10.json --protect protect.json
       --protect_teacher teacher_general.json --lr 1e-2 --snaps 10 20 --out <dir> [--keys_from smoke.json]"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt
from exp27_common import Mem, answer_start

p = argparse.ArgumentParser()
p.add_argument("--kind", required=True, choices=["V", "S", "G", "K"]); p.add_argument("--k", type=int, default=4)
p.add_argument("--train", required=True); p.add_argument("--teacher", required=True, help="exp26_teacher.py output (unchanged model with the passage)")
p.add_argument("--protect", required=True); p.add_argument("--protect_teacher", required=True)
p.add_argument("--lam_g", type=float, default=1.0); p.add_argument("--n_g", type=int, default=2)
p.add_argument("--lr", type=float, required=True); p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--keys_from"); p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
assert not os.path.exists(f"{args.out}/train.json"), "output exists"

data = json.load(open(args.train)); kdt = json.load(open(args.teacher))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
prot_q = json.load(open(args.protect)); prot_t = json.load(open(args.protect_teacher))
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
for w in model.parameters(): w.requires_grad_(False)
dev = model.device
END = tok.convert_tokens_to_ids("<|im_end|>")


def no_blank(ids):
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    return ids[:-1]


def logprobs(ids, lo, n):   # unchanged model (no item attached yet): log-probabilities at positions lo..lo+n-1 of ids
    with torch.no_grad():
        hid = model.model(input_ids=torch.tensor([ids], device=dev))[0][0, lo:lo + n]
        return model.lm_head(hid).float().log_softmax(-1).half().cpu()


# examples: {ids, lo, n (loss positions lo..lo+n-1 predict ids[lo+1..]), kind, teach, start (S)}
t0 = time.time()
exs = {}
for k in keys:
    ex = []
    assert [t["question"] for t in kdt[k]] == [qa["question"] for qa in data[k]["qa"]], k
    for j, qa in enumerate(data[k]["qa"]):
        ans = kdt[k][j]["tokens"]; assert ans, (k, j)
        pre = no_blank(get_prompt(tok, qa["question"], None, None))
        tpre = no_blank(get_prompt(tok, qa["question"], [data[k]["passage"]], None))
        ex.append({"ids": pre + ans + [END], "lo": len(pre) - 1, "n": len(ans) + 1, "kind": "kd", "start": answer_start(tok, pre),
                   "teach": logprobs(tpre + ans, len(tpre) - 1, len(ans))})
    pids = tok(data[k]["passage"], add_special_tokens=False).input_ids
    ex.append({"ids": pids, "lo": 0, "n": len(pids) - 1, "kind": "text", "start": 0, "teach": None})
    exs[k] = ex
print(f"{len(keys)} passages, {len(exs[keys[0]])} examples each; kd teacher {time.time() - t0:.0f} s", flush=True)
G = {}
for q in sorted({q for k in keys for q in prot_q[k]["general"]}):
    ans = prot_t[q]["tokens"]
    pre = no_blank(get_prompt(tok, q, None, None))
    G[q] = {"ids": pre + ans, "lo": len(pre) - 1, "n": len(ans) + 1, "kind": "prot", "start": answer_start(tok, pre),
            "teach": logprobs(pre + ans, len(pre) - 1, len(ans) + 1)}
print(f"{len(G)} protection questions; their teacher {time.time() - t0:.0f} s", flush=True)

mem = Mem(model, tok, args.kind, args.k)
print(f"item: {args.kind}, {sum(x.numel() for x in mem.params())} numbers per passage", flush=True)


def batch_loss(seqs):
    """seqs: list of (example, weight); one padded forward pass; returns the weighted sum and the per-part values."""
    T = max(len(e["ids"]) for e, _ in seqs)
    ids = torch.tensor([e["ids"] + [0] * (T - len(e["ids"])) for e, _ in seqs], device=dev)
    mask = torch.tensor([[1] * len(e["ids"]) + [0] * (T - len(e["ids"])) for e, _ in seqs], device=dev)
    hid, _ = mem.run(ids, mask, starts=[e["start"] for e, _ in seqs] if args.kind == "S" else None)
    total, parts = 0, []
    for b, (e, w) in enumerate(seqs):
        lo, n = e["lo"], e["n"]
        logq = model.lm_head(hid[b, lo:lo + n]).float().log_softmax(-1)
        nxt = torch.tensor(e["ids"][lo + 1:lo + 1 + n], device=dev)
        if e["kind"] == "text":
            assert len(nxt) == n; l = -logq.gather(1, nxt[:, None]).mean()
        elif e["kind"] == "kd":
            assert len(nxt) == n and nxt[-1] == END
            logp = e["teach"].to(dev).float(); assert logp.shape[0] == n - 1
            kl = (logp.exp() * (logp - logq[:-1])).sum(-1)
            l = torch.cat([kl, -logq[-1:, nxt[-1]]]).mean()
        else:   # prot: full KL at the answer tokens and the position after the answer
            logp = e["teach"].to(dev).float(); assert logp.shape[0] == n == logq.shape[0]
            l = (logp.exp() * (logp - logq)).sum(-1).mean()
        total = total + w * l; parts.append(l.item())
    return total, parts


gates = []
if args.kind == "G":   # mean gate per sequence, for the log
    def gate_of(e):
        with torch.no_grad():
            ids = torch.tensor([e["ids"]], device=dev)
            vals = []
            hs = [model.model.layers[l].register_forward_hook(
                lambda mod, i, o, l=l: vals.append(torch.sigmoid(((o[0] if isinstance(o, tuple) else o).float() * torch.rsqrt(
                    (o[0] if isinstance(o, tuple) else o).float().pow(2).mean(-1, keepdim=True) + 1e-6)) @ mem.p["w"][l] + mem.p["b"][l])[0, e["lo"]:].mean().item()))
                for l in range(mem.L)]
            mem.remove()   # the gate is read from the layer's output before the item is added
            model.model(input_ids=ids)
            for h in hs: h.remove()
            mem.handles = [model.model.layers[l].register_forward_hook(mem.hook(l)) for l in range(mem.L)]
            return sum(vals) / len(vals)

snap = {e: {} for e in args.snaps}
log, t0 = {}, time.time()
for qn, k in enumerate(keys):
    mem.reset()
    opt = torch.optim.AdamW(mem.params(), lr=args.lr)
    P = [G[q] for q in prot_q[k]["general"]]
    step, first, last, ep_loss = 0, None, None, []
    for epoch in range(1, max(args.snaps) + 1):
        ep_loss = []
        for e in exs[k]:
            seqs = [(e, 1.0)] + ([(P[(step * args.n_g + i) % len(P)], args.lam_g / args.n_g) for i in range(args.n_g)] if args.lam_g > 0 else [])
            loss, parts = batch_loss(seqs)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if first is None: first = parts
            last = parts; ep_loss.append(parts[0])
        if epoch in snap: snap[epoch][k] = mem.state()
    log[k] = {"steps": step, "first_step_parts": first, "last_step_parts": last,
              "last_epoch_example_loss": sum(ep_loss) / len(ep_loss)}
    if args.kind == "G":
        log[k]["gate"] = {"own pairs": sum(gate_of(e) for e in exs[k][:-1]) / (len(exs[k]) - 1),
                          "protection": sum(gate_of(e) for e in P) / len(P)}
    print(f"{qn + 1}/{len(keys)} {k}: {step} steps, parts (example, protection...) first {[round(x, 3) for x in first]} "
          f"last {[round(x, 4) for x in last]}, last-epoch example loss {log[k]['last_epoch_example_loss']:.4f}"
          f"{', gate ' + str({a: round(b, 3) for a, b in log[k]['gate'].items()}) if 'gate' in log[k] else ''} ({time.time() - t0:.0f} s)", flush=True)
for e, d in snap.items():
    os.makedirs(f"{args.out}/ep{e}", exist_ok=True)
    params = {n: torch.stack([d[k][n] for k in keys]) for n in d[keys[0]]}
    torch.save({"keys": keys, "kind": args.kind, "k": args.k, "params": params, "args": vars(args)}, f"{args.out}/ep{e}/mem.pt")
    print(f"epoch {e}: " + ", ".join(f"{n} {tuple(x.shape)} mean abs {x.abs().mean():.4f}" for n, x in params.items()), flush=True)
os.makedirs(args.out, exist_ok=True)
json.dump({"args": vars(args), "passages": len(keys), "seconds": time.time() - t0, "per_passage": log,
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
