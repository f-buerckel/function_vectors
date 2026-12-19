"""Experiment 31: smaller per-passage items that produce G's gated vectors (exp31_common.py), trained with experiment
27/28/30's examples, loss and protection (exp30_train.py at seed 0: kd on pairs 1-10 from the model with the passage,
cross-entropy on the passage text, KL to the unchanged model on 2 general questions per step, lam 1).

  --kind A   random projection: per passage z_v, z_w (--d / 2 numbers each) and 36 biases; one passage at a time,
             20 epochs x 11 examples = 220 steps in fixed order (as exp30 seed 0), AdamW lr --lr.
  --kind C   learned decoder and gate shared over --split's train passages, a code z (--d numbers) per passage.
             Phase 1: shared part and the train passages' codes together: --epochs1 epochs, each a shuffle
             (random.Random(0)) of every (train passage, example) pair, one example plus 2 of its passage's protection
             questions per step; AdamW, lr --lr_shared for the shared part, --lr for the codes. Phase 2: shared part
             frozen; for every test passage only its code, 220 steps in fixed order, lr --lr.
Saves <out>/ep20/mem.pt with the passages' items as G's tensors (kind G: exp28_eval.py answers with them; A: every
passage; C: the test passages), <out>/codes.pt (codes; C: and the shared part's state), <out>/train.json.
Usage: python exp31_train.py --kind A --d 8192 --lr 1e-2 --model Qwen/Qwen3-8B --train train_q10.json --teacher teacher_q10.json
       --protect protect.json --protect_teacher teacher_general.json --out <dir> [--keys_from smoke.json]
       python exp31_train.py --kind C --d 8192 --lr 1e-2 --lr_shared 3e-4 --split split.json ... --out <dir> [--phase1_only]"""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt
from exp27_common import Mem, answer_start
from exp31_common import ItemA, SharedC, z_init, export

p = argparse.ArgumentParser()
p.add_argument("--kind", required=True, choices=["A", "C"]); p.add_argument("--d", type=int, required=True)
p.add_argument("--train", required=True); p.add_argument("--teacher", required=True, help="exp26_teacher.py output (unchanged model with the passage)")
p.add_argument("--protect", required=True); p.add_argument("--protect_teacher", required=True)
p.add_argument("--lam_g", type=float, default=1.0); p.add_argument("--n_g", type=int, default=2)
p.add_argument("--lr", type=float, required=True, help="codes (A: z_v, z_w, b; C: z)")
p.add_argument("--lr_shared", type=float, help="C: decoder and gate"); p.add_argument("--epochs1", type=int, default=40)
p.add_argument("--epochs", type=int, default=20, help="A, and C phase 2: epochs over a passage's 11 examples")
p.add_argument("--split", help="C: json {train: [...], test: [...]}"); p.add_argument("--phase1_only", action="store_true")
p.add_argument("--keys_from"); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
assert not os.path.exists(f"{args.out}/train.json"), "output exists"
assert (args.kind == "C") == bool(args.split) == (args.lr_shared is not None), "--split and --lr_shared exactly for kind C"

data = json.load(open(args.train)); kdt = json.load(open(args.teacher))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
if args.kind == "C":
    split = json.load(open(args.split))
    assert not set(split["train"]) & set(split["test"]), "train and test passages overlap"
    keys = sorted(set(split["train"]) | set(split["test"]))
prot_q = json.load(open(args.protect)); prot_t = json.load(open(args.protect_teacher))
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
for w in model.parameters(): w.requires_grad_(False)
dev = model.device
END = tok.convert_tokens_to_ids("<|im_end|>")
cfg = model.config
print(f"model {args.model}: {cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, MLP {cfg.intermediate_size}, "
      f"KV heads {cfg.num_key_value_heads}", flush=True)


def no_blank(ids):
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    return ids[:-1]


def logprobs(ids, lo, n):   # unchanged model (no item attached yet): log-probabilities at positions lo..lo+n-1 of ids
    with torch.no_grad():
        hid = model.model(input_ids=torch.tensor([ids], device=dev))[0][0, lo:lo + n]
        return model.lm_head(hid).float().log_softmax(-1).half().cpu()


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
if args.lam_g > 0:
    for q in sorted({q for k in keys for q in prot_q[k]["general"]}):
        ans = prot_t[q]["tokens"]
        pre = no_blank(get_prompt(tok, q, None, None))
        G[q] = {"ids": pre + ans, "lo": len(pre) - 1, "n": len(ans) + 1, "kind": "prot", "start": answer_start(tok, pre),
                "teach": logprobs(pre + ans, len(pre) - 1, len(ans) + 1)}
print(f"{len(G)} protection questions; their teacher {time.time() - t0:.0f} s", flush=True)


L, H = cfg.num_hidden_layers, cfg.hidden_size
mem = Mem(model, tok, "G")          # G's hooks; mem.p is replaced by the produced tensors before every forward pass
for x in mem.params(): x.requires_grad_(False)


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
        else:
            logp = e["teach"].to(dev).float(); assert logp.shape[0] == n == logq.shape[0]
            l = (logp.exp() * (logp - logq)).sum(-1).mean()
        total = total + w * l; parts.append(l.item())
    return total, parts




if True:   # mean gate per sequence (as exp27_train.py): kinds A and C produce G's gate
    def gate_of(e):
        with torch.no_grad():
            vals = []
            def rec(l):
                def f(mod, i, o):
                    h = (o[0] if isinstance(o, tuple) else o).float()
                    g = torch.sigmoid((h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)) @ mem.p["w"][l] + mem.p["b"][l])
                    vals.append(g[0, e["lo"]:].mean().item())
                return f
            mem.remove()   # the gate is read from the layer's output before the item is added
            hs = [model.model.layers[l].register_forward_hook(rec(l)) for l in range(mem.L)]
            model.model(input_ids=torch.tensor([e["ids"]], device=dev))
            for h in hs: h.remove()
            mem.handles = [model.model.layers[l].register_forward_hook(mem.hook(l)) for l in range(mem.L)]
            return sum(vals) / len(vals)

def step(produce, e, P, n):
    """One optimisation step's loss: example e plus n_g protection questions of P, cycled by the step count n."""
    mem.p = produce()
    seqs = [(e, 1.0)] + ([(P[(n * args.n_g + i) % len(P)], args.lam_g / args.n_g) for i in range(args.n_g)] if P else [])
    return batch_loss(seqs)


def fit(key, params, produce, lr, log_gate=True):
    """One passage's code (other weights fixed): args.epochs x 11 steps in fixed order (exp30 seed 0)."""
    opt = torch.optim.AdamW(params, lr=lr)
    P = [G[q] for q in prot_q[key]["general"]] if G else []
    n, first, last, ep = 0, None, None, []
    for epoch in range(args.epochs):
        ep = []
        for e in exs[key]:
            loss, parts = step(produce, e, P, n)
            opt.zero_grad(); loss.backward(); opt.step(); n += 1
            first = first or parts; last = parts; ep.append(parts[0])
    with torch.no_grad(): mem.p = produce()
    out = {"steps": n, "first_step_parts": first, "last_step_parts": last, "last_epoch_example_loss": sum(ep) / len(ep)}
    if log_gate:
        out["gate"] = {"own pairs": sum(gate_of(e) for e in exs[key][:-1]) / (len(exs[key]) - 1),
                       "protection": sum(gate_of(e) for e in P) / len(P) if P else None}
    return out


t0, log, items, codes = time.time(), {}, {}, {}
if args.kind == "A":
    it = ItemA(L, H, args.d // 2, args.d - args.d // 2, dev)
    nper, shared_n = it.numbers(), 0
    print(f"item A: {nper} numbers per passage (z_v {args.d // 2}, z_w {args.d - args.d // 2}, b {L})", flush=True)
    for qn, k in enumerate(keys):
        it.reset()
        log[k] = fit(k, it.params(), it.produce, args.lr)
        with torch.no_grad(): items[k] = export(it.produce())
        codes[k] = it.state()
        print(f"{qn + 1}/{len(keys)} {k}: {log[k]['steps']} steps, parts first {[round(x, 3) for x in log[k]['first_step_parts']]} "
              f"last {[round(x, 4) for x in log[k]['last_step_parts']]}, last-epoch example loss {log[k]['last_epoch_example_loss']:.4f}, "
              f"gate {log[k]['gate']} ({time.time() - t0:.0f} s)", flush=True)
else:
    sh = SharedC(L, H, args.d).to(dev)
    shared_n, nper = sum(x.numel() for x in sh.parameters()), args.d
    print(f"item C: {nper} numbers per passage, shared part {shared_n} numbers; train {len(split['train'])} passages, "
          f"test {len(split['test'])}", flush=True)
    Z = {k: z_init(k, args.d, dev) for k in split["train"]}
    opt = torch.optim.AdamW([{"params": list(sh.parameters()), "lr": args.lr_shared}, {"params": list(Z.values()), "lr": args.lr}])
    order = [(k, j) for k in split["train"] for j in range(len(exs[k]))]
    rng, cnt, hist, ph1 = random.Random(0), {k: 0 for k in split["train"]}, [], {"steps": 0, "loss_per_epoch": []}
    for epoch in range(args.epochs1):
        rng.shuffle(order); ep = []
        for k, j in order:
            P = [G[q] for q in prot_q[k]["general"]] if G else []
            loss, parts = step(lambda: sh.produce(Z[k]), exs[k][j], P, cnt[k])
            opt.zero_grad(); loss.backward(); opt.step(); cnt[k] += 1; ph1["steps"] += 1
            ep.append(parts[0])
        ph1["loss_per_epoch"].append(sum(ep) / len(ep))
        print(f"phase 1 epoch {epoch + 1}/{args.epochs1}: mean example loss {ph1['loss_per_epoch'][-1]:.4f} ({time.time() - t0:.0f} s)", flush=True)
    ph1["last_epoch_example_loss"] = ph1["loss_per_epoch"][-1]
    for k in split["train"]:
        with torch.no_grad(): mem.p = sh.produce(Z[k])
        P = [G[q] for q in prot_q[k]["general"]] if G else []
        log[k] = {"phase": 1, "gate": {"own pairs": sum(gate_of(e) for e in exs[k][:-1]) / (len(exs[k]) - 1),
                                       "protection": sum(gate_of(e) for e in P) / len(P) if P else None}}
        codes[k] = Z[k].detach().cpu().clone()
    print(f"phase 1 done: {ph1['steps']} steps ({time.time() - t0:.0f} s)", flush=True)
    for x in sh.parameters(): x.requires_grad_(False)
    if not args.phase1_only:
        for qn, k in enumerate(split["test"]):
            z = z_init(k, args.d, dev)
            log[k] = {"phase": 2, **fit(k, [z], lambda: sh.produce(z), args.lr)}
            with torch.no_grad(): items[k] = export(sh.produce(z))
            codes[k] = z.detach().cpu().clone()
            print(f"phase 2 {qn + 1}/{len(split['test'])} {k}: last-epoch example loss {log[k]['last_epoch_example_loss']:.4f}, "
                  f"gate {log[k]['gate']} ({time.time() - t0:.0f} s)", flush=True)
    codes["_shared"] = {n: x.detach().cpu().clone() for n, x in sh.state_dict().items()}

os.makedirs(args.out, exist_ok=True)
if items:
    ks = sorted(items); os.makedirs(f"{args.out}/ep20", exist_ok=True)
    params = {n: torch.stack([items[k][n] for k in ks]) for n in items[ks[0]]}
    torch.save({"keys": ks, "kind": "G", "k": 4, "params": params, "args": vars(args)}, f"{args.out}/ep20/mem.pt")
    print("items: " + ", ".join(f"{n} {tuple(x.shape)} mean abs {x.abs().mean():.4f}" for n, x in params.items()), flush=True)
torch.save(codes, f"{args.out}/codes.pt")
json.dump({"args": vars(args), "passages": len(keys), "seconds": time.time() - t0, "per_passage": log,
           "numbers_per_passage": nper, "shared_numbers": shared_n, **({"phase1": ph1, "split": split} if args.kind == "C" else {}),
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
