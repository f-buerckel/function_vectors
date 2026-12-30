"""Experiment 36: a hypernetwork that reads a passage once and writes its gated vectors (experiment 27's G: per layer v, w,
b; adds sigmoid(w . rms(h) + b) v to the layer's output). Qwen3-4B stays frozen and is also the reader.

Reader: the passage's plain tokens through the unchanged model; the input of every layer, RMS-normalised.
Network (trained, shared by all passages; float32): project to 512, + layer embedding; 8 learned queries per layer attend
to that layer's tokens (3 blocks: cross-attention, feed-forward); one self-attention block over the queries of all layers;
per layer the 8 x 512 numbers -> 2048 -> (v, w, b), last layer starts at zero (v = w = b = 0).
Loss per step (--bs passages; items used only for their own passage's sequences): mean over --nq questions per passage of
G's kd loss (KL to the model with the passage at its answer tokens, cross-entropy on the end token) + lam * mean over 1
protection question per passage (KL to the unchanged model; half general PopQA, half SQuAD questions on other passages).
KL over the teacher's 64 most likely tokens and the rest as one class. No passage-text loss (G has one).
Training sets are nested (--n first passages by rank); equal --steps for every n. AdamW, warm-up, cosine to 10%.
The language model runs on --chunk sequences at a time (all 32 at once need more than 40 GB); their gradients with
respect to the items are summed and passed on through the network once, which gives the same update.
Validation (200 paragraphs of 20 unseen SQuAD articles): the kd loss with the own item, with another passage's item and
without an item. Resumes from <out>/last.pt. Aborts when the projected time exceeds --max_hours.
--out_scale multiplies the network's outputs, and so how far one step moves the vectors (at lr 1e-4 and scale 1 about 0.036
per entry on an untrained network; G alone 0.01). --probe also measures the first 64 training passages (own / another
training passage's item) at every validation, and at the end lets the model answer one question for each of 64 training and
64 validation passages with both items.
--guard S (long run): at every validation the loss with the own item minus that with another passage's item gets a 95%
bootstrap interval over the SQuAD articles; the item is passage-specific if the interval lies below 0. "other" is a
passage of the same batch of the sorted validation passages, so mostly of the same article; "far" is one of another
article. Training stops at step S if the item is not passage-specific there, and at any validation from the second on if
the mean training loss since the last one is more than 1.5 times the lowest one so far. best.pt keeps the network with the
lowest validation loss among the passage-specific ones; --export uses it. train.json says "usable": false if there is none.
Usage: train  python exp36_train.py --teacher <dir> --n 1000 --steps 8000 --lr 1e-4 --out <dir>
       export python exp36_train.py --export <data dir> --sets pop squad --out <dir>
              writes <out>/items_<name>/mem.pt (kind G) for the sets' passages, answered with exp28_eval.py"""
import argparse, glob, json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--teacher"); p.add_argument("--out", required=True); p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--n", type=int, default=0); p.add_argument("--steps", type=int, default=8000); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--bs", type=int, default=8); p.add_argument("--nq", type=int, default=3); p.add_argument("--lam", type=float, default=1.0)
p.add_argument("--warmup", type=int, default=200); p.add_argument("--val_every", type=int, default=500); p.add_argument("--max_hours", type=float, default=5.0)
p.add_argument("--out_scale", type=float, default=1.0); p.add_argument("--probe", action="store_true"); p.add_argument("--guard", type=int, default=0)
p.add_argument("--chunk", type=int, default=8); p.add_argument("--n_val", type=int, default=200); p.add_argument("--export"); p.add_argument("--sets", nargs="+"); p.add_argument("--name")
a = p.parse_args(); print(a, flush=True)
assert a.guard % a.val_every == 0, "--guard must be a validation step"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model); END = tok.convert_tokens_to_ids("<|im_end|>")
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev)
for w in model.parameters(): w.requires_grad_(False)
L, H = model.config.num_hidden_layers, model.config.hidden_size
rms = lambda h: h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)


class Block(nn.Module):
    def __init__(self, d, heads=8):
        super().__init__()
        self.h, self.nq, self.nk, self.nf = heads, nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, y=None, mask=None):   # x attends to y (or to itself)
        y = x if y is None else y; s = lambda t: t.unflatten(-1, (self.h, -1)).transpose(1, 2)
        k, v = self.kv(self.nk(y)).chunk(2, -1)
        x = x + self.o(F.scaled_dot_product_attention(s(self.q(self.nq(x))), s(k), s(v), attn_mask=mask).transpose(1, 2).flatten(2))
        return x + self.ff(self.nf(x))


class Hyper(nn.Module):
    def __init__(self, d=512, m=8, blocks=3, mid=2048):
        super().__init__()
        self.inp, self.le = nn.Linear(H, d), nn.Parameter(torch.randn(L, d) * 0.02)
        self.lat = nn.Parameter(torch.randn(m, d) * 0.02); self.cross = nn.ModuleList(Block(d) for _ in range(blocks)); self.mix = Block(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Flatten(-2), nn.Linear(m * d, mid), nn.GELU(), nn.Linear(mid, 2 * H + 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, hs, mask):   # hs: passages x L x tokens x H
        N, _, T, _ = hs.shape
        y = (self.inp(hs) + self.le[None, :, None]).flatten(0, 1)
        x = (self.lat[None, None] + self.le[None, :, None]).expand(N, -1, -1, -1).flatten(0, 1)
        mk = mask.bool()[:, None].expand(-1, L, -1).flatten(0, 1)[:, None, None]
        for b in self.cross: x = b(x, y, mk)
        x = self.mix(x.reshape(N, -1, x.shape[-1])).reshape(N, L, -1, x.shape[-1])
        o = self.head(x) * a.out_scale; return o[..., :H], o[..., H:2 * H], o[..., -1]


ITEM = None   # (v, w, b), one per sequence of the batch: N x L x H, N x L x H, N x L
def hook(l):
    def f(m, i, o):
        if ITEM is None: return o
        h = o[0] if isinstance(o, tuple) else o; v, w, b = (x[:, l] for x in ITEM)
        g = torch.sigmoid(torch.einsum("nth,nh->nt", rms(h.float()), w) + b[:, None])
        h = h + (g[..., None] * v[:, None]).to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return f
for l in range(L): model.model.layers[l].register_forward_hook(hook(l))


def pad(seqs):
    T = max(map(len, seqs))
    return (torch.tensor([s + [0] * (T - len(s)) for s in seqs], device=dev), torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=dev))


def read(passages):
    global ITEM
    ITEM = None; ids, mask = pad(passages)
    with torch.no_grad(): hs = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[:L]
    return rms(torch.stack(hs, 1).float()), mask


def losses(seqs, item):
    """seqs: [(question dict, is protection)], one row of the item each -> list of losses."""
    global ITEM
    ids, mask = pad([q["pre"] + q["tokens"] + ([] if pr else [END]) for q, pr in seqs])
    ITEM = item; h = model.model(input_ids=ids, attention_mask=mask)[0]; ITEM = None
    out = []
    for r, (q, pr) in enumerate(seqs):
        lo, n = len(q["pre"]) - 1, len(q["tokens"]) + 1
        lq = model.lm_head(h[r, lo:lo + n]).float().log_softmax(-1); m = n if pr else n - 1
        lp, ti = q["lp"].to(dev).float(), q["top"].to(dev).long(); assert lp.shape[0] == m, (lp.shape, m)
        s = lq[:m].gather(1, ti); rest = lambda x: (1 - x.exp().sum(-1)).clamp(min=1e-5)
        rp, rq = rest(lp), rest(s); kl = (lp.exp() * (lp - s)).sum(-1) + rp * (rp.log() - rq.log())
        out.append(kl.mean() if pr else torch.cat([kl, -lq[-1:, END]]).mean())
    return out


torch.manual_seed(0); net = Hyper().to(dev); nnum = sum(x.numel() for x in net.parameters())
print(f"hypernetwork {nnum:,} numbers; item {L * (2 * H + 1):,} numbers per passage", flush=True)
if a.export:
    st = torch.load(f"{a.out}/last.pt", map_location=dev); assert st["done"], "training not finished"
    if st.get("guard"): st = torch.load(f"{a.out}/best.pt", map_location=dev); print("network of step", st["step"], flush=True)
    a.out_scale = st.get("out_scale", 1.0)
    net.load_state_dict(st["net"]); net.eval()
    P = {k: v["passage"] for s in a.sets for k, v in json.load(open(f"{a.export}/{s}.json"))["passages"].items()}
    keys, parts = sorted(P), []
    with torch.no_grad():
        for i in range(0, len(keys), a.bs):
            parts.append([x.cpu() for x in net(*read([tok(P[k], add_special_tokens=False).input_ids for k in keys[i:i + a.bs]]))])
    v, w, b = (torch.cat(x) for x in zip(*parts)); d = f"{a.out}/items_{a.name}"; os.makedirs(d, exist_ok=True)
    torch.save({"keys": keys, "kind": "G", "k": 4, "params": {"v": v, "w": w, "b": b}, "args": vars(a)}, f"{d}/mem.pt")
    spread = ((v - v.mean(0)).norm() / v.norm()).item()
    print(f"{len(keys)} items -> {d}; share of v that differs between passages {spread:.3f}", flush=True); sys.exit(0)

D, PROT = {}, []
for f in sorted(glob.glob(f"{a.teacher}/teacher_*.pt")):
    x = torch.load(f); D.update(x["data"]); PROT += x["protect"]
tr = sorted((k for k in D if D[k]["rank"] >= 0), key=lambda k: D[k]["rank"]); tr = tr[:a.n] if a.n else tr
va = sorted(k for k in D if D[k]["rank"] < 0)[:a.n_val]
general, other = PROT[:300], PROT[300:]; assert tr and va and general
if not other: other = general
print(f"{len(tr)} training passages, {sum(len(D[k]['qs']) for k in tr)} questions; {len(va)} validation; {len(general)} + {len(other)} protection", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, 0.1 + 0.45 * (1 + math.cos(math.pi * min(1, s / a.steps)))))


def boot(groups, n=2000):   # groups: lists of values; mean over all values, resampling groups
    m = lambda gs: sum(map(sum, gs)) / sum(map(len, gs)); r = random.Random(0); xs = sorted(m([r.choice(groups) for _ in groups]) for _ in range(n))
    return [m(groups), xs[int(.025 * n)], xs[int(.975 * n)]]


def items(ps):   # (v, w, b) of the passages ps
    return tuple(torch.cat(x) for x in zip(*(net(*read([D[k]["passage"] for k in ps[i:i + a.bs]])) for i in range(0, len(ps), a.bs))))


def validate(ps=va):
    tot, art = {"own": [], "other": [], "far": [], "none": []}, []
    with torch.no_grad():
        it = items(ps)
        for i in range(0, len(ps), a.bs):
            ks = ps[i:i + a.bs]; n = len(ks)
            if n < 2: continue
            seqs = [(q, False) for k in ks for q in D[k]["qs"][:a.nq]]; art += [k.split("_")[0] for k in ks for _ in D[k]["qs"][:a.nq]]
            r = torch.tensor([j for j, k in enumerate(ks) for _ in D[k]["qs"][:a.nq]], device=dev)
            for c, rr in (("own", i + r), ("other", i + (r + max(n // 2, 1)) % n), ("far", (i + r + len(ps) // 2) % len(ps))):
                if c != "far" or a.guard: tot[c] += [x.item() for x in losses(seqs, tuple(x[rr] for x in it))]
            if not log: tot["none"] += [x.item() for x in losses(seqs, None)]
    out = {k: sum(v) / len(v) for k, v in tot.items() if v}
    for c in ("other", "far"):
        by = {}
        for g, x, y in zip(art, tot["own"], tot[c]): by.setdefault(g, []).append(x - y)
        if by: out[f"own_minus_{c}"] = boot(list(by.values()))
    return out


def probe(ps):
    """Training passages: losses, size of v and share of it that differs between passages."""
    with torch.no_grad(): v = items(ps)[0].cpu()
    return {**validate(ps), "v_mean_abs": v.abs().mean().item(), "v_share_passage_specific": ((v - v.mean(0)).norm() / v.norm().clamp(min=1e-9)).item()}


def answers(ps, max_new=24):
    """Greedy answers to the first question of every passage in ps, with the own and another passage's item."""
    global ITEM
    out = []
    with torch.no_grad():
        for i in range(0, len(ps), a.bs):
            ks = ps[i:i + a.bs]; n = len(ks)
            if n < 2: continue
            it = net(*read([D[k]["passage"] for k in ks])); gen = {}
            for c, r in (("own", torch.arange(n)), ("other", (torch.arange(n) + n // 2) % n)):
                seqs = [list(D[k]["qs"][0]["pre"]) for k in ks]
                for _ in range(max_new):
                    ids, mask = pad(seqs); ITEM = tuple(x[r.to(dev)] for x in it); h = model.model(input_ids=ids, attention_mask=mask)[0]; ITEM = None
                    for s, x in zip(seqs, model.lm_head(h[torch.arange(n), mask.sum(1) - 1]).argmax(-1).tolist()): s.append(x)
                gen[c] = [s[len(D[k]["qs"][0]["pre"]):] for s, k in zip(seqs, ks)]
            for j, k in enumerate(ks):
                q = D[k]["qs"][0]; m = len(q["tokens"]); cut = lambda x: tok.decode(x[:x.index(END)] if END in x else x)
                out.append({"passage": k, "question": q["question"], "target": tok.decode(q["tokens"]), **{c: cut(g[j]) for c, g in gen.items()},
                            **{f"{c}_same": int(g[j][:m] == list(q["tokens"])) for c, g in gen.items()}})
    return out


log, step, spent, best, stopped = [], 0, 0.0, None, None   # best: (validation loss, step) of best.pt
os.makedirs(a.out, exist_ok=True)
if os.path.exists(f"{a.out}/last.pt"):
    st = torch.load(f"{a.out}/last.pt", map_location=dev); step, log, spent = st["step"], st["log"], st["spent"]; best, stopped = st.get("best"), st.get("stopped")
    net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); print("resumed at step", step, flush=True)
    if st["done"] and os.path.exists(f"{a.out}/train.json"): print("already done"); sys.exit(0)
def save(done=False):
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "log": log, "spent": spent + time.time() - t0, "out_scale": a.out_scale, "guard": a.guard, "best": best, "stopped": stopped, "done": done}, f"{a.out}/last.pt.tmp")
    os.replace(f"{a.out}/last.pt.tmp", f"{a.out}/last.pt")


def batch(s):   # step s's passages and questions depend only on s, so a resumed run continues the same sequence
    e, i = divmod(s * a.bs, len(tr)); ks = []
    while len(ks) < a.bs:
        o = list(tr); random.Random(f"epoch{e}").shuffle(o); take = o[i:i + a.bs - len(ks)]; ks += take; e, i = e + 1, 0
    r = random.Random(f"step{s}"); seqs, own = [], []
    for j, k in enumerate(ks):
        for q in r.sample(D[k]["qs"], min(a.nq, len(D[k]["qs"]))): seqs.append((q, False)); own.append(j)
        seqs.append((r.choice(general if j % 2 else other), True)); own.append(j)
    return ks, seqs, own


def backward(ks, seqs, own):
    """Adds the gradient of kd + lam * protection to the network; returns the two losses."""
    it = net(*read([D[k]["passage"] for k in ks])); leaf = [x.detach().requires_grad_() for x in it]
    n = {f: sum(pr == f for _, pr in seqs) for f in (False, True)}; tot = {False: 0.0, True: 0.0}
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j][0]["pre"]) + len(seqs[j][0]["tokens"]))   # little padding
    for i in range(0, len(order), a.chunk):
        js = order[i:i + a.chunk]; r = torch.tensor([own[j] for j in js], device=dev)
        ls = losses([seqs[j] for j in js], tuple(x[r] for x in leaf))
        sum(x * (a.lam if seqs[j][1] else 1.0) / n[seqs[j][1]] for x, j in zip(ls, js)).backward()
        for x, j in zip(ls, js): tot[seqs[j][1]] += x.item() / n[seqs[j][1]]
    torch.autograd.backward(it, [x.grad for x in leaf])
    return tot[False], tot[True]


if dev == "cuda":   # memory of the worst step: longest passages with the longest questions; the gradient is thrown away
    ql = lambda q: len(q["pre"]) + len(q["tokens"])
    ks = sorted(tr, key=lambda k: -len(D[k]["passage"]))[:a.bs]; far = sorted((q for k in tr for q in D[k]["qs"]), key=lambda q: -ql(q))
    backward(ks, [(q, False) for q in far[:a.bs * a.nq]] + [(q, True) for q in sorted(PROT, key=lambda q: -ql(q))[:a.bs]],
             [i % len(ks) for i in range(a.bs * a.nq)] + [i % len(ks) for i in range(a.bs)])
    opt.zero_grad(set_to_none=True); print(f"worst step: GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
t0, run = time.time(), []
if not log: log.append({"step": 0, "val": validate(), **({"train_passages": probe(tr[:64])} if a.probe else {})}); print(log[-1], flush=True)
ts, s0 = time.time(), step
while step < a.steps and not stopped:
    opt.zero_grad(); kd, pr = backward(*batch(step)); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if not torch.isfinite(gn): raise SystemExit(f"gradient not finite at step {step}")
    opt.step(); sched.step(); step += 1; run.append((kd, pr))
    if step == s0 + 50:
        proj = (time.time() - ts) / 50 * (a.steps - s0) / 3600
        print(f"{(time.time() - ts) / 50:.2f} s per step -> {proj:.2f} h for this run", flush=True)
        if proj > a.max_hours: raise SystemExit(f"projected {proj:.1f} h > --max_hours {a.max_hours}: stopped to save GPU time")
    if step % a.val_every == 0 or step == a.steps:
        m = [sum(x) / len(run) for x in zip(*run)]; worst = max(x[0] for x in run); run = []
        log.append({"step": step, "train_kd": m[0], "train_protection": m[1], "train_kd_worst_step": worst, "val": validate(), **({"train_passages": probe(tr[:64])} if a.probe else {})}); print(json.dumps(log[-1]), f"{time.time() - t0:.0f}s", flush=True)
        if a.guard:
            v = log[-1]["val"]; specific = v["own_minus_other"][2] < 0; low = min([x["train_kd"] for x in log[1:-1]], default=math.inf)
            if specific and (best is None or v["own"] < best[0]):
                best = (v["own"], step); torch.save({"net": net.state_dict(), "step": step, "out_scale": a.out_scale}, f"{a.out}/best.pt.tmp"); os.replace(f"{a.out}/best.pt.tmp", f"{a.out}/best.pt")
            if m[0] > 1.5 * low: stopped = f"step {step}: training loss {m[0]:.3f} is more than 1.5 x the lowest so far ({low:.3f})"
            elif step == a.guard and not specific: stopped = f"step {step}: the own item is not better than another passage's ({v['own_minus_other']})"
            if stopped: print("STOPPED at", stopped, flush=True)
        save()
save(True)
if a.guard and best: net.load_state_dict(torch.load(f"{a.out}/best.pt", map_location=dev)["net"]); print("best network: step", best[1], "validation loss", best[0], flush=True)
A = {}
if a.probe:
    for n, ps in (("training", tr[:64]), ("validation", random.Random(0).sample(va, min(64, len(va))))):
        A[n] = answers(ps); print(f"{n} passages:", flush=True)
        for x in A[n][:12]: print("  ", json.dumps(x, ensure_ascii=False), flush=True)
        if A[n]: print("  answers that start with exactly the target:", {c: sum(x[f"{c}_same"] for x in A[n]) for c in ("own", "other")}, "of", len(A[n]), flush=True)
json.dump({"args": vars(a), "log": log, "hours": (spent + time.time() - t0) / 3600, "network_numbers": nnum, "numbers_per_passage": L * (2 * H + 1), "passages": len(tr), "answers": A, "stopped": stopped, "best": best, "usable": best is not None if a.guard else None,
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None}, open(f"{a.out}/train.json", "w"), indent=1)
print("done", flush=True)
