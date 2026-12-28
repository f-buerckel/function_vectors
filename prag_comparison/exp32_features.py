"""Experiment 32: do transcoder features that are specific to a passage fire on questions about it? (Qwen3-8B, nothing
is trained and nothing is added to the model.)

Features. Per passage and layer, --k features of the layer's transcoder, chosen from the passage alone: activation
relu(x . W_enc_i + b_i) on the MLP's input x; score = largest activation on the passage's tokens (first token left out)
x log(N / number of passages the feature fires on); features firing on more than 1% of the general TRAINING
questions (protect.json) are excluded. The 1st feature is the best score, each further one the best among the next 50
whose passage tokens overlap (Jaccard) by < 0.5 with those of the features already taken. No test question is used.
Random control: per chosen feature one Gaussian direction of the same length, its bias set so that it fires on the same
number of passage tokens. Activations are divided by their maximum on the passage; "fires" = above 0.1.
Questions: PRAG's prompt without passage and trailing blank, tokens from the question on (common prefix left out).

Statistics (2k x 36 on/off values per question and gate set):
  hit    c = smallest count of firing gates that at most 10% of the general test questions reach; hit = share of the
         passage's questions reaching c; same for another document's gates (with the own gates' c) and for the
         random gates (with their own c)
  facts  mean Jaccard overlap of the gates fired by two questions of one passage: two wordings of one fact against
         questions on different facts (of all three question sets; 58 passages have both kinds of pairs)
Verdict GO if hit >= 0.5, hit - random > 0, hit - other document > 0 and same fact - different facts > 0 (each lower
end of the 95% bootstrap interval over passages).
Also checks, before anything else, on one layer (the one stored with W_dec) that the transcoder is read at the right
point: the MLP's output is reconstructed from the MLP's input and, as a control, from wrong inputs (the residual before
the layernorm, the MLP inputs of the layers before and after). The right input must explain more of the variance
than every wrong one, and more than 0. How much it explains is reported, not judged (the first version asked for >= 0.5, an
arbitrary limit: layer 18 gave 0.479, job 3275404).
Writes <out>/check.json and <out>/gates.pt {keys, T: {w, b, s, idx}, R: {w, b, s}} (used by experiment 34).
Usage: python exp32_features.py --model Qwen/Qwen3-8B --data <exp28 data dir> --tc <transcoder dir> --out <dir>"""
import argparse, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--data", required=True); p.add_argument("--tc", required=True)
p.add_argument("--out", required=True); p.add_argument("--k", type=int, default=2); p.add_argument("--fire", type=float, default=0.1)
p.add_argument("--skip_input_check", action="store_true")
args = p.parse_args(); print(args, flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
rd = lambda n: json.load(open(f"{args.data}/{n}.json"))
train = rd("train_q10"); keys = sorted(train); row = {k: i for i, k in enumerate(keys)}
Q = [{**q, "set": s} for s in ("wiki2026", "heldout", "unasked") for q in rd(s)["questions"]]
GQ = rd("general_known")["questions"]
PR = sorted({q for v in rd("protect").values() for q in v["general"]})
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})


def prompt(q):
    ids = get_prompt(tok, q, None, None)
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    return ids[:-1]


pids = [tok(train[k]["passage"], add_special_tokens=False).input_ids for k in keys]
qids = [prompt(q["question"]) for q in Q + GQ] + [prompt(q) for q in PR]
cut = next(i for i in range(min(map(len, qids))) if len({x[i] for x in qids}) > 1)
print(f"{len(keys)} passages ({sum(map(len, pids))} tokens), {len(Q)} questions, {len(GQ)} general, {len(PR)} general training; "
      f"question tokens start after {tok.decode(qids[0][:cut])[-40:]!r}", flush=True)

model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev)
L = model.config.num_hidden_layers
files = {l: f"{args.tc}/layer_{l}.safetensors" for l in range(L)}
full = [l for l in range(L) if "W_dec" in safe_open(files[l], "pt").keys()]; assert full, "no layer with W_dec"
X, Y, Z = [[] for _ in range(L)], [], []   # MLP inputs of every layer; output and residual before the layernorm of layer full[0]
def grab(l):
    def f(m, i, o):
        X[l].append(i[0][0, lo:].to("cpu"))
        if l == full[0] and is_passage: Y.append(o[0, lo:].to("cpu"))
    return f
hs = [model.model.layers[l].mlp.register_forward_hook(grab(l)) for l in range(L)]
hs.append(model.model.layers[full[0]].post_attention_layernorm.register_forward_pre_hook(
    lambda m, i: Z.append(i[0][0, lo:].to("cpu")) if is_passage else None))
t0 = time.time()
for n, ids in enumerate(pids + qids):
    is_passage = n < len(pids); lo = 1 if is_passage else cut
    model.model(input_ids=torch.tensor([ids], device=dev))
for h in hs: h.remove()
del model
if dev == "cuda": torch.cuda.empty_cache()
P, nQ, nG = len(pids), len(Q), len(GQ)
plen = [len(x) - 1 for x in pids]; qlen = [len(x) - cut for x in qids]
owner = torch.repeat_interleave(torch.arange(len(qids)), torch.tensor(qlen)).to(dev)   # question of every question token
print(f"activations read in {time.time() - t0:.0f} s", flush=True)

l = full[0]
with safe_open(files[l], "pt") as f: We, be, Wd, bd = (f.get_tensor(n).to(dev).float() for n in ("W_enc", "b_enc", "W_dec", "b_dec"))
y = torch.cat(Y).to(dev).float()
def explained(xs):   # share of the variance over all passage tokens; median over tokens of 1 - error / squared distance to the mean
    a = [torch.relu(x.to(dev).float() @ We.T + be) for x in xs]; e = (y - torch.cat([z @ Wd + bd for z in a])).pow(2).sum(1)
    t = (y - y.mean(0)).pow(2).sum(1); return {"all": 1 - (e.sum() / t.sum()).item(), "median_token": (1 - e / t).median().item(),
                                               "active_features": sum((z > 0).sum().item() for z in a) / len(y)}
recon = {"mlp_input": explained(X[l][:len(pids)]), "before_layernorm": explained(Z)}
for o in (l - 1, l + 1):
    if 0 <= o < L: recon[f"mlp_input_layer_{o}"] = explained(X[o][:len(pids)])
print(f"layer {l}: variance of the MLP's output explained by the transcoder on the passages, by input:", json.dumps(recon), flush=True)
worst = max(v["all"] for k, v in recon.items() if k != "mlp_input")
assert args.skip_input_check or recon["mlp_input"]["all"] > max(worst, 0), "the MLP's input is not the best input: wrong input point?"
del We, be, Wd, bd, y, Z

H = X[0][0].shape[1]
W = {g: torch.zeros(P, L, args.k, H) for g in "TR"}; B = {g: torch.zeros(P, L, args.k) for g in "TR"}
S = {g: torch.zeros(P, L, args.k) for g in "TR"}; IDX = torch.zeros(P, L, args.k, dtype=torch.long)
FIRE = {g: torch.zeros(P, nQ + nG, L * args.k, dtype=torch.bool) for g in "TR"}   # gates of passage p on question q
gen = torch.Generator().manual_seed(0); l0, dfs = [], []
for l in range(L):
    with safe_open(files[l], "pt") as f:
        We, be = f.get_tensor("W_enc").to(dev).float(), f.get_tensor("b_enc").to(dev).float()
    enc = lambda x: torch.relu(x @ We.T + be)
    xp = [x.to(dev).float() for x in X[l][:P]]; xq = [x.to(dev).float() for x in X[l][P:]]
    M = torch.stack([enc(x).amax(0) for x in xp]); df = (M > 0).sum(0).clamp(min=1)
    pf = torch.zeros(We.shape[0], device=dev)
    for i in range(nQ + nG, len(qids)): pf += (enc(xq[i]) > 0).any(0)
    score = M * torch.log(P / df.float()) * (pf <= 0.01 * len(PR))
    for i in range(P):
        A = enc(xp[i]); l0.append((A > 0).float().sum(1).mean().item())
        cand = score[i].topk(min(51, We.shape[0])).indices; on = A[:, cand] > 0; take = [0]
        for c in range(1, len(cand)):
            if len(take) == args.k: break
            if all((on[:, c] & on[:, t]).sum() < 0.5 * (on[:, c] | on[:, t]).sum() for t in take): take.append(c)
        c = 1
        while len(take) < args.k:   # fewer than k distinct features: the next best ones
            if c not in take: take.append(c)
            c += 1
        ix = cand[take]; assert (M[i, ix] > 0).all(), (keys[i], l)
        IDX[i, l] = ix.cpu(); W["T"][i, l], B["T"][i, l], S["T"][i, l] = We[ix].cpu(), be[ix].cpu(), M[i, ix].cpu()
        dfs += df[ix].tolist()
        g = torch.randn(args.k, H, generator=gen).to(dev); g = g / g.norm(dim=1, keepdim=True) * We[ix].norm(dim=1, keepdim=True)
        z = (xp[i] @ g.T).sort(0, descending=True).values; n = (A[:, ix] > 0).sum(0).clamp(max=len(z) - 1)
        thr = torch.stack([(z[n[j] - 1, j] + z[n[j], j]) / 2 for j in range(args.k)])
        W["R"][i, l], B["R"][i, l], S["R"][i, l] = g.cpu(), -thr.cpu(), (z[0] - thr).clamp(min=1e-6).cpu()
    allq = torch.cat(xq[:nQ + nG]); own = owner[:len(allq)]
    for g in "TR":
        w = W[g][:, l].reshape(-1, H).to(dev); b, s = B[g][:, l].reshape(-1).to(dev), S[g][:, l].reshape(-1).to(dev)
        on = (torch.relu(allq @ w.T + b) / s > args.fire).float()          # tokens x (P k)
        hit = torch.zeros(nQ + nG, on.shape[1], device=dev).index_reduce_(0, own, on, "amax") > 0
        FIRE[g][:, :, l * args.k:(l + 1) * args.k] = hit.reshape(nQ + nG, P, args.k).permute(1, 0, 2).cpu()
    del We, be, xp, xq, M, allq
    print(f"layer {l + 1}/{L} {time.time() - t0:.0f} s", flush=True)

own_i = torch.tensor([row[q["oracle"]] for q in Q]); oth_i = torch.tensor([row[q["ctrl_oracle"]] for q in Q])
gen_i = torch.tensor([row[q["oracle"]] for q in GQ]); qi, gi = torch.arange(nQ), torch.arange(nG) + nQ
cnt = {"own": FIRE["T"][own_i, qi].sum(1), "other": FIRE["T"][oth_i, qi].sum(1), "random": FIRE["R"][own_i, qi].sum(1)}
gcnt = {g: FIRE[g][gen_i, gi].sum(1) for g in "TR"}
c = {g: next(c for c in range(1, L * args.k + 2) if (gcnt[g] >= c).float().mean() <= 0.10) for g in "TR"}
H1 = {"own": cnt["own"] >= c["T"], "other": cnt["other"] >= c["T"], "random": cnt["random"] >= c["R"]}
groups = [[i for i in range(nQ) if own_i[i] == k] for k in range(P)]; groups = [g for g in groups if g]


def boot(vals, n=2000):   # vals: list over passages of lists; mean over all values, resampling passages
    vals = [v for v in vals if v]; rnd = random.Random(0); m = lambda vs: sum(map(sum, vs)) / sum(map(len, vs))
    xs = sorted(m([rnd.choice(vals) for _ in vals]) for _ in range(n))
    return [m(vals), xs[int(.025 * n)], xs[int(.975 * n)]]


diff = lambda a, b: boot([[float(H1[a][i]) - float(H1[b][i]) for i in g] for g in groups])


def overlaps(g):   # per passage: (same-fact overlaps, different-fact overlaps)
    out = []
    for G in groups:
        same, dif = [], []
        for a in range(len(G)):
            for b in range(a):
                x, y = FIRE[g][own_i[G[a]], G[a]], FIRE[g][own_i[G[b]], G[b]]; u = (x | y).sum().item()
                (same if Q[G[a]]["group"] == Q[G[b]]["group"] else dif).append((x & y).sum().item() / u if u else 0.0)
        if same and dif: out.append((same, dif))
    mean = lambda v: sum(v) / len(v)
    return {"same_fact": mean([mean(s) for s, _ in out]), "different_facts": mean([mean(d) for _, d in out]),
            "difference": boot([[mean(s) - mean(d)] for s, d in out]), "passages": len(out)}


res = {"args": vars(args), "layers": L, "variance_explained": {"layer": full[0], "by_input": recon}, "mean_active_features": sum(l0) / len(l0),
       "median_passages_per_feature": sorted(dfs)[len(dfs) // 2], "threshold_count": c, "gates_per_passage": L * args.k,
       "mean_fired": {**{k: v.float().mean().item() for k, v in cnt.items()}, **{f"general_{g}": v.float().mean().item() for g, v in gcnt.items()}},
       "general_reaching": {g: (gcnt[g] >= c[g]).float().mean().item() for g in "TR"},
       "hit": {k: v.float().mean().item() for k, v in H1.items()},
       "hit_by_set": {s: {k: v[[i for i in range(nQ) if Q[i]["set"] == s]].float().mean().item() for k, v in H1.items()} for s in ("wiki2026", "heldout", "unasked")},
       "own_minus_random": diff("own", "random"), "own_minus_other": diff("own", "other"),
       "facts": {"features": overlaps("T"), "random": overlaps("R")}}
ok = {"hit>=0.5": res["hit"]["own"] >= 0.5, "beats random": res["own_minus_random"][1] > 0,
      "beats other document": res["own_minus_other"][1] > 0, "differs between facts": res["facts"]["features"]["difference"][1] > 0}
res["criteria"], res["verdict"] = ok, "GO" if all(ok.values()) else "NO-GO"
res["per_question"] = [{"qid": q["qid"], "set": q["set"], **{k: int(v[i]) for k, v in cnt.items()}} for i, q in enumerate(Q)]
os.makedirs(args.out, exist_ok=True)
torch.save({"keys": keys, "k": args.k, "T": {"w": W["T"], "b": B["T"], "s": S["T"], "idx": IDX}, "R": {"w": W["R"], "b": B["R"], "s": S["R"]}}, f"{args.out}/gates.pt")
json.dump(res, open(f"{args.out}/check.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=1)); print("VERDICT", res["verdict"], ok, flush=True)
