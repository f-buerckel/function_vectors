"""Experiment 26c: training with protection terms. One passage at a time; what is trained is either
  vectors (exp26b_train.py's: one per layer, all layers, every position, AdamW from zero) with the passage's frozen
  LoRA active (--lora_store), or
  a LoRA (--lora_init: PRAG's starting weights for control C, or experiment 26's PRAG LoRA per passage for C').

Every step: one training example of pairs 1-10 (or the passage-text example), plus --n_g general and --n_q extra
protection questions, in one padded forward pass:
  L = L_example + lam_g * mean_j KL_G(j) + lam_q * mean_k KL_Q(k)
  L_example   experiment 26's losses: kd = KL(teacher with passage || student) at the teacher's answer tokens plus
              cross-entropy on the end token (mean over these positions); the passage-text example (kd_text) =
              cross-entropy on every passage token after the first, or with --text_kl the KL to the protection
              teacher at every passage token after the first;
  KL_G, KL_Q  KL(protection teacher || student) at the protection teacher's own answer tokens (exp26c_teacher.py)
              plus cross-entropy on the end token, mean over these positions.
Protection teacher: the same model with the passage's LoRA and without vectors (for a trained LoRA: its starting
state); its log-probabilities are computed per passage before training. Protection questions cycle through the
passage's 20 (fixed order): step s uses questions s*n .. s*n+n-1 (mod 20).
Saves vectors as <out>/ep<k>/vectors.pt (exp20_eval.py / exp26b_eval.py format) or LoRAs as <out>/ep<k>/<key>/.
Usage: python exp26c_train.py --train train_q10.json --loss kd_text --teacher teacher_q10.json --lora_store <dir>
       --protect protect.json --protect_teacher teacher_protect.json --lam_g 1 --lam_q 1 --snaps 10 20 --out <dir>"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt_template import get_prompt
from exp20_common import check_lora_keys

p = argparse.ArgumentParser()
p.add_argument("--train", required=True); p.add_argument("--loss", required=True, choices=["kd", "kd_text"])
p.add_argument("--teacher", required=True, help="exp26_teacher.py output (the unchanged model with the passage)")
p.add_argument("--text_kl", action="store_true", help="add the passage-text example with KL to the protection teacher (use with --loss kd)")
p.add_argument("--lora_store", help="frozen per-passage LoRAs <dir>/<key>/: train vectors")
p.add_argument("--lora_init", help="train a LoRA from <dir>/<key>/ if it exists, else from <dir> (one adapter for all)")
p.add_argument("--protect"); p.add_argument("--protect_teacher")
p.add_argument("--lam_g", type=float, default=0.0); p.add_argument("--lam_q", type=float, default=0.0)
p.add_argument("--n_g", type=int, default=2); p.add_argument("--n_q", type=int, default=2)
p.add_argument("--lr", type=float, required=True); p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--keys_from"); p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)
assert bool(args.lora_store) != bool(args.lora_init), "either --lora_store (vectors) or --lora_init (LoRA)"
assert not (args.text_kl and args.loss == "kd_text"), "--text_kl replaces the passage-text cross-entropy: use --loss kd"
PROT = args.lam_g > 0 or args.lam_q > 0
assert not (PROT or args.text_kl) or (args.protect and args.protect_teacher), "protection needs --protect and --protect_teacher"
VEC = bool(args.lora_store)
done = f"{args.out}/ep{max(args.snaps)}/vectors.pt" if VEC else f"{args.out}/train.json"
assert not os.path.exists(done), "output exists"

data = json.load(open(args.train)); kdt = json.load(open(args.teacher))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
prot = json.load(open(args.protect_teacher)) if (PROT or args.text_kl) else None
if prot:
    pq = json.load(open(args.protect))
    for k in keys:   # the teacher answered exactly the prepared questions
        assert [x["question"] for x in prot[k]["general"]] == pq[k]["general"], k
        assert [x["question"] for x in prot[k]["extra"]] == [e["question"] for e in pq[k]["extra"]], k
tok = AutoTokenizer.from_pretrained(args.model)
_tpl = tok.apply_chat_template
tok.apply_chat_template = lambda m, **kw: _tpl(m, **{"enable_thinking": False, **kw})
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
for w in model.parameters(): w.requires_grad_(False)
dev = model.device
END = tok.convert_tokens_to_ids("<|im_end|>")
layers = list(range(model.config.num_hidden_layers)); H = model.config.hidden_size


def no_blank(ids):
    assert tok.decode(ids[-1:]).strip() == "" and tok.decode(ids[-2:-1]).strip() == "is", tok.decode(ids[-5:])
    return ids[:-1]


def answer_ex(question, ans):   # (ids, labels): prompt without passage and blank, then ans + end token; loss on ans + end
    pre = no_blank(get_prompt(tok, question, None, None))
    return pre + ans + [END], [-100] * len(pre) + ans + [END], len(pre)


def logprobs(ids, lo, hi):   # current model's log-probabilities predicting tokens lo..hi-1 of ids (positions lo-1..hi-2)
    with torch.no_grad():
        hid = model.model(input_ids=torch.tensor([ids], device=dev))[0][0, lo - 1:hi - 1]
        return model.lm_head(hid).float().log_softmax(-1).half()


# training examples per passage: dicts {ids, lab, kind, teach}; kd teacher = the unchanged model with the passage (no LoRA)
exs, t0 = {}, time.time()
for k in keys:
    ex = []
    assert [t["question"] for t in kdt[k]] == [qa["question"] for qa in data[k]["qa"]], k
    for j, qa in enumerate(data[k]["qa"]):
        ans = kdt[k][j]["tokens"]; assert ans, (k, j)
        ids, lab, _ = answer_ex(qa["question"], ans)
        tpre = no_blank(get_prompt(tok, qa["question"], [data[k]["passage"]], None))
        ex.append({"ids": ids, "lab": lab, "kind": "kd", "teach": logprobs(tpre + ans, len(tpre), len(tpre) + len(ans)).cpu()})
    if args.loss == "kd_text" or args.text_kl:
        pids = tok(data[k]["passage"], add_special_tokens=False).input_ids
        ex.append({"ids": pids, "lab": [-100] + pids[1:], "kind": "text_kl" if args.text_kl else "text_ce", "teach": None})
    exs[k] = ex
print(f"{len(keys)} passages, {len(exs[keys[0]])} examples per passage ({time.time() - t0:.0f} s for the kd teacher)", flush=True)


def seq_loss(logq, lab_next, e):
    """logq: student log-probabilities at the loss positions; lab_next: the tokens they predict."""
    ce = -logq.gather(1, lab_next[:, None]).squeeze(1)
    if e["kind"] == "text_ce": return ce.mean()
    logp = e["teach"].to(dev).float()
    if e["kind"] == "text_kl":
        assert logp.shape[0] == logq.shape[0]
        return (logp.exp() * (logp - logq)).sum(-1).mean()
    assert logp.shape[0] == logq.shape[0] - 1 and lab_next[-1] == END, (logp.shape, logq.shape)
    kl = (logp.exp() * (logp - logq[:-1])).sum(-1)
    return torch.cat([kl, ce[-1:]]).mean()


def batch_loss(seqs):
    """seqs: list of (example, weight); one padded forward pass; returns the weighted sum and the per-part values."""
    T = max(len(e["ids"]) for e, _ in seqs)
    ids = torch.tensor([e["ids"] + [0] * (T - len(e["ids"])) for e, _ in seqs], device=dev)
    mask = torch.tensor([[1] * len(e["ids"]) + [0] * (T - len(e["ids"])) for e, _ in seqs], device=dev)
    hid = model.model(input_ids=ids, attention_mask=mask)[0]
    total, parts = 0, []
    for b, (e, w) in enumerate(seqs):
        lab = torch.tensor(e["lab"], device=dev)
        pos = (lab[1:] != -100).nonzero().squeeze(1)
        logq = model.lm_head(hid[b, pos]).float().log_softmax(-1)
        l = seq_loss(logq, lab[pos + 1], e)
        total = total + w * l; parts.append(l.item())
    return total, parts


class Vectors:   # exp26b_train.py's
    def __init__(self):
        self.v = torch.nn.Parameter(torch.zeros(1, len(layers), H, device=dev, dtype=torch.float32))
        self.handles = [model.model.layers[l].register_forward_hook(self.hook(i)) for i, l in enumerate(layers)]

    def hook(self, i):
        def f(module, inputs, output):
            if not isinstance(output, tuple): return output + self.v[:, i].unsqueeze(1).to(output.dtype)
            return (output[0] + self.v[:, i].unsqueeze(1).to(output[0].dtype),) + tuple(output[1:])
        return f

    def remove(self):
        for h in self.handles: h.remove()


out = {e: torch.zeros(len(keys), len(layers), H) for e in args.snaps} if VEC else None
log, t0 = {}, time.time()
for q, k in enumerate(keys):
    if VEC:
        path = os.path.join(args.lora_store, k); check_lora_keys(path)
        pm = PeftModel.from_pretrained(model, path, is_trainable=False)
        assert not any(w.requires_grad for w in pm.parameters())
    else:
        path = os.path.join(args.lora_init, k) if os.path.isdir(os.path.join(args.lora_init, k)) else args.lora_init
        check_lora_keys(path)
        pm = PeftModel.from_pretrained(model, path, is_trainable=True)
        trainable = [w for w in pm.parameters() if w.requires_grad]
        assert trainable and all(w.dtype == torch.float32 for w in trainable), {w.dtype for w in trainable}
    # protection examples with the teacher = the model as it is now (LoRA at its starting state, no vectors)
    G, Qx = [], []
    if prot:
        for src, lst in (("general", G), ("extra", Qx)):
            for x in prot[k][src]:
                ids, lab, n = answer_ex(x["question"], x["tokens"])
                lst.append({"ids": ids, "lab": lab, "kind": "kd", "teach": logprobs(ids, n, n + len(x["tokens"])).cpu() if x["tokens"] else torch.zeros(0, 1)})
        for e in exs[k]:
            if e["kind"] == "text_kl": e["teach"] = logprobs(e["ids"], 1, len(e["ids"])).cpu()
    if q == 0 and VEC:   # PRAG's nested-key bug loads LoRAs without effect: the LoRA must change the first example's loss
        with torch.no_grad():
            with pm.disable_adapter(): before = batch_loss([(exs[k][0], 1)])[0].item()
            after = batch_loss([(exs[k][0], 1)])[0].item()
        assert abs(after - before) > 1e-4, f"the LoRA of {k} changes nothing ({before} {after})"
        print(f"LoRA check on {k}: first example loss without / with LoRA {before:.3f} / {after:.3f}", flush=True)
    if VEC:
        vec = Vectors(); params = [vec.v]
    else:
        params = trainable
    opt = torch.optim.AdamW(params, lr=args.lr)
    step, first, last = 0, None, None
    for epoch in range(1, max(args.snaps) + 1):
        for e in exs[k]:
            seqs = [(e, 1.0)]
            if args.lam_g > 0: seqs += [(G[(step * args.n_g + i) % len(G)], args.lam_g / args.n_g) for i in range(args.n_g)]
            if args.lam_q > 0: seqs += [(Qx[(step * args.n_q + i) % len(Qx)], args.lam_q / args.n_q) for i in range(args.n_q)]
            loss, parts = batch_loss(seqs)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if first is None: first = parts
            last = parts
        if epoch in args.snaps:
            if VEC: out[epoch][q] = vec.v.detach().float().cpu()[0]
            else:
                d = f"{args.out}/ep{epoch}/{k}"; pm.save_pretrained(d); check_lora_keys(d)
    if VEC: vec.remove()
    for e in exs[k]:
        if e["kind"] == "text_kl": e["teach"] = None   # 60 MB per passage on the CPU
    model = pm.unload()
    log[k] = {"steps": step, "first_step_parts": first, "last_step_parts": last}
    print(f"{q + 1}/{len(keys)} {k}: {step} steps, loss parts (example, protection...) first {[round(x, 3) for x in first]} "
          f"last {[round(x, 4) for x in last]} ({time.time() - t0:.0f} s)", flush=True)
if VEC:
    for e, v in out.items():
        os.makedirs(f"{args.out}/ep{e}", exist_ok=True)
        torch.save({"keys": keys, "layers": layers, "v": v, "args": vars(args)}, f"{args.out}/ep{e}/vectors.pt")
        print(f"epoch {e}: largest value {v.abs().max():.4f}, mean norm per layer vector {v.norm(dim=-1).mean():.3f}", flush=True)
os.makedirs(args.out, exist_ok=True)
json.dump({"args": vars(args), "passages": len(keys), "seconds": time.time() - t0, "per_passage": log,
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
