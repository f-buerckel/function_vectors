"""Experiment 29, shared code: several passages' items combined at answer time, answered in batches.

Items (all trained earlier, nothing is trained here), stacked over the 81 passages:
  G  exp 27's gated vectors: per layer v, w, b; one item adds sigmoid(z) v with z = w . rms(h_t) + b
  S  exp 27's span vectors: per layer v, added from the first token of "The answer is" on and at every generated token
  L  a PEFT LoRA per passage (exp 26's PRAG LoRA, exp 26c's C): added here by forward hooks on the target linear
     layers, delta = scaling * B A x per item, in float32 and added to the layer's bfloat16 output (as PEFT does)
Each row of a batch has its own set of n items (index tensor B x n, -1 = empty slot) and its own combination:
  G modes: sum    sum_i sigmoid(z_i) v_i
           mean   (1/n) sum_i sigmoid(z_i) v_i
           argmax per token and layer only the item with the largest z, with its sigmoid
           soft0  sum_i a_i v_i, a_i = exp(z_i) / (1 + sum_j exp(z_j))  (softmax over the items and a null option with
                  logit 0, temperature 1; with one item this is exactly sigmoid(z))
  S and L: fixed weights per row and item (sum: 1, mean: 1/n, bm25: score / sum of scores, top1: one-hot)
Answering: left-padded batches with position ids from the attention mask (as HF generate), greedy, up to max_new
tokens, a row stops at an end token. The equivalence checks against experiments 26/27's one-at-a-time answering are in
exp29_check.py."""
import json, os
import torch
from safetensors.torch import load_file

MODES_G = ("sum", "mean", "argmax", "soft0")


def answer_start(tok, ids):   # exp27_common's
    for n in range(2, 16):
        if "The answer is" in tok.decode(ids[-n:]): return len(ids) - n
    raise AssertionError(f"no 'The answer is' at the end: {tok.decode(ids[-20:])!r}")


class Mix:
    """kind 'G', 'S', 'L' or 'none'. set_batch(idx, weights=None, mode=None, starts=None) before each batch."""

    def __init__(self, model, kind, store=None, keys=None):
        self.model, self.kind, self.handles = model, kind, []
        self.idx = self.wt = self.mode = self.start = None
        dev = model.device
        if kind in ("G", "S"):
            st = torch.load(os.path.join(store, "mem.pt"))
            assert st["kind"] == kind, (st["kind"], kind)
            self.keys = list(st["keys"])
            self.P = {n: x.to(dev).float() for n, x in st["params"].items()}   # passages x L x H (b: passages x L)
            self.handles = [model.model.layers[l].register_forward_hook(self.vec_hook(l)) for l in range(model.config.num_hidden_layers)]
        elif kind == "L":
            self.keys = list(keys)
            cfg = json.load(open(os.path.join(store, self.keys[0], "adapter_config.json")))
            assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("fan_in_fan_out"), cfg
            self.scaling = cfg["lora_alpha"] / cfg["r"]
            A, Bm = {}, {}
            for k in self.keys:
                sd = load_file(os.path.join(store, k, "adapter_model.safetensors"))
                c = json.load(open(os.path.join(store, k, "adapter_config.json")))
                assert (c["r"], c["lora_alpha"]) == (cfg["r"], cfg["lora_alpha"]), (k, c)
                for name, x in sd.items():
                    # PEFT's saved names: base_model.model.<module>.lora_A.weight; a doubly nested prefix (PRAG's
                    # encode.py bug) would not resolve below and fails loudly instead of being ignored
                    assert name.startswith("base_model.model.") and name.endswith((".lora_A.weight", ".lora_B.weight")), name
                    mod = name[len("base_model.model."):].rsplit(".lora_", 1)[0]
                    (A if ".lora_A." in name else Bm).setdefault(mod, []).append(x.float())
            assert A.keys() == Bm.keys() and all(len(A[m]) == len(self.keys) for m in A), "adapters differ in modules"
            self.A = {m: torch.stack(v).to(dev) for m, v in A.items()}    # passages x r x in
            self.B = {m: torch.stack(v).to(dev) for m, v in Bm.items()}   # passages x out x r
            for m in self.A:
                lin = model.get_submodule(m)   # raises if the name does not resolve
                assert self.A[m].shape[2] == lin.in_features and self.B[m].shape[1] == lin.out_features, m
                self.handles.append(lin.register_forward_hook(self.lora_hook(m)))
            self.n_modules = len(self.A)
        else:
            self.keys = []
        self.row = {k: i for i, k in enumerate(self.keys)}

    def remove(self):
        for h in self.handles: h.remove()
        self.handles = []

    def set_batch(self, sets, weights=None, mode=None, starts=None):
        """sets: list (rows) of lists of passage keys (may be empty); weights: same shape (S, L); mode: G's mode;
        starts: S's span start per row in the padded sequence."""
        dev = self.model.device
        n = max(1, max(len(s) for s in sets))
        self.idx = torch.tensor([[self.row[k] for k in s] + [-1] * (n - len(s)) for s in sets], device=dev)
        self.valid = self.idx >= 0
        self.gi = self.idx.clamp(min=0)
        if weights is not None:
            self.wt = torch.tensor([list(w) + [0.0] * (n - len(w)) for w in weights], device=dev, dtype=torch.float32)
        else:
            self.wt = None
        self.mode = mode
        self.start = None if starts is None else torch.tensor(starts, device=dev)
        if self.kind == "G": assert mode in MODES_G, mode
        if self.kind in ("S", "L"): assert self.wt is not None

    def vec_hook(self, l):
        def f(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            if not self.valid.any(): return output
            v = self.P["v"][self.gi, l] * self.valid[..., None]   # B x n x H
            if self.kind == "G":
                hf = h.float()
                hn = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
                z = torch.einsum("bth,bnh->btn", hn, self.P["w"][self.gi, l]) + self.P["b"][self.gi, l][:, None, :]
                z = z.masked_fill(~self.valid[:, None, :], float("-inf"))
                if self.mode in ("sum", "mean"):
                    a = torch.sigmoid(z)
                    if self.mode == "mean": a = a / self.valid.sum(1).clamp(min=1)[:, None, None]
                elif self.mode == "argmax":
                    a = torch.sigmoid(z) * torch.nn.functional.one_hot(z.argmax(-1), z.shape[-1])
                else:   # soft0: softmax over [z_1..z_n, 0], the null option dropped
                    zz = torch.cat([z, torch.zeros_like(z[..., :1])], -1)
                    a = torch.softmax(zz, -1)[..., :-1]
                d = torch.einsum("btn,bnh->bth", a, v)
            else:   # S
                d = torch.einsum("bn,bnh->bh", self.wt, v)[:, None, :].expand(-1, h.shape[1], -1)
                if self.start is not None and h.shape[1] > 1:
                    pos = torch.arange(h.shape[1], device=h.device)
                    d = d * (pos[None, :] >= self.start[:, None]).float()[..., None]
            h = h + d.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return f

    def lora_hook(self, m):
        def f(module, inputs, output):
            if not self.valid.any(): return output
            x = inputs[0].float()
            w = (self.wt * self.valid) * self.scaling                        # B x n
            xa = torch.einsum("bti,bnri->btnr", x, self.A[m][self.gi])        # B x T x n x r
            d = torch.einsum("btnr,bnor->bto", xa * w[:, None, :, None], self.B[m][self.gi])
            return (output.float() + d).to(output.dtype)
        return f


def greedy_batch(model, mix, prompts, max_new, eos, pad_id, sets=None, weights=None, mode=None, span=False, tok=None):
    """Greedy answers for a batch of prompts (lists of ids). Returns the generated token ids per row (without the end
    token), up to max_new."""
    dev = model.device
    B, T = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((B, T), pad_id, device=dev); mask = torch.zeros((B, T), dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, T - len(p):] = torch.tensor(p, device=dev); mask[i, T - len(p):] = 1
    starts = [T - len(p) + answer_start(tok, p) for p in prompts] if span else None
    mix.set_batch(sets if sets is not None else [[] for _ in prompts], weights, mode, starts)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    out = [[] for _ in range(B)]; done = torch.zeros(B, dtype=torch.bool, device=dev)
    with torch.no_grad():
        o = model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        h, cache = o[0], o.past_key_values
        last = pos[:, -1]
        for step in range(max_new):
            t = model.lm_head(h[:, -1]).argmax(-1)
            for i in range(B):
                if not done[i]:
                    if t[i].item() in eos: done[i] = True
                    else: out[i].append(t[i].item())
            if done.all() or step == max_new - 1: break
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], 1)
            last = last + 1
            o = model.model(input_ids=t[:, None], attention_mask=mask, position_ids=last[:, None], past_key_values=cache, use_cache=True)
            h, cache = o[0], o.past_key_values
    return out
