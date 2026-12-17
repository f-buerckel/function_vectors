"""Experiment 27, shared code: the four per-passage memory formats, their forward pass and greedy answering.

Formats (one item per passage, all 36 layers; nothing merged across passages):
  V  one vector per layer, added to the layer's output (residual stream) at every position (exp 26's vectors)
  S  the same vectors, added only from the first token of "The answer is" on (and at every generated token);
     on sequences without that span (the passage text) at every position
  G  vector v_l, gate direction w_l and bias b_l per layer: adds sigmoid(w_l . rms(h_t) + b_l) * v_l, where h_t is the
     layer's output at token t before anything is added, RMS-normalised without a learned scale
  K  prefix: k key/value slots per layer that every token attends to besides its context. Stored as the attention's
     keys after k-norm and rotation (and values), entered as a cache in front of the sequence, whose positions then
     start at k. Initialised from the model's own keys/values for a fixed neutral string (the same for every passage).
Parameters are float32 (AdamW); they are cast to the model's dtype where they enter.
`Mem.load(params)` swaps in one passage's item without re-registering hooks."""
import torch

NEUTRAL = "Note: the following is general information."   # K's initialisation: its first k tokens


def answer_start(tok, ids):
    """Index of the first token of the final "The answer is" in ids (the prompt without the trailing blank)."""
    for n in range(2, 16):
        if "The answer is" in tok.decode(ids[-n:]): return len(ids) - n
    raise AssertionError(f"no 'The answer is' at the end: {tok.decode(ids[-20:])!r}")


def kv_of(cache, l):   # transformers 4.51 (key_cache lists) and >= 4.56 (layers)
    if hasattr(cache, "layers"): return cache.layers[l].keys, cache.layers[l].values
    return cache.key_cache[l], cache.value_cache[l]


class Mem:
    def __init__(self, model, tok, kind, k=4):
        assert kind in ("V", "S", "G", "K"), kind
        self.model, self.kind, self.k = model, kind, k
        cfg = model.config; L, H = cfg.num_hidden_layers, cfg.hidden_size
        dev = model.device
        self.L, self.start, self.handles = L, None, []
        z = lambda *s: torch.nn.Parameter(torch.zeros(*s, device=dev, dtype=torch.float32))
        if kind in ("V", "S", "G"):
            self.p = {"v": z(L, H)}
            if kind == "G": self.p.update(w=z(L, H), b=z(L))
            self.handles = [model.model.layers[l].register_forward_hook(self.hook(l)) for l in range(L)]
        else:
            ids = tok(NEUTRAL, add_special_tokens=False).input_ids[:k]; assert len(ids) == k
            with torch.no_grad():
                c = model.model(input_ids=torch.tensor([ids], device=dev), use_cache=True).past_key_values
            kk = torch.stack([kv_of(c, l)[0][0] for l in range(L)]).float()   # L x heads_kv x k x head_dim
            vv = torch.stack([kv_of(c, l)[1][0] for l in range(L)]).float()
            self.p = {"k": torch.nn.Parameter(kk), "v": torch.nn.Parameter(vv)}
        self.init = {n: x.detach().clone() for n, x in self.p.items()}

    def params(self): return list(self.p.values())

    def reset(self):
        with torch.no_grad():
            for n, x in self.p.items(): x.copy_(self.init[n])

    def load(self, d):   # d: {name: tensor} of one passage
        with torch.no_grad():
            for n, x in self.p.items(): x.copy_(d[n].to(x.device))

    def state(self): return {n: x.detach().float().cpu().clone() for n, x in self.p.items()}

    def remove(self):
        for h in self.handles: h.remove()
        self.handles = []

    def hook(self, l):
        def f(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            v = self.p["v"][l]
            if self.kind == "G":
                hf = h.float()
                g = torch.sigmoid((hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)) @ self.p["w"][l] + self.p["b"][l])
                d = g.unsqueeze(-1) * v
            elif self.kind == "S" and self.start is not None and h.shape[1] > 1:
                pos = torch.arange(h.shape[1], device=h.device)
                d = (pos[None, :] >= self.start[:, None].to(h.device)).float().unsqueeze(-1) * v
            else:
                d = v
            h = h + d.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return f

    def cache(self, B):
        from transformers import DynamicCache
        c, dt = DynamicCache(), self.model.dtype
        for l in range(self.L):
            c.update(self.p["k"][l].to(dt)[None].expand(B, -1, -1, -1), self.p["v"][l].to(dt)[None].expand(B, -1, -1, -1), l)
        return c

    def run(self, ids, mask=None, starts=None, cache=None):
        """Hidden states of the last layer for ids (B x T) and the cache. starts: S's span start per row (None = every
        position). cache: continue from an earlier call's cache (answering token by token)."""
        B, T = ids.shape
        if mask is None: mask = torch.ones_like(ids)
        self.start = None if starts is None else torch.as_tensor(starts, device=ids.device)
        if self.kind == "K":
            if cache is None: cache = self.cache(B)
            mask = torch.cat([torch.ones(B, cache.get_seq_length(), dtype=mask.dtype, device=mask.device), mask], 1)
        elif cache is not None:
            mask = torch.cat([torch.ones(B, cache.get_seq_length(), dtype=mask.dtype, device=mask.device), mask], 1)
        out = self.model.model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True)
        self.start = None
        return out[0], out.past_key_values


def greedy(mem, tok, ids, max_new, eos, start=None):
    """Greedy answer to one prompt (list of ids) with the loaded item: up to max_new tokens, stops at an eos token
    (as HF generate with num_beams=1, do_sample=False). Returns the text without special tokens."""
    dev = mem.model.device
    with torch.no_grad():
        h, c = mem.run(torch.tensor([ids], device=dev), starts=None if start is None else [start])
        out = []
        for _ in range(max_new):
            t = mem.model.lm_head(h[:, -1]).argmax(-1).item()
            if t in eos: break
            out.append(t)
            if len(out) == max_new: break
            h, c = mem.run(torch.tensor([[t]], device=dev), cache=c)
    return tok.decode(out, skip_special_tokens=True)
