"""Experiment 34 (option A), shared code: gates given by transcoder features (T) or matched random directions (R).

Per passage and layer, k fixed gates (experiment 32's gates.pt) read the MLP's input x_t at every token:
  a_j(t) = min(relu(w_j . x_t + b_j) / s_j, 2)       s_j = the gate's largest activation on the passage
and sum_j a_j(t) u_j is added to the MLP's output, where the transcoder's own features write. Only the k x 36 vectors u
are trained (start 0): 294,912 numbers per passage on Qwen3-8B with k = 2, as many as G and L1. For T the gates add only
the feature numbers (72 integers) to the store.

FMem has Mem's interface (exp27_common), so exp30_train.py and exp28_eval.py run unchanged; exp34_run.py puts it in
place of Mem. The stored item says kind "V" with k = 101 (T) or 102 (R), which is how it is recognised."""
import torch
import exp27_common

CODE = {"T": 101, "R": 102}
Plain = exp27_common.Mem


class FMem(Plain):
    def __init__(self, model, tok, code, gates=None, order=None):
        self.model, self.kind, self.k = model, "V", code
        self.L, self.start, dev = model.config.num_hidden_layers, None, model.device
        self.gates, self.order, self.n = gates, order, -1   # training: reset() moves on to the next passage of `order`
        k, H = (gates["w"].shape[2] if gates else 2), model.config.hidden_size
        self.p = {"u": torch.nn.Parameter(torch.zeros(self.L, k, H, device=dev, dtype=torch.float32))}
        self.g = {"w": torch.zeros(self.L, k, H, device=dev), "b": torch.zeros(self.L, k, device=dev), "s": torch.ones(self.L, k, device=dev)}
        self.handles = [model.model.layers[l].mlp.register_forward_hook(self.hook(l)) for l in range(self.L)]

    def hook(self, l):
        def f(module, inputs, output):
            a = (torch.relu(inputs[0].float() @ self.g["w"][l].T + self.g["b"][l]) / self.g["s"][l]).clamp(max=2.0)
            return output + (a @ self.p["u"][l]).to(output.dtype)
        return f

    def reset(self):
        self.n += 1
        with torch.no_grad():
            self.p["u"].zero_()
            for n, x in self.g.items(): x.copy_(self.gates[n][self.order[self.n]].to(x.device))

    def load(self, d):
        if d["u"].shape != self.p["u"].shape: raise ValueError((d["u"].shape, self.p["u"].shape))
        with torch.no_grad():
            self.p["u"].copy_(d["u"].to(self.p["u"].device))
            for n, x in self.g.items(): x.copy_(d[n].to(x.device))

    def state(self): return {n: x.detach().float().cpu().clone() for n, x in {**self.p, **self.g}.items()}
