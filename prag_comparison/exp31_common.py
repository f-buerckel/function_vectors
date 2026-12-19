"""Experiment 31, shared code: smaller per-passage items that produce experiment 27's gated vectors (kind G).

Both kinds produce, per passage and layer l, a vector v_l, a gate direction w_l and a gate bias b_l, and add
sigmoid(w_l . rms(h_t) + b_l) * v_l to the layer's output at every position, exactly as G (exp27_common.Mem kind G,
whose hooks are reused: the produced tensors are put into mem.p before every forward pass).

  A  random projection, nothing shared is trained. Per passage a code z_v (d_v numbers), z_w (d_w numbers) and the 36
     biases b. v = T_v(z_v), w = T_w(z_w), with T a fixed orthogonal random embedding of R^d into R^(L*H) (Fastfood
     style, as in the intrinsic-dimension papers): pad z to N = 2^ceil(log2(L*H)) numbers, multiply by random signs,
     Walsh-Hadamard transform, permute, random signs, Walsh-Hadamard transform, keep the first L*H numbers, scale by
     sqrt(N/d). With that scale one unit change in every coordinate of z moves v by about one unit per coordinate,
     as one unit in G's v, so G's learning rate is a sensible start. T_v and T_w use torch seeds 0 and 1.
     z = 0, b = 0 at the start: v = w = 0, gate 0.5 (as G).
  C  learned decoder, shared over the training passages. Per passage a code z (d numbers, start N(0, 0.01^2) from a
     seed per passage). Shared: v_l = W2 gelu(W1 [z; e_l] + c1) + c2 (layer embedding e_l, 64 numbers; hidden 1024;
     W2, c2 start at zero, so v = 0 at the start), and the gate sigmoid(w_l . rms(h_t) + b_l + u_l . z) with shared
     w_l, b_l, u_l (all start at zero: gate 0.5). Per passage, the gate is G's with bias b_l + u_l . z.

`export` gives one passage's item as G's tensors {v, w, b}, which exp28_eval.py answers with unchanged."""
import math, zlib
import torch


def fwht(x):
    """Orthonormal Walsh-Hadamard transform over the last dimension (a power of 2)."""
    n = x.shape[-1]; h = 1; lead = x.shape[:-1]
    while h < n:
        y = x.reshape(*lead, n // (2 * h), 2, h)
        x = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(*lead, n)
        h *= 2
    return x / math.sqrt(n)


class Proj:
    """Fixed orthogonal random embedding R^d -> R^D (D = L*H), see kind A above."""
    def __init__(self, d, D, seed, dev):
        self.d, self.D = d, D
        self.N = 1 << (D - 1).bit_length()
        assert d <= self.N
        g = torch.Generator().manual_seed(seed)
        sign = lambda: (torch.randint(0, 2, (self.N,), generator=g) * 2 - 1).float().to(dev)
        self.s1, self.perm, self.s2 = sign(), torch.randperm(self.N, generator=g).to(dev), sign()
        self.scale = math.sqrt(self.N / d)

    def __call__(self, z):
        u = torch.zeros(self.N, device=z.device, dtype=torch.float32)
        u = torch.cat([z.float(), u[self.d:]])
        u = fwht(fwht(u * self.s1)[self.perm] * self.s2)
        return self.scale * u[:self.D]


class ItemA:
    """Kind A: per passage z_v, z_w, b; the projections are fixed."""
    kind = "A"

    def __init__(self, L, H, d_v, d_w, dev):
        self.L, self.H = L, H
        self.Tv, self.Tw = Proj(d_v, L * H, 0, dev), Proj(d_w, L * H, 1, dev)
        z = lambda n: torch.nn.Parameter(torch.zeros(n, device=dev, dtype=torch.float32))
        self.p = {"z_v": z(d_v), "z_w": z(d_w), "b": z(L)}

    def numbers(self): return sum(x.numel() for x in self.p.values())

    def params(self): return list(self.p.values())

    def reset(self, key=None):
        with torch.no_grad():
            for x in self.p.values(): x.zero_()

    def produce(self):
        return {"v": self.Tv(self.p["z_v"]).view(self.L, self.H), "w": self.Tw(self.p["z_w"]).view(self.L, self.H), "b": self.p["b"]}

    def state(self): return {n: x.detach().float().cpu().clone() for n, x in self.p.items()}


class SharedC(torch.nn.Module):
    """Kind C's shared part: decoder and gate."""
    def __init__(self, L, H, d, emb=64, hidden=1024):
        super().__init__()
        self.L, self.H, self.d = L, H, d
        self.e = torch.nn.Parameter(torch.randn(L, emb, generator=torch.Generator().manual_seed(0)))
        self.l1 = torch.nn.Linear(d + emb, hidden)
        self.l2 = torch.nn.Linear(hidden, H)
        torch.nn.init.zeros_(self.l2.weight); torch.nn.init.zeros_(self.l2.bias)
        self.w = torch.nn.Parameter(torch.zeros(L, H)); self.b = torch.nn.Parameter(torch.zeros(L))
        self.u = torch.nn.Parameter(torch.zeros(L, d))

    def produce(self, z):
        x = torch.cat([z.float()[None].expand(self.L, -1), self.e], -1)
        v = self.l2(torch.nn.functional.gelu(self.l1(x)))
        return {"v": v, "w": self.w, "b": self.b + self.u @ z.float()}


def z_init(key, d, dev):
    """Kind C: a passage's starting code, N(0, 0.01^2) from a seed that depends only on the passage key."""
    g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    return torch.nn.Parameter((0.01 * torch.randn(d, generator=g)).to(dev))


def export(produced):
    """G's tensors of one passage (float32, CPU) from produce()."""
    return {n: x.detach().float().cpu().clone() for n, x in produced.items()}
