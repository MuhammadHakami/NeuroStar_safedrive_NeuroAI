"""Continuous-memory cell over the policy's per-frame tokens (4 Hz), after Sakana's Continuous Memory Machines (own implementation of the published design).

One tick per frame: the state queries the frame's tokens -> synapse -> short-term memory (last M ticks) -> one transformer block in which short-term and
long-term memory read each other -> one small model per neuron over its own history -> decaying pairwise synchronisation, which is the read-out.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class Read(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__(); self.h, self.q, self.k, self.v, self.o = heads, nn.Linear(d, d, False), nn.Linear(d, d, False), nn.Linear(d, d, False), nn.Linear(d, d, False)
    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        s = lambda x: x.view(x.shape[0], -1, self.h, x.shape[-1] // self.h).transpose(1, 2)
        return self.o(nn.functional.scaled_dot_product_attention(s(self.q(q)[:, None]), s(self.k(kv)), s(self.v(kv))).transpose(1, 2).flatten(1))


class Memory(nn.Module):
    """Pre-norm self-attention over [sink, long-term, short-term]; positions enter queries and keys only, the sink has no value."""
    def __init__(self, d: int, n: int, heads: int = 4):
        super().__init__(); self.h, self.n1, self.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d); self.sink = nn.Parameter(torch.zeros(1, 1, d)); self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, False) for _ in range(4)); self.ff = nn.Sequential(nn.Linear(d, d, False), nn.SiLU(), nn.Linear(d, d, False))
    def forward(self, x: Tensor) -> Tensor:
        x = torch.cat([self.sink.expand(len(x), -1, -1), x], 1); z = self.n1(x); s = lambda y: y.view(len(x), x.shape[1], self.h, -1).transpose(1, 2)
        v = self.v(z); v = torch.cat([torch.zeros_like(v[:, :1]), v[:, 1:]], 1)
        x = x + self.o(nn.functional.scaled_dot_product_attention(s(self.q(z + self.pos)), s(self.k(z + self.pos)), s(v)).transpose(1, 2).flatten(2))
        return (x + self.ff(self.n2(x)))[:, 1:]


class CMM(nn.Module):
    def __init__(self, d: int = 128, short: int = 16, long: int = 16):
        super().__init__(); self.d, self.M, self.L = d, short, long
        self.read, self.synapse = Read(d), nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Linear(d, d), nn.LayerNorm(d)); self.ltm0 = nn.Parameter(torch.randn(1, long, d) * 0.01)
        self.mem, self.ln, self.w = Memory(d, long + short), nn.LayerNorm(d), nn.Parameter(torch.randn(short, 2, d) * 0.02); self.no = nn.LayerNorm(d)
        self.register_buffer("pairs", torch.randperm(d * d, generator=torch.Generator().manual_seed(0))[:d]); self.rate = nn.Parameter(torch.rand(d)); self.out = nn.RMSNorm(d)
    def start(self, b: int):
        z = self.rate.new_zeros; return z(b, self.d), z(b, self.M, self.d), self.ltm0.expand(b, -1, -1), z(b, self.d), z(b, self.d), z(b, self.d)
    def forward(self, tokens: Tensor, state):
        z, stm, ltm, a, n, sync = state
        stm = torch.cat([stm[:, 1:], self.synapse(torch.cat([self.read(sync, tokens), z], -1))[:, None]], 1)
        x = self.mem(torch.cat([ltm, stm], 1)); ltm, s = self.ln(x[:, : self.L]), x[:, self.L:]
        z = self.no(nn.functional.glu(torch.einsum("bmd,mhd->bdh", s, self.w), -1).squeeze(-1))
        k = torch.exp(-self.rate.clamp(0, 15)); a, n = k * a + z[:, self.pairs // self.d] * z[:, self.pairs % self.d], k * n + 1; sync = self.out(a / n + 1e-8)
        return sync, (z, stm, ltm, a, n, sync)


if __name__ == "__main__":      # a model that must remember: was the cue, shown 20 ticks ago (outside the short-term memory), on or off?
    torch.manual_seed(0); m, head, emb = CMM(64, 8, 8), nn.Linear(64, 1), nn.Linear(2, 64); P = [*m.parameters(), *head.parameters(), *emb.parameters()]; opt = torch.optim.Adam(P, 3e-3)
    def run(b=64):
        cue = torch.randint(0, 2, (b,)).float(); st = m.start(b)
        for t in range(24): x = torch.zeros(b, 1, 2); x[:, 0, 0] = cue if t == 2 else 0.5; x[:, 0, 1] = float(t == 2); o, st = m(emb(x), st)
        return head(o)[:, 0], cue
    for i in range(300): o, c = run(128); l = nn.functional.binary_cross_entropy_with_logits(o, c); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(P, 1.0); opt.step()
    o, c = run(256); acc = ((o > 0) == (c > 0.5)).float().mean().item(); print("delayed recall accuracy", acc); assert acc > 0.95
