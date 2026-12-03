"""
UnifiedLM with three-level product keys and top-k addressing (stage B variant; replaces only the address).

Each block's dense key layer K u + b (d -> M scores) is replaced by
    q = W_q u in R^{d_k},  split into q1, q2, q3 (d_k / 3 each)
    s(a, b, c) = q1 . C1[a] + q2 . C2[b] + q3 . C3[c]          M = m^3 cells, cell id a m^2 + b m + c
    keep the top-k cells; z = s - s_(k+1) (detached) on them, 0 elsewhere
and the block's unchanged code() turns z into r = relu(z)^2 / (eps + sum relu(z)^2).

Per level only the top (k + 1) sub-keys can contribute to the global top (k + 1): the score is a sum over
levels, so if (a, b, c) is in the global top-(k+1), at least k + 1 cells (a', b, c) with a' among the level-1
top-(k+1) score at least as high. The search over (k + 1)^3 candidates is therefore exact.
r is continuous in q and the sub-keys: a cell leaving the top-k has z -> 0 at that moment.

For now the k-sparse z is scattered into a dense (B, T, M) tensor so kernel.py, step() and the FP32 reference
run unchanged. On-chip: W_q (d x d_k) and 3 m (d_k / 3) sub-key values; DRAM: mu (M x d), w (M).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ModelArgs, UnifiedLM


class ProductKeys(nn.Module):
    """levels product-key levels, heads independent address heads sharing one cell table (k // heads cells each)."""

    def __init__(self, dim, m, k, dk, levels=3, heads=1, qnorm=0):
        super().__init__()
        assert dk % (levels * heads) == 0 and k % heads == 0
        self.m, self.k, self.dk, self.L, self.H, self.qnorm = m, k, dk, levels, heads, qnorm
        self.seg = dk // (levels * heads)
        self.query = nn.Linear(dim, dk, bias=False)
        self.sub = nn.Parameter(torch.empty(heads, levels, m, self.seg))
        self.out_features = m ** levels
        self.log_temp = nn.Parameter(torch.zeros(()))   # used with qnorm == 2 (cosine scores)

    def reset_sub(self, std=1.0):
        nn.init.normal_(self.sub, std=std)

    def sparse(self, u):
        B, T, _ = u.shape
        m, H, kk = self.m, self.H, self.k // self.H + 1
        q = self.query(u).float().view(B, T, H, self.L, self.seg)
        sub = self.sub.float()
        if self.qnorm:
            q = F.layer_norm(q, (self.seg,))
        if self.qnorm == 2:   # bounded scores: unit sub-keys, unit-variance query segments, learned scale
            sub = F.normalize(sub, dim=-1) * self.log_temp.clamp(-3, 3).exp()
        s = torch.einsum("bthlc,hlmc->bthlm", q, sub)                     # (B,T,H,L,m)
        v, i = s.topk(min(kk, m), dim=-1)
        cand, cid = v[..., 0, :], i[..., 0, :]
        for l in range(1, self.L):
            cand = (cand[..., :, None] + v[..., l, None, :]).flatten(-2)
            cid = (cid[..., :, None] * m + i[..., l, None, :]).flatten(-2)
        top, pos = cand.topk(kk, dim=-1)                                   # (B,T,H,kk)
        z = top[..., :-1] - top[..., -1:].detach()
        ids = cid.gather(-1, pos[..., :-1])
        return ids.flatten(-2), z.flatten(-2)                              # (B,T,k) cell ids, scores

    def forward(self, u):
        ids, z = self.sparse(u)
        out = torch.zeros(*u.shape[:2], self.out_features, device=u.device, dtype=z.dtype)
        return out.scatter_add(-1, ids, z)


class DenseTopK(nn.Module):
    """Ablation: the dense key layer, restricted to its top-k slots the same way (no product structure)."""

    def __init__(self, dim, M, k, rank=0):
        super().__init__()
        self.lin, self.k, self.out_features = nn.Linear(rank or dim, M), k, M
        self.down = nn.Linear(dim, rank, bias=False) if rank else None   # low-rank query: keys are M x rank
        self.zero_floor = True

    def forward(self, u):
        s = self.lin(u if self.down is None else self.down(u)).float()
        if not self.k or self.k + 1 >= self.out_features:   # no top-k: plain dense relu^2 scores
            return s
        ids, z = self._topk(s)
        return torch.zeros_like(s).scatter(-1, ids, z)

    def _topk(self, s):
        top, ids = s.topk(self.k + 1, dim=-1)
        thr = top[..., -1:].detach()
        if self.zero_floor:   # relu(s - max(0, s_(k+1))): identical to the dense relu when < k+1 scores are positive
            thr = thr.clamp(min=0)
        return ids[..., :-1], top[..., :-1] - thr

    def sparse(self, u):
        return self._topk(self.lin(u if self.down is None else self.down(u)).float())


def build_dense_topk(dim, n_layers, M, k, vocab_size, max_seq_len, prior=4.0, rank=0):
    model = UnifiedLM(ModelArgs(dim=dim, n_layers=n_layers, hidden_dim=M, vocab_size=vocab_size,
                                max_seq_len=max_seq_len, prior=prior))
    for layer in model.layers:
        old = layer.key
        layer.key = DenseTopK(dim, M, k, rank)
        if rank:
            nn.init.normal_(layer.key.down.weight, std=0.02)
            nn.init.normal_(layer.key.lin.weight, std=1 / math.sqrt(rank))
            nn.init.zeros_(layer.key.lin.bias)
        else:
            layer.key.lin.load_state_dict(old.state_dict())
    return model


def build(dim, n_layers, m, k, dk, vocab_size, max_seq_len, prior=4.0, sub_std=1.0, log_eps=0.0,
          levels=3, heads=1, qnorm=0):
    model = UnifiedLM(ModelArgs(dim=dim, n_layers=n_layers, hidden_dim=m ** levels, vocab_size=vocab_size,
                                max_seq_len=max_seq_len, prior=prior))
    for layer in model.layers:
        layer.key = ProductKeys(dim, m, k, dk, levels, heads, qnorm)
        nn.init.normal_(layer.key.query.weight, std=0.02)
        layer.key.reset_sub(sub_std)
        layer.log_eps.data.fill_(log_eps)
    return model


if __name__ == "__main__":   # quick checks: exact top-k, continuity, gradients reach every address parameter
    torch.manual_seed(0)
    pk = ProductKeys(32, 6, 4, 12)
    pk.reset_sub()
    u = torch.randn(2, 5, 32)
    z = pk(u)
    q = pk.query(u).view(2, 5, 3, 4)
    full = torch.einsum("btlc,lmc->btlm", q, pk.sub)
    dense = (full[..., 0, :, None, None] + full[..., 1, None, :, None] + full[..., 2, None, None, :]).flatten(-3)
    ref = (dense - dense.topk(5, -1).values[..., -1:]).clamp(min=0)
    print("exact top-k:", torch.allclose(z, ref, atol=1e-5))
    model = build(32, 2, 6, 4, 12, 64, 16)
    x = torch.randint(0, 64, (2, 16))
    model(x, x)
    model.last_loss.backward()
    names = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print("params without gradient:", names)
