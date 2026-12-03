"""
Sparse execution of a UnifiedLM block whose address is k-sparse (scripts/model_pk.py ProductKeys / DenseTopK).

The dense path scatters the k-sparse address into (B, T, M) and runs kernel.py over all M cells, which stops
working beyond a few thousand cells. Here each sequence is re-indexed onto the cells it actually touches
(U <= T k, independent of M): r is scattered into (1, T, U), w and mu are gathered for those U cells, and the
unchanged Triton kernel runs over U. The result is exactly the dense-path result (cells never addressed in a
sequence contribute nothing to its read or its write), and gradients reach mu and w only on touched cells.
"""
import types

import torch
import torch.nn.functional as F

from kernel import unified_memory


def _sparse_forward(self, x):
    T = x.size(1)
    h = self.norm(x)
    u = self.conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
    ids, z = self.key.sparse(u)                                    # (B,T,k)
    zz = F.relu(z).square()
    r = zz / (self.log_eps.clamp(-10, 10).exp() + zz.sum(-1, keepdim=True))
    v = self.val(h)
    g = -self.log_rate.exp()
    w = self._w()
    ys = []
    for b in range(x.size(0)):
        cells, inv = ids[b].unique(return_inverse=True)            # (U,), (T,k)
        rl = r.new_zeros(1, T, cells.numel()).scatter_add(-1, inv[None], r[b:b + 1])
        wl = w[cells]
        q, fast = unified_memory(rl, v[b:b + 1], g, wl)
        ys.append(((q * wl).type_as(x) @ self.mu.weight[:, cells].t()) + fast.type_as(x))
    self.last_cells = ids.detach()
    return x + self.dropout(torch.cat(ys, 0))


def enable(model):
    for layer in model.layers:
        layer.forward = types.MethodType(_sparse_forward, layer)
    return model


def _static_forward(self, x):
    """Fast store off: y = sum_i r_i mu_i over the k addressed cells (a PKM-style read), gathered with embedding_bag."""
    B, T, _ = x.shape
    h = self.norm(x)
    u = self.conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
    ids, z = self.key.sparse(u)
    zz = F.relu(z).square()
    r = zz / (self.log_eps.clamp(-10, 10).exp() + zz.sum(-1, keepdim=True))
    k = ids.size(-1)
    y = F.embedding_bag(ids.reshape(-1, k), self.mu.weight.t(), per_sample_weights=r.reshape(-1, k).to(self.mu.weight.dtype),
                        mode="sum").view(B, T, -1)
    self.last_cells = ids.detach()
    return x + self.dropout(y.type_as(x))


def enable_static(model):
    for layer in model.layers:
        layer.forward = types.MethodType(_static_forward, layer)
    return model
