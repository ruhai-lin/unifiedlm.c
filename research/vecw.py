"""
Per-channel prior strength for UnifiedLM (research variant). Each cell becomes a posterior mean under a diagonal
prior: cell i's prior strength is a vector w_i in R^d, shared by groups of d/H channels (H = 1 is model.py,
H = d a full vector).

    n_i(t)  = lam n_i(t-1) + r_{t-1,i}                       evidence, unchanged
    S_i(t)  = lam S_i(t-1) + r_{t-1,i} z_t                   context sum, unchanged (z = W_v h)
    v_ic(t) = (w_ic mu_ic + S_ic(t)) / (w_ic + n_i(t))       posterior mean per channel
    y_t     = sum_i r_ti v_i(t)

Every channel now weights the past differently, so kernel.py's T x T form (one weighting per block) no longer
applies. The kernels below are cell-centric scans: a program owns a tile of cells x channels of S in registers and
walks the sequence, fusing the evidence update, the state update, the posterior (static and context knowledge in
one expression) and the read. Nothing of size B x T x M x d is materialised.

Backward, with G(t) = dL/dS(t) direct = g_t r_t / (w + n_t) (g = dL/dy):
  scan     forward again carrying S and S' = dS/dlam: dr (read), dn, dw, dmu and dlam through S = sum_t <G, S'>;
  reverse  the adjoint Lam(t) = G(t) + lam Lam(t+1) gives dk_t = Lam z_t and dz_t = Lam^T k_t; n's adjoint
           Ln(t) = dn(t) + lam Ln(t+1) adds to dk and gives dlam through n = sum_t Ln(t) n(t-1).
The adjoint never needs S, so no state checkpoints are kept.

  install(model, groups)    give every block a (M, groups) prior strength, initialised from its scalar log_w
"""
import math
import types

import torch
import torch.nn as nn
import triton
import triton.language as tl

import os

# cells x channels per program and warps, per kernel (forward, backward scan, backward reverse)
TILES = {k: tuple(int(x) for x in os.environ.get(f"VECW_{k.upper()}", d).split(","))
         for k, d in (("fwd", "64,32,4"), ("scan", "64,32,4"), ("rev", "64,32,4"))}


@triton.jit
def _fwd_kernel(r_ptr, z_ptr, w_ptr, wmu_ptr, g_ptr, y_ptr, n_ptr, T, M, D, H,
                GS: tl.constexpr, ROW: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    i_m, i_d, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lam = tl.exp(tl.load(g_ptr).to(tl.float32))
    o_m = i_m * BM + tl.arange(0, BM)
    o_d = i_d * BD + tl.arange(0, BD)
    m_m, m_d = o_m < M, o_d < D
    m2 = m_m[:, None] & m_d[None, :]
    wmu = tl.load(wmu_ptr + o_m[:, None] * D + o_d[None, :], mask=m2, other=0.)
    if ROW:   # the tile's channels share one group: one reciprocal per cell and step
        wr = tl.load(w_ptr + o_m * H + (i_d * BD) // GS, mask=m_m, other=1.)
    else:
        wf = tl.load(w_ptr + o_m[:, None] * H + o_d[None, :] // GS, mask=m2, other=1.)
    S = tl.zeros([BM, BD], dtype=tl.float32)
    n = tl.zeros([BM], dtype=tl.float32)
    k = tl.zeros([BM], dtype=tl.float32)
    first = i_d == 0
    for t in range(T):
        row = i_b * T + t
        z = tl.load(z_ptr + row * D + o_d, mask=m_d, other=0.).to(tl.float32)
        r = tl.load(r_ptr + row * M + o_m, mask=m_m, other=0.)
        n = lam * n + k
        S = lam * S + k[:, None] * z[None, :]
        if ROW:
            v = (wmu + S) * (1.0 / (wr + n))[:, None]
        else:
            v = (wmu + S) / (wf + n[:, None])
        tl.atomic_add(y_ptr + row * D + o_d, tl.sum(r[:, None] * v, axis=0), mask=m_d)
        tl.store(n_ptr + row * M + o_m, n, mask=m_m & first)
        k = r


@triton.jit
def _bwd_scan_kernel(r_ptr, z_ptr, w_ptr, wmu_ptr, g_ptr, n_ptr, dy_ptr, dr_ptr, dn_ptr, a_ptr, b_ptr, dlam_ptr,
                     T, M, D, H, GS: tl.constexpr, ROW: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    i_m, i_d, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lam = tl.exp(tl.load(g_ptr).to(tl.float32))
    o_m = i_m * BM + tl.arange(0, BM)
    o_d = i_d * BD + tl.arange(0, BD)
    m_m, m_d = o_m < M, o_d < D
    m2 = m_m[:, None] & m_d[None, :]
    wmu = tl.load(wmu_ptr + o_m[:, None] * D + o_d[None, :], mask=m2, other=0.)
    if ROW:
        wr = tl.load(w_ptr + o_m * H + (i_d * BD) // GS, mask=m_m, other=1.)
    else:
        wf = tl.load(w_ptr + o_m[:, None] * H + o_d[None, :] // GS, mask=m2, other=1.)
    S = tl.zeros([BM, BD], dtype=tl.float32)
    Sp = tl.zeros([BM, BD], dtype=tl.float32)      # dS/dlam
    A = tl.zeros([BM, BD], dtype=tl.float32)       # sum_t G        -> d(w mu)
    Bv = tl.zeros([BM, BD], dtype=tl.float32)      # sum_t G v      -> -dw through the denominator
    DL = tl.zeros([BM, BD], dtype=tl.float32)      # sum_t G S'     -> dlam through S
    k = tl.zeros([BM], dtype=tl.float32)
    for t in range(T):
        row = i_b * T + t
        z = tl.load(z_ptr + row * D + o_d, mask=m_d, other=0.).to(tl.float32)
        g = tl.load(dy_ptr + row * D + o_d, mask=m_d, other=0.).to(tl.float32)
        r = tl.load(r_ptr + row * M + o_m, mask=m_m, other=0.)
        n = tl.load(n_ptr + row * M + o_m, mask=m_m, other=0.)
        Sp = lam * Sp + S
        S = lam * S + k[:, None] * z[None, :]
        if ROW:
            inv = (1.0 / (wr + n))[:, None]
        else:
            inv = 1.0 / (wf + n[:, None])
        v = (wmu + S) * inv
        Gm = r[:, None] * g[None, :] * inv
        act = m_m & (r > 0)        # inactive cells: no read, and relu^2 gives their address no gradient
        tl.atomic_add(dr_ptr + row * M + o_m, tl.sum(g[None, :] * v, axis=1), mask=act)
        tl.atomic_add(dn_ptr + row * M + o_m, -tl.sum(Gm * v, axis=1), mask=act)
        A += Gm
        Bv += Gm * v
        DL += Gm * Sp
        k = r
    tl.atomic_add(a_ptr + o_m[:, None] * D + o_d[None, :], A, mask=m2)
    tl.atomic_add(b_ptr + o_m[:, None] * D + o_d[None, :], Bv, mask=m2)
    tl.atomic_add(dlam_ptr, tl.sum(tl.sum(DL, axis=1), axis=0))


@triton.jit
def _bwd_rev_kernel(r_ptr, z_ptr, w_ptr, g_ptr, n_ptr, dy_ptr, dn_ptr, dk_ptr, dz_ptr, dlam_ptr,
                    T, M, D, H, GS: tl.constexpr, ROW: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    i_m, i_d, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lam = tl.exp(tl.load(g_ptr).to(tl.float32))
    o_m = i_m * BM + tl.arange(0, BM)
    o_d = i_d * BD + tl.arange(0, BD)
    m_m, m_d = o_m < M, o_d < D
    m2 = m_m[:, None] & m_d[None, :]
    if ROW:
        wr = tl.load(w_ptr + o_m * H + (i_d * BD) // GS, mask=m_m, other=1.)
    else:
        wf = tl.load(w_ptr + o_m[:, None] * H + o_d[None, :] // GS, mask=m2, other=1.)
    first = i_d == 0               # n's adjoint is the same for every channel tile: one tile adds it
    L = tl.zeros([BM, BD], dtype=tl.float32)
    Ln = tl.zeros([BM], dtype=tl.float32)
    dln = tl.zeros([BM], dtype=tl.float32)
    for tt in range(T):
        t = T - 1 - tt
        row = i_b * T + t
        has_prev = t > 0
        z = tl.load(z_ptr + row * D + o_d, mask=m_d, other=0.).to(tl.float32)
        g = tl.load(dy_ptr + row * D + o_d, mask=m_d, other=0.).to(tl.float32)
        r = tl.load(r_ptr + row * M + o_m, mask=m_m, other=0.)
        n = tl.load(n_ptr + row * M + o_m, mask=m_m, other=0.)
        k = tl.load(r_ptr + (row - 1) * M + o_m, mask=m_m & has_prev, other=0.)
        if ROW:
            inv = (1.0 / (wr + n))[:, None]
        else:
            inv = 1.0 / (wf + n[:, None])
        L = lam * L + r[:, None] * g[None, :] * inv
        dkv = tl.sum(L * z[None, :], axis=1)
        tl.atomic_add(dz_ptr + row * D + o_d, tl.sum(k[:, None] * L, axis=0), mask=m_d)
        dnt = tl.load(dn_ptr + row * M + o_m, mask=m_m & first, other=0.)
        nprev = tl.load(n_ptr + (row - 1) * M + o_m, mask=m_m & first & has_prev, other=0.)
        Ln = lam * Ln + dnt
        dln += Ln * nprev
        tl.atomic_add(dk_ptr + row * M + o_m, dkv + Ln, mask=m_m & (k > 0))   # k = 0: r_{t-1} inactive
    tl.atomic_add(dlam_ptr, tl.sum(dln, axis=0))


def _launch_args(M, D, H, which):
    bm, bd, nw = TILES[which]
    gs = D // H
    return dict(GS=gs, ROW=gs >= bd and gs % bd == 0, BM=bm, BD=bd, num_warps=nw), (triton.cdiv(M, bm), triton.cdiv(D, bd))


class VecWMemory(torch.autograd.Function):
    """y = sum_i r_ti (w_i * mu_i + S_i(t)) / (w_i + n_i(t)) with per-channel w; see the module docstring."""

    @staticmethod
    def forward(ctx, r, z, w, mu_t, g):
        B, T, M = r.shape
        D, H = z.size(-1), w.size(-1)
        assert D % H == 0
        r = r.float().contiguous()
        z = z.contiguous()
        w = w.float().contiguous()
        g1 = g.float().reshape(1)
        wfull = w.repeat_interleave(D // H, dim=1)
        wmu = (wfull * mu_t.float()).contiguous()
        y = torch.zeros(B, T, D, device=r.device, dtype=torch.float32)
        n = torch.empty(B, T, M, device=r.device, dtype=torch.float32)
        kw, (gm, gd) = _launch_args(M, D, H, "fwd")
        _fwd_kernel[(gm, gd, B)](r, z, w, wmu, g1, y, n, T, M, D, H, **kw)
        ctx.save_for_backward(r, z, w, mu_t, g1, n)
        ctx.g_shape = g.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        r, z, w, mu_t, g1, n = ctx.saved_tensors
        B, T, M = r.shape
        D, H = z.size(-1), w.size(-1)
        dy = dy.float().contiguous()
        wfull = w.repeat_interleave(D // H, dim=1)
        mu32 = mu_t.float()
        wmu = (wfull * mu32).contiguous()
        f32 = dict(device=r.device, dtype=torch.float32)
        dr, dn, dk = torch.zeros(B, T, M, **f32), torch.zeros(B, T, M, **f32), torch.zeros(B, T, M, **f32)
        dz = torch.zeros(B, T, D, **f32)
        A, Bv = torch.zeros(M, D, **f32), torch.zeros(M, D, **f32)
        dlam = torch.zeros(2, **f32)
        kw, (gm, gd) = _launch_args(M, D, H, "scan")
        _bwd_scan_kernel[(gm, gd, B)](r, z, w, wmu, g1, n, dy, dr, dn, A, Bv, dlam[0:1], T, M, D, H, **kw)
        kw, (gm, gd) = _launch_args(M, D, H, "rev")
        _bwd_rev_kernel[(gm, gd, B)](r, z, w, g1, n, dy, dn, dk, dz, dlam[1:2], T, M, D, H, **kw)
        dr[:, :-1] += dk[:, 1:]                       # k_t = r_{t-1}; zero where r = 0 (no gradient flows there)
        dw = (A * mu32 - Bv).view(M, H, D // H).sum(-1)
        dmu = A * wfull
        dg = dlam.sum() * g1.exp()                    # lam = exp(g)
        return dr, dz.to(z.dtype), dw, dmu.to(mu_t.dtype), dg.reshape(ctx.g_shape)


def vecw_memory(r, z, w, mu_t, g):
    """r: (B,T,M) read addresses, z: (B,T,D) values, w: (M,H) prior strength, mu_t: (M,D) cell contents, g: log lam."""
    return VecWMemory.apply(r, z, w, mu_t, g)


def reference(r, z, w, mu_t, g):
    """Token-by-token form in any dtype (float64 for tests)."""
    B, T, M = r.shape
    D, H = z.size(-1), w.size(-1)
    lam = g.exp()
    wf = w.repeat_interleave(D // H, dim=1)
    S = r.new_zeros(B, M, D)
    n = r.new_zeros(B, M)
    k = r.new_zeros(B, M)
    ys = []
    for t in range(T):
        n = lam * n + k
        S = lam * S + k[:, :, None] * z[:, t, None, :]
        v = (wf * mu_t + S) / (wf + n[:, :, None])
        ys.append((r[:, t, :, None] * v).sum(1))
        k = r[:, t]
    return torch.stack(ys, 1)


def _forward(self, x):
    h = self.norm(x)
    T = h.size(1)
    u = self.conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
    y = vecw_memory(self.code(u), self.val(h), self._w(), self.mu.weight.t(), -self.log_rate.exp())
    return x + self.dropout(y.type_as(x))


def install(model, groups):
    """groups = H: 0 keeps model.py; otherwise every block gets log_w of shape (M, H), initialised from its own
    scalar log_w, so the installed model computes exactly the same function at step 0."""
    if not groups:
        return
    for layer in model.layers:
        M, D = layer.mu.in_features, layer.mu.out_features
        assert D % groups == 0, (D, groups)
        layer.log_w = nn.Parameter(layer.log_w.detach()[:, None].expand(M, groups).clone())
        layer.forward = types.MethodType(_forward, layer)
