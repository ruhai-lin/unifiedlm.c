"""
GPU recurrent decoding for a batch of sequences, UnifiedLM and llama2.c's Transformer side by side (v1, PyTorch).

UnifiedLM keeps per block and sequence the fast evidence S (M x d), n (M) and the step tau of the last write; a
step writes r_{t-1} (x) v_t into the cells of the previous address's support and reads the current support:

    y = sum_{a: r_a > 0} r_a / (w_a + lam^(t - tau_a) n_a) * (w_a mu_a + lam^(t - tau_a) S_a)

exactly the dense recurrence (model.UnifiedBlock.step), touching only the addressed cells ("sparse"); "dense"
updates every cell every step like the reference. The Transformer keeps a K/V cache and attends with SDPA.

  python research/infer_gpu.py outputs/research/<run>/ckpt_XXXXXX.pt [--check] [--bench]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT)]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def rmsnorm(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class UnifiedDecoder:
    def __init__(self, model, batch, mode="sparse", dtype=torch.float32):
        p = model.params
        self.m, self.B, self.mode, self.dtype = model, batch, mode, dtype
        self.d, self.M, self.L = p.dim, p.hidden_dim, p.n_layers
        dev = model.tok_embeddings.weight.device
        self.blk = []
        for layer in model.layers:
            w = layer._w().detach().float()
            self.blk.append({
                "norm": layer.norm.weight.detach().to(dtype), "conv": layer.conv.weight.detach()[:, 0, :].to(dtype),
                "K": layer.key.weight.detach().to(dtype), "b": layer.key.bias.detach().to(dtype),
                "Wv": layer.val.weight.detach().to(dtype), "w": w,
                "wmu": (layer.mu.weight.detach().float() * w).t().contiguous().to(dtype),   # (M, d) cell-major
                "mu": layer.mu.weight.detach().to(dtype),
                "lam": torch.exp(-layer.log_rate.detach().float().exp()),
                "eps": layer.log_eps.detach().float().clamp(-10, 10).exp()})
        self.E = model.tok_embeddings.weight.detach().to(dtype)
        self.fnorm = model.norm.weight.detach().to(dtype)
        kw = model.layers[0].conv.kernel_size[0] - 1
        B, M, d, L = batch, self.M, self.d, self.L
        self.buf = torch.zeros(L, B, d, kw, device=dev, dtype=dtype)
        self.r_prev = torch.zeros(L, B, M, device=dev, dtype=torch.float32)
        if mode == "sparse":
            self.S = torch.zeros(L, B, M, d, device=dev, dtype=dtype)
            self.n = torch.zeros(L, B, M, device=dev, dtype=torch.float32)
            self.tau = torch.full((L, B, M), -1, device=dev, dtype=torch.int64)
        else:
            self.U = torch.stack([bk["wmu"].t().float().expand(B, d, M).clone() for bk in self.blk])   # (L,B,d,M)
            self.c = torch.stack([bk["w"].expand(B, M).clone() for bk in self.blk])
        self.t = 0

    @torch.no_grad()
    def step(self, tokens):
        x = self.E[tokens]
        for li, bk in enumerate(self.blk):
            h = rmsnorm(x, bk["norm"])
            win = torch.cat([self.buf[li], h[:, :, None]], dim=-1)
            u = (win * bk["conv"]).sum(-1)
            self.buf[li] = win[:, :, 1:]
            a = torch.relu(u @ bk["K"].t() + bk["b"]).float().square()
            r = a / (bk["eps"] + a.sum(-1, keepdim=True))
            v = h @ bk["Wv"].t()
            lam, rp = bk["lam"], self.r_prev[li]
            if self.mode == "dense":
                self.U[li] = lam * self.U[li] + (1 - lam) * bk["wmu"].t().float() + v.float()[:, :, None] * rp[:, None, :]
                self.c[li] = lam * self.c[li] + (1 - lam) * bk["w"] + rp
                y = (self.U[li] @ (r / self.c[li])[:, :, None]).squeeze(-1).to(self.dtype)
            else:
                S, n, tau = self.S[li], self.n[li], self.tau[li]
                bi, ai = torch.nonzero(rp > 0, as_tuple=True)                        # write r_{t-1} (x) v_t
                dk = torch.where(tau[bi, ai] >= 0, lam ** (self.t - tau[bi, ai]).float(), torch.zeros((), device=x.device))
                S[bi, ai] = (dk[:, None] * S[bi, ai].float() + rp[bi, ai, None] * v[bi].float()).to(self.dtype)
                n[bi, ai] = dk * n[bi, ai] + rp[bi, ai]
                tau[bi, ai] = self.t
                bj, aj = torch.nonzero(r > 0, as_tuple=True)                         # read the current support
                dk2 = torch.where(tau[bj, aj] >= 0, lam ** (self.t - tau[bj, aj]).float(), torch.zeros((), device=x.device))
                coef = r[bj, aj] / (bk["w"][aj] + dk2 * n[bj, aj])
                rows = coef[:, None] * (bk["wmu"][aj].float() + dk2[:, None] * S[bj, aj].float())
                y = torch.zeros(self.B, self.d, device=x.device, dtype=torch.float32).index_add_(0, bj, rows).to(self.dtype)
            self.r_prev[li] = r
            x = x + y
        self.t += 1
        return rmsnorm(x, self.fnorm) @ self.E.t()


import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _compact_kernel(r_ptr, idx_ptr, val_ptr, cnt_ptr, M, BM: tl.constexpr):
    """row b: the cells with r > 0, in order, and their count (exact support, no top-A truncation)"""
    b = tl.program_id(0)
    o = tl.arange(0, BM)
    r = tl.load(r_ptr + b * M + o, mask=o < M, other=0.)
    act = r > 0
    pos = tl.cumsum(act.to(tl.int32), axis=0) - 1
    tl.store(idx_ptr + b * M + pos, o, mask=act)
    tl.store(val_ptr + b * M + pos, r, mask=act)
    tl.store(cnt_ptr + b, tl.sum(act.to(tl.int32), axis=0))


@triton.jit
def _scalar_kernel(pidx_ptr, pval_ptr, pcnt_ptr, idx_ptr, val_ptr, cnt_ptr, n_ptr, tau_ptr, w_ptr, t_ptr,
                   dkw_ptr, dkr_ptr, coef_ptr, logl, M, BJ: tl.constexpr):
    """sequence b: the write's decays and n, tau updates for the previous support (cells distinct, so in parallel),
    then the read's decays and coefficients r_a / (w_a + lam^dt n_a) for the current support"""
    b = tl.program_id(0)
    t = tl.load(t_ptr)
    oj = tl.arange(0, BJ)
    pc = tl.load(pcnt_ptr + b)
    for j0 in range(0, pc, BJ):
        mj = j0 + oj < pc
        a = tl.load(pidx_ptr + b * M + j0 + oj, mask=mj, other=0)
        ta = tl.load(tau_ptr + b * M + a, mask=mj, other=-1)
        dk = tl.where(ta >= 0, tl.exp(logl * (t - ta).to(tl.float32)), 0.)
        tl.store(dkw_ptr + b * M + j0 + oj, dk, mask=mj)
        nn = tl.load(n_ptr + b * M + a, mask=mj, other=0.)
        tl.store(n_ptr + b * M + a, dk * nn + tl.load(pval_ptr + b * M + j0 + oj, mask=mj, other=0.), mask=mj)
        tl.store(tau_ptr + b * M + a, t, mask=mj)
    tl.debug_barrier()
    cc = tl.load(cnt_ptr + b)
    for j0 in range(0, cc, BJ):
        mj = j0 + oj < cc
        a = tl.load(idx_ptr + b * M + j0 + oj, mask=mj, other=0)
        ta = tl.load(tau_ptr + b * M + a, mask=mj, other=-1)
        dk = tl.where(ta >= 0, tl.exp(logl * (t - ta).to(tl.float32)), 0.)
        tl.store(dkr_ptr + b * M + j0 + oj, dk, mask=mj)
        den = tl.load(w_ptr + a, mask=mj, other=1.) + dk * tl.load(n_ptr + b * M + a, mask=mj, other=0.)
        tl.store(coef_ptr + b * M + j0 + oj, tl.load(val_ptr + b * M + j0 + oj, mask=mj, other=0.) / den, mask=mj)


@triton.jit
def _rows_kernel(S_ptr, wmu_ptr, v_ptr, y_ptr, pidx_ptr, pval_ptr, pcnt_ptr, idx_ptr, cnt_ptr, dkw_ptr, dkr_ptr,
                 coef_ptr, M, D, BD: tl.constexpr, BJ: tl.constexpr):
    """sequence b, a slice of d: S_a <- lam^dt S_a + r_prev,a v for the previous support (BJ rows at a time), then
    y = sum_a coef_a (w_a mu_a + lam^dt S_a) over the current support"""
    b, ds = tl.program_id(0), tl.program_id(1)
    od = ds * BD + tl.arange(0, BD)
    oj = tl.arange(0, BJ)
    v = tl.load(v_ptr + b * D + od).to(tl.float32)
    pc = tl.load(pcnt_ptr + b)
    for j0 in range(0, pc, BJ):
        mj = j0 + oj < pc
        a = tl.load(pidx_ptr + b * M + j0 + oj, mask=mj, other=0)
        rows = S_ptr + (b * M + a[:, None]).to(tl.int64) * D + od[None, :]
        S = tl.load(rows, mask=mj[:, None], other=0.).to(tl.float32)
        dk = tl.load(dkw_ptr + b * M + j0 + oj, mask=mj, other=0.)
        rv = tl.load(pval_ptr + b * M + j0 + oj, mask=mj, other=0.)
        tl.store(rows, (dk[:, None] * S + rv[:, None] * v[None, :]).to(S_ptr.dtype.element_ty), mask=mj[:, None])
    tl.debug_barrier()
    acc = tl.zeros([BD], dtype=tl.float32)
    cc = tl.load(cnt_ptr + b)
    for j0 in range(0, cc, BJ):
        mj = j0 + oj < cc
        a = tl.load(idx_ptr + b * M + j0 + oj, mask=mj, other=0)
        S = tl.load(S_ptr + (b * M + a[:, None]).to(tl.int64) * D + od[None, :], mask=mj[:, None], other=0.).to(tl.float32)
        mu = tl.load(wmu_ptr + a[:, None].to(tl.int64) * D + od[None, :], mask=mj[:, None], other=0.).to(tl.float32)
        dk = tl.load(dkr_ptr + b * M + j0 + oj, mask=mj, other=0.)
        cf = tl.load(coef_ptr + b * M + j0 + oj, mask=mj, other=0.)
        acc += tl.sum(cf[:, None] * (mu + dk[:, None] * S), axis=0)
    tl.store(y_ptr + b * D + od, acc.to(y_ptr.dtype.element_ty))


@triton.jit
def _write_rows_kernel(S_ptr, v_ptr, pidx_ptr, pval_ptr, pcnt_ptr, dkw_ptr, M, D, BD: tl.constexpr, BJ: tl.constexpr):
    """S_a <- lam^dt S_a + r_prev,a v for rows j0..j0+BJ of sequence b's previous support, one d slice"""
    b, jc, ds = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    j0 = jc * BJ
    pc = tl.load(pcnt_ptr + b)
    if j0 >= pc:
        return
    od = ds * BD + tl.arange(0, BD)
    oj = j0 + tl.arange(0, BJ)
    mj = oj < pc
    a = tl.load(pidx_ptr + b * M + oj, mask=mj, other=0)
    rows = S_ptr + (b * M + a[:, None]).to(tl.int64) * D + od[None, :]
    S = tl.load(rows, mask=mj[:, None], other=0.).to(tl.float32)
    dk = tl.load(dkw_ptr + b * M + oj, mask=mj, other=0.)
    rv = tl.load(pval_ptr + b * M + oj, mask=mj, other=0.)
    v = tl.load(v_ptr + b * D + od).to(tl.float32)
    tl.store(rows, (dk[:, None] * S + rv[:, None] * v[None, :]).to(S_ptr.dtype.element_ty), mask=mj[:, None])


@triton.jit
def _read_rows_kernel(S_ptr, wmu_ptr, y_ptr, idx_ptr, cnt_ptr, dkr_ptr, coef_ptr, M, D, BD: tl.constexpr,
                      BJ: tl.constexpr):
    """y += sum over rows j0..j0+BJ of sequence b's support of coef_a (w_a mu_a + lam^dt S_a), one d slice (fp32 atomics)"""
    b, jc, ds = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    j0 = jc * BJ
    cc = tl.load(cnt_ptr + b)
    if j0 >= cc:
        return
    od = ds * BD + tl.arange(0, BD)
    oj = j0 + tl.arange(0, BJ)
    mj = oj < cc
    a = tl.load(idx_ptr + b * M + oj, mask=mj, other=0)
    S = tl.load(S_ptr + (b * M + a[:, None]).to(tl.int64) * D + od[None, :], mask=mj[:, None], other=0.).to(tl.float32)
    mu = tl.load(wmu_ptr + a[:, None].to(tl.int64) * D + od[None, :], mask=mj[:, None], other=0.).to(tl.float32)
    dk = tl.load(dkr_ptr + b * M + oj, mask=mj, other=0.)
    cf = tl.load(coef_ptr + b * M + oj, mask=mj, other=0.)
    tl.atomic_add(y_ptr + b * D + od, tl.sum(cf[:, None] * (mu + dk[:, None] * S), axis=0))


class FastDecoder:
    """UnifiedLM exact sparse decoding (v2): compact support lists, one scalar and one row kernel per block, no host
    synchronisation, so a whole step can be captured in a CUDA graph (graph=True)."""

    def __init__(self, model, batch, dtype=torch.bfloat16, state_dtype=torch.float32, graph=True, split=True):
        self.ref = UnifiedDecoder(model, 1, "sparse", dtype)   # reuse its weight preparation
        self.blk, self.E, self.fnorm = self.ref.blk, self.ref.E, self.ref.fnorm
        p = model.params
        self.B, self.d, self.M, self.L, self.dtype = batch, p.dim, p.hidden_dim, p.n_layers, dtype
        dev = self.E.device
        B, M, d, L = batch, self.M, self.d, self.L
        kw = model.layers[0].conv.kernel_size[0] - 1
        self.buf = torch.zeros(L, B, d, kw, device=dev, dtype=dtype)
        self.S = torch.zeros(L, B, M, d, device=dev, dtype=state_dtype)
        self.n = torch.zeros(L, B, M, device=dev, dtype=torch.float32)
        self.tau = torch.full((L, B, M), -1, device=dev, dtype=torch.int32)
        self.idx = torch.zeros(L, 2, B, M, device=dev, dtype=torch.int32)    # [prev, cur] support lists
        self.val = torch.zeros(L, 2, B, M, device=dev, dtype=torch.float32)
        self.cnt = torch.zeros(L, 2, B, device=dev, dtype=torch.int32)
        self.dkw = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.dkr = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.coef = torch.zeros(B, M, device=dev, dtype=torch.float32)
        self.y = torch.zeros(B, d, device=dev, dtype=dtype)
        self.y32 = torch.zeros(B, d, device=dev, dtype=torch.float32)
        self.split = split
        self.t = torch.zeros(1, device=dev, dtype=torch.int32)
        self.cur = 0                                                          # which slot of idx/val/cnt is current
        self.tokens = torch.zeros(B, device=dev, dtype=torch.long)
        self.graph, self.g, self.logits = graph, None, None
        self.BM = triton.next_power_of_2(M)
        self.logl = [torch.log(bk["lam"]).item() for bk in self.blk]   # host floats: no sync inside the graph

    def _step(self):
        x = self.E[self.tokens]
        B, M, d = self.B, self.M, self.d
        for li, bk in enumerate(self.blk):
            h = rmsnorm(x, bk["norm"])
            win = torch.cat([self.buf[li], h[:, :, None]], dim=-1)
            u = (win * bk["conv"]).sum(-1)
            self.buf[li].copy_(win[:, :, 1:])
            a = torch.relu(u @ bk["K"].t() + bk["b"]).float().square()
            r = a / (bk["eps"] + a.sum(-1, keepdim=True))
            v = h @ bk["Wv"].t()
            pv, cu = 1 - self.cur, self.cur
            _compact_kernel[(B,)](r, self.idx[li, cu], self.val[li, cu], self.cnt[li, cu], M, BM=self.BM,
                                  num_warps=8)
            _scalar_kernel[(B,)](self.idx[li, pv], self.val[li, pv], self.cnt[li, pv], self.idx[li, cu],
                                 self.val[li, cu], self.cnt[li, cu], self.n[li], self.tau[li], bk["w"], self.t,
                                 self.dkw, self.dkr, self.coef, self.logl[li], M, BJ=256, num_warps=4)
            if self.split:   # many small programs: write rows, then read rows with fp32 atomics into y
                self.y32.zero_()
                _write_rows_kernel[(B, M // 16, d // 128)](self.S[li], v, self.idx[li, pv], self.val[li, pv],
                                                           self.cnt[li, pv], self.dkw, M, d, BD=128, BJ=16)
                _read_rows_kernel[(B, M // 16, d // 128)](self.S[li], bk["wmu"], self.y32, self.idx[li, cu],
                                                          self.cnt[li, cu], self.dkr, self.coef, M, d, BD=128, BJ=16)
                x = x + self.y32.to(self.dtype)
            else:
                _rows_kernel[(B, d // 64)](self.S[li], bk["wmu"], v, self.y, self.idx[li, pv], self.val[li, pv],
                                           self.cnt[li, pv], self.idx[li, cu], self.cnt[li, cu], self.dkw, self.dkr,
                                           self.coef, M, d, BD=64, BJ=32)
                x = x + self.y
        self.t += 1
        return rmsnorm(x, self.fnorm) @ self.E.t()

    def capture(self):
        """warm up (compiles the kernels), capture one graph per parity of `cur`, then reset the state"""
        if not self.graph or self.g is not None:
            return
        for _ in range(2):
            self._step()
            self.cur = 1 - self.cur
        self.g = []
        for _ in range(2):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._step()
            self.g.append((g, out))
            self.cur = 1 - self.cur
        self.reset()

    @torch.no_grad()
    def step(self, tokens):
        self.tokens.copy_(tokens)
        if not self.graph:
            out = self._step()
            self.cur = 1 - self.cur
            return out
        self.capture()
        g, out = self.g[self.cur]
        g.replay()
        self.cur = 1 - self.cur
        return out

    @torch.no_grad()
    def prefill(self, tokens):
        """Process a prompt (B, T0) in parallel with the training kernels and leave the decoding state behind:
        S = sum_s lam^(T0-1-s) k_s v_s^T and n = sum_s lam^(T0-1-s) k_s for every cell (tau = T0 - 1), the conv
        buffer and the support of r_{T0-1}. Returns the logits of the last position."""
        import kernel
        with torch.no_grad():
            self.capture()
        m = self.ref.m
        B, T0 = tokens.shape
        x = m.tok_embeddings(tokens).to(self.dtype)
        t = torch.arange(T0, device=x.device, dtype=torch.float32)
        for li, (layer, bk) in enumerate(zip(m.layers, self.blk)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = layer.norm(x.float())
                u = layer.conv(h.transpose(1, 2))[..., :T0].transpose(1, 2)
                sc = layer.key(u)
                v = layer.val(h)
                w = layer._w()
                qw, fast = kernel.fused_address_memory(sc, v, -layer.log_rate.exp(), w, layer.log_eps.clamp(-10, 10).exp())
                y = layer.mu(qw) + fast
            a = torch.relu(sc.float()).square()
            r = a / (bk["eps"] + a.sum(-1, keepdim=True))
            k = F.pad(r, (0, 0, 1, 0))[:, :-1]
            wt = bk["lam"] ** (T0 - 1 - t)                                     # (T0,)
            kw = k * wt[None, :, None]
            self.n[li] = kw.sum(1)
            self.S[li] = (kw.transpose(1, 2) @ v.float()).to(self.S.dtype)    # (B, M, d)
            self.tau[li] = torch.where(self.n[li] > 0, T0 - 1, -1).to(torch.int32)
            kwid = self.buf.size(-1)
            self.buf[li] = h[:, T0 - kwid:].transpose(1, 2).to(self.buf.dtype)
            pv = self.cur        # after prefill the next step's previous support is r_{T0-1}: store it in slot `cur`,
            _compact_kernel[(B,)](r[:, -1].contiguous(), self.idx[li, pv], self.val[li, pv], self.cnt[li, pv],
                                  self.M, BM=self.BM, num_warps=8)
            x = x + y.to(self.dtype)
        self.cur = 1 - self.cur   # ... and make it the "previous" slot for the first decoding step
        self.t.fill_(T0)
        return rmsnorm(x[:, -1], self.fnorm) @ self.E.t()

    def reset(self):
        self.S.zero_()
        self.n.zero_()
        self.tau.fill_(-1)
        self.cnt.zero_()
        self.buf.zero_()
        self.t.zero_()
        self.cur = 0


class LlamaDecoder:
    def __init__(self, model, batch, max_len, dtype=torch.float32):
        self.m, self.B, self.dtype = model, batch, dtype
        p = model.params
        self.H, self.hd = p.n_heads, p.dim // p.n_heads
        dev = model.tok_embeddings.weight.device
        self.k = torch.zeros(p.n_layers, batch, self.H, max_len, self.hd, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.t = 0
        self.m = model.to(dtype)

    @torch.no_grad()
    def step(self, tokens):
        m, t = self.m, self.t
        x = m.tok_embeddings(tokens)[:, None, :]
        fc, fs = m.freqs_cos[t:t + 1], m.freqs_sin[t:t + 1]
        from llama_model import apply_rotary_emb
        for li, layer in enumerate(m.layers):
            at = layer.attention
            h = layer.attention_norm(x)
            q = at.wq(h).view(self.B, 1, self.H, self.hd)
            k = at.wk(h).view(self.B, 1, self.H, self.hd)
            v = at.wv(h).view(self.B, 1, self.H, self.hd)
            q, k = apply_rotary_emb(q, k, fc, fs)
            self.k[li, :, :, t] = k[:, 0]
            self.v[li, :, :, t] = v[:, 0]
            o = F.scaled_dot_product_attention(q.transpose(1, 2), self.k[li, :, :, :t + 1], self.v[li, :, :, :t + 1])
            x = x + at.wo(o.transpose(1, 2).reshape(self.B, 1, -1))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        self.t += 1
        return m.output(m.norm(x))[:, 0]


class LlamaGraphDecoder:
    """K/V-cache decoding with static shapes (cache of max_len, attention over it with a length mask), captured in a
    CUDA graph, so the Transformer gets the same launch-free treatment as FastDecoder. The step attends over the
    whole cache, so set max_len to the context length being measured."""

    def __init__(self, model, batch, max_len, dtype=torch.bfloat16, start=0):
        from llama_model import apply_rotary_emb
        self.rot = apply_rotary_emb
        self.m = model.to(dtype)
        p = model.params
        self.B, self.H, self.hd, self.T = batch, p.n_heads, p.dim // p.n_heads, max_len
        dev = model.tok_embeddings.weight.device
        self.k = torch.zeros(p.n_layers, batch, self.H, max_len, self.hd, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.pos = torch.full((1,), start, device=dev, dtype=torch.long)
        self.ar = torch.arange(max_len, device=dev)
        self.fc = model.freqs_cos[:max_len].to(dtype) if model.freqs_cos.size(0) >= max_len else None
        if self.fc is None:   # positions beyond the trained context: extend the tables (speed only)
            from llama_model import precompute_freqs_cis
            c, s_ = precompute_freqs_cis(self.hd, max_len)
            self.fc, self.fs = c.to(dev, dtype), s_.to(dev, dtype)
        else:
            self.fs = model.freqs_sin[:max_len].to(dtype)
        self.tokens = torch.zeros(batch, device=dev, dtype=torch.long)
        self.g, self.out = None, None

    def _step(self):
        m, B = self.m, self.B
        x = m.tok_embeddings(self.tokens)[:, None, :]
        fc, fs = self.fc[self.pos], self.fs[self.pos]
        mask = (self.ar <= self.pos)[None, None, None, :]
        for li, layer in enumerate(m.layers):
            at = layer.attention
            h = layer.attention_norm(x)
            q = at.wq(h).view(B, 1, self.H, self.hd)
            k = at.wk(h).view(B, 1, self.H, self.hd)
            v = at.wv(h).view(B, 1, self.H, self.hd)
            q, k = self.rot(q, k, fc, fs)
            self.k[li].index_copy_(2, self.pos, k.transpose(1, 2).to(self.k.dtype))
            self.v[li].index_copy_(2, self.pos, v.transpose(1, 2))
            o = F.scaled_dot_product_attention(q.transpose(1, 2).to(self.k.dtype), self.k[li], self.v[li], attn_mask=mask)
            x = x + at.wo(o.transpose(1, 2).reshape(B, 1, -1))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        self.pos += 1
        return m.output(m.norm(x))[:, 0]

    @torch.no_grad()
    def step(self, tokens):
        self.tokens.copy_(tokens)
        if self.g is None:
            p0 = self.pos.clone()
            for _ in range(2):
                self._step()
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self.out = self._step()
            self.pos.copy_(p0)
        self.g.replay()
        return self.out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--llama", default="", help="llama2.c checkpoint to benchmark alongside")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batches", default="1,8,32,128")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--ctx", default="", help="context lengths for the graph decoders, e.g. 128,1024,4096")
    args = ap.parse_args()
    from eval_windows import load
    model, c = load(args.ckpt)
    model = model.float()
    if args.check:   # the decoders against model.forward_recurrent, FP32
        torch.backends.cuda.matmul.allow_tf32 = False
        from train import val_windows
        rows, _ = val_windows(4, 128, dataset=c.get("dataset", "fineweb"))
        x = rows[:, :-1].cuda()
        ref = model.forward_recurrent(x)   # the dense FP32 recurrence (what run.c computes)
        decs = (("dense v1", lambda: UnifiedDecoder(model, x.size(0), "dense")),
                ("sparse v1", lambda: UnifiedDecoder(model, x.size(0), "sparse")),
                ("sparse v2", lambda: FastDecoder(model, x.size(0), torch.float32, torch.float32, graph=False)),
                ("sparse v2 graph", lambda: FastDecoder(model, x.size(0), torch.float32, torch.float32, graph=True)))
        for name, mk in decs:
            dec = mk()
            out = torch.stack([dec.step(x[:, t]).clone() for t in range(x.size(1))], 1)
            print(f"{name} decode vs forward_recurrent: max |dlogit| {(out - ref).abs().max().item():.2e}, "
                  f"relative {((out - ref).norm() / ref.norm()).item():.2e}")
        dec = FastDecoder(model, x.size(0), torch.float32, torch.float32, graph=True)
        T0 = x.size(1) // 2
        first = dec.prefill(x[:, :T0])
        out = torch.stack([first] + [dec.step(x[:, t]).clone() for t in range(T0, x.size(1) - 1)], 1)
        tgt = ref[:, T0 - 1:-1]
        print(f"prefill {T0} (bf16 training kernels) + graph decode vs forward_recurrent: max |dlogit| "
              f"{(out - tgt).abs().max().item():.2e}, relative {((out - tgt).norm() / tgt.norm()).item():.2e}")
    if args.bench:
        torch.backends.cuda.matmul.allow_tf32 = True
        lm = None
        if args.llama:
            from eval_full import load as load_full
            lm = load_full(args.llama)[0].float()
        from train import val_windows
        text = val_windows(max(int(b) for b in args.batches.split(",")), args.steps + 8,
                           dataset=c.get("dataset", "fineweb"))[0].cuda()   # real text: realistic address supports
        for B in [int(b) for b in args.batches.split(",")]:
            res = []
            for name, mk in (("unified sparse v2 graph", lambda: FastDecoder(model, B, torch.bfloat16)),
                             ("unified sparse v2", lambda: FastDecoder(model, B, torch.bfloat16, graph=False)),
                             ("unified dense v1", lambda: UnifiedDecoder(model, B, "dense", torch.bfloat16)),
                             ("llama kv-cache", (lambda: LlamaDecoder(lm, B, args.steps + 8, torch.bfloat16)) if lm else None)):
                if mk is None or (name == "unified dense" and B > 32):
                    continue
                dec = mk()
                for i in range(4):
                    dec.step(text[:B, i])
                torch.cuda.synchronize()
                t0 = time.time()
                for i in range(args.steps):
                    dec.step(text[:B, 4 + i])
                torch.cuda.synchronize()
                res.append(f"{name} {B * args.steps / (time.time() - t0):,.0f} tok/s")
                if isinstance(dec, FastDecoder):
                    res[-1] += f" ({dec.cnt[:, dec.cur].float().mean().item():.0f} cells read per block)"
                del dec
                torch.cuda.empty_cache()
            print(f"batch {B}, {args.steps} steps: " + ", ".join(res), flush=True)
        for T in [int(t) for t in args.ctx.split(",") if t]:   # graph decoders at a given context position
            for B in [int(b) for b in args.batches.split(",")]:
                res = []
                for name, mk in (("unified sparse", lambda: FastDecoder(model, B, torch.bfloat16)),
                                 ("llama graph", (lambda: LlamaGraphDecoder(lm, B, T + args.steps + 8, torch.bfloat16, T))
                                  if lm else None)):
                    if mk is None:
                        continue
                    try:
                        dec = mk()
                        for i in range(4):
                            dec.step(text[:B, i])
                        torch.cuda.synchronize()
                        t0 = time.time()
                        for i in range(args.steps):
                            dec.step(text[:B, 4 + i])
                        torch.cuda.synchronize()
                        res.append(f"{name} {B * args.steps / (time.time() - t0):,.0f} tok/s")
                        del dec
                    except torch.OutOfMemoryError:
                        res.append(f"{name} OOM")
                    torch.cuda.empty_cache()
                print(f"context {T}, batch {B}: " + ", ".join(res), flush=True)


if __name__ == "__main__":
    main()
