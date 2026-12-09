"""
The fast read of kernel.unified_memory computed in quadratic form instead of chunked linear attention.

    fast = P v,   P = (q k^T) * D,   D_ts = lam^(t-s) for s <= t (0 otherwise)

Exact for one decay per block. Per token the chunked form costs 2 M d (read the M x d state) + 2 M d (update it)
+ C (M + d) multiply-adds whatever the chunk length C; the quadratic form costs T (M + d) / 2 with causal tiles
skipped (T (M + d) without), so it is cheaper while T < 4 M d / (M + d) (1638 at M=2048, d=512). Training uses
T = 1024. The evidence statistics (c, q, and their backward incl. the decay and prior gradients) are the chunked
scans of kernel.py, unchanged; only the four products of the fast read are replaced:
    forward  P = (q k^T) * D, fast = P v
    backward dP = (do v^T) * D, dq = dP k, dk = dP^T q, dv = P^T do

  python research/quad_memory.py          # correctness against kernel.unified_memory and timing at the reference shape
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
import torch  # noqa: E402
import triton  # noqa: E402

import triton.language as tl  # noqa: E402

import kernel  # noqa: E402

_CFG = [triton.Config({"BT": bt, "BK": bk}, num_warps=nw, num_stages=ns)
        for bt in (64, 128) for bk in (32, 64) for nw in (4, 8) for ns in (2, 3)]


@triton.autotune(configs=_CFG, key=["T", "K"])
@triton.jit
def _scores_kernel(a_ptr, b_ptr, p_ptr, g_ptr, T, K, BT: tl.constexpr, BK: tl.constexpr):
    """p[t, s] = lam^(t-s) (a_t . b_s) for s <= t, bf16; tiles above the diagonal are not written (never read)."""
    i, j, bb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if j > i:
        return
    g = tl.load(g_ptr).to(tl.float32)
    oi = i * BT + tl.arange(0, BT)
    oj = j * BT + tl.arange(0, BT)
    ok = tl.arange(0, BK)
    acc = tl.zeros([BT, BT], dtype=tl.float32)
    for k0 in range(0, K, BK):
        mk = (k0 + ok) < K
        a = tl.load(a_ptr + (bb * T + oi[:, None]) * K + k0 + ok[None, :], mask=(oi[:, None] < T) & mk[None, :], other=0.)
        b = tl.load(b_ptr + (bb * T + oj[:, None]) * K + k0 + ok[None, :], mask=(oj[:, None] < T) & mk[None, :], other=0.)
        acc += tl.dot(a, tl.trans(b))
    diff = (oi[:, None] - oj[None, :]).to(tl.float32)
    acc = acc * tl.where(diff >= 0, tl.exp(g * tl.maximum(diff, 0.)), 0.)
    tl.store(p_ptr + (bb * T + oi[:, None]) * T + oj[None, :], acc.to(tl.bfloat16),
             mask=(oi[:, None] < T) & (oj[None, :] < T))


_ACFG = [triton.Config({"BT": bt, "BN": bn}, num_warps=nw, num_stages=ns)
         for bt in (64, 128) for bn in (64, 128) for nw in (4, 8) for ns in (2, 3)]


@triton.autotune(configs=_ACFG, key=["T", "N", "TRANS"])
@triton.jit
def _apply_kernel(p_ptr, x_ptr, o_ptr, T, N, TRANS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    """TRANS=0: o[t] = sum_{s<=t} p[t, s] x[s];  TRANS=1: o[s] = sum_{t>=s} p[t, s] x[t]  (p lower triangular)."""
    i, n, bb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    oi = i * BT + tl.arange(0, BT)
    on = n * BN + tl.arange(0, BN)
    ot = tl.arange(0, BT)
    acc = tl.zeros([BT, BN], dtype=tl.float32)
    nt = tl.cdiv(T, BT)
    if TRANS:
        for jt in range(i, nt):
            oj = jt * BT + ot
            pt = tl.load(p_ptr + (bb * T + oj[None, :]) * T + oi[:, None], mask=(oj[None, :] < T) & (oi[:, None] < T)
                         & (oj[None, :] >= oi[:, None]), other=0.)
            x = tl.load(x_ptr + (bb * T + oj[:, None]) * N + on[None, :], mask=(oj[:, None] < T) & (on[None, :] < N), other=0.)
            acc += tl.dot(pt, x)
    else:
        for jt in range(0, i + 1):
            oj = jt * BT + ot
            pt = tl.load(p_ptr + (bb * T + oi[:, None]) * T + oj[None, :], mask=(oi[:, None] < T) & (oj[None, :] < T)
                         & (oj[None, :] <= oi[:, None]), other=0.)
            x = tl.load(x_ptr + (bb * T + oj[:, None]) * N + on[None, :], mask=(oj[:, None] < T) & (on[None, :] < N), other=0.)
            acc += tl.dot(pt, x)
    tl.store(o_ptr + (bb * T + oi[:, None]) * N + on[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=(oi[:, None] < T) & (on[None, :] < N))


def _scores(a, b, g1):
    B, T, K = a.shape
    p = torch.empty(B, T, T, device=a.device, dtype=torch.bfloat16)
    _scores_kernel[lambda m: (triton.cdiv(T, m["BT"]), triton.cdiv(T, m["BT"]), B)](a, b, p, g1, T, K)
    return p


def _apply(p, x, trans, out_dtype):
    B, T, N = x.shape
    o = torch.empty(B, T, N, device=x.device, dtype=out_dtype)
    _apply_kernel[lambda m: (triton.cdiv(T, m["BT"]), triton.cdiv(N, m["BN"]), B)](p, x, o, T, N, TRANS=trans)
    return o


def decay_matrix(T, g, device):
    t = torch.arange(T, device=device, dtype=torch.float32)
    diff = t[:, None] - t[None, :]
    return torch.where(diff >= 0, torch.exp(g.float() * diff.clamp(min=0)), torch.zeros((), device=device))


class QuadMemory(torch.autograd.Function):

    @staticmethod
    def forward(ctx, r, v, g, w):
        B, T, M = r.shape
        r = r.float().contiguous()
        v16 = v.to(torch.bfloat16).contiguous()
        g1 = g.float().reshape(1)
        q, c = torch.empty_like(r), torch.empty_like(r)
        q16, k16 = torch.empty_like(r, dtype=torch.bfloat16), torch.empty_like(r, dtype=torch.bfloat16)
        kernel._fwd_stats_kernel[(triton.cdiv(M, 64), B)](r, w.float().contiguous(), g1, q, c, q16, k16, T, M,
                                                           triton.cdiv(T, kernel.CHUNK), C=kernel.CHUNK, BM=64)
        D = decay_matrix(T, g1, r.device)
        P = (torch.bmm(q16, k16.transpose(1, 2)).float() * D).to(torch.bfloat16)
        fast = torch.bmm(P, v16).to(v.dtype)
        ctx.save_for_backward(r, v16, g1, w, q, c, q16, k16, P)
        return q, fast

    @staticmethod
    def backward(ctx, dq_out, dfast):
        r, v16, g1, w, q, c, q16, k16, P = ctx.saved_tensors
        B, T, M = r.shape
        do16 = dfast.to(torch.bfloat16).contiguous()
        D = decay_matrix(T, g1, r.device)
        dP = (torch.bmm(do16, v16.transpose(1, 2)).float() * D).to(torch.bfloat16)
        dq = torch.bmm(dP, k16).float()
        dk = torch.bmm(dP.transpose(1, 2), q16).float()
        dv = torch.bmm(P.transpose(1, 2), do16).to(dfast.dtype)
        dr, dkt = torch.empty_like(r), torch.empty_like(r)
        dg = torch.zeros(1, device=r.device, dtype=torch.float32)
        dw = torch.zeros(M, device=r.device, dtype=torch.float32)
        dqo = dq_out.float().contiguous() if dq_out is not None else dq
        kernel._bwd_stats_kernel[(triton.cdiv(M, 32), B)](dq, dqo, q, c, r, w.float().contiguous(), dk, g1, dr, dkt,
                                                           dg, dw, T, M, triton.cdiv(T, kernel.CHUNK),
                                                           HAS_DQO=dq_out is not None, C=kernel.CHUNK, BM=32)
        dr[:, :-1] += dkt[:, 1:]
        return dr, dv, dg.reshape(()), dw


def quad_memory(r, v, g, w):
    return QuadMemory.apply(r, v, g, w)


class QuadMemoryTriton(torch.autograd.Function):
    """The same with Triton products that skip the tiles above the diagonal and keep dq, dk in fp32."""

    @staticmethod
    def forward(ctx, r, v, g, w):
        B, T, M = r.shape
        r = r.float().contiguous()
        v16 = v.to(torch.bfloat16).contiguous()
        g1 = g.float().reshape(1)
        q, c = torch.empty_like(r), torch.empty_like(r)
        q16, k16 = torch.empty_like(r, dtype=torch.bfloat16), torch.empty_like(r, dtype=torch.bfloat16)
        kernel._fwd_stats_kernel[(triton.cdiv(M, 64), B)](r, w.float().contiguous(), g1, q, c, q16, k16, T, M,
                                                           triton.cdiv(T, kernel.CHUNK), C=kernel.CHUNK, BM=64)
        P = _scores(q16, k16, g1)
        fast = _apply(P, v16, False, v.dtype)
        ctx.save_for_backward(r, v16, g1, w, q, c, q16, k16, P)
        return q, fast

    @staticmethod
    def backward(ctx, dq_out, dfast):
        r, v16, g1, w, q, c, q16, k16, P = ctx.saved_tensors
        B, T, M = r.shape
        do16 = dfast.to(torch.bfloat16).contiguous()
        dP = _scores(do16, v16, g1)
        dq = _apply(dP, k16, False, torch.float32)
        dk = _apply(dP, q16, True, torch.float32)
        dv = _apply(P, do16, True, dfast.dtype)
        dr, dkt = torch.empty_like(r), torch.empty_like(r)
        dg = torch.zeros(1, device=r.device, dtype=torch.float32)
        dw = torch.zeros(M, device=r.device, dtype=torch.float32)
        dqo = dq_out.float().contiguous() if dq_out is not None else dq
        kernel._bwd_stats_kernel[(triton.cdiv(M, 32), B)](dq, dqo, q, c, r, w.float().contiguous(), dk, g1, dr, dkt,
                                                           dg, dw, T, M, triton.cdiv(T, kernel.CHUNK),
                                                           HAS_DQO=dq_out is not None, C=kernel.CHUNK, BM=32)
        dr[:, :-1] += dkt[:, 1:]
        return dr, dv, dg.reshape(()), dw


def quad_memory_triton(r, v, g, w):
    return QuadMemoryTriton.apply(r, v, g, w)


def _check_and_time(B=16, T=1024, M=2048, d=512):
    torch.manual_seed(0)
    dev = "cuda"
    s = torch.randn(B, T, M, device=dev) - 1.4          # about 8% of cells addressed, as in trained models
    a = torch.relu(s) ** 2
    r = (a / (0.5 + a.sum(-1, keepdim=True))).requires_grad_()
    v = torch.randn(B, T, d, device=dev, requires_grad=True)
    g = torch.tensor(-1 / 128, device=dev, requires_grad=True)
    w = torch.full((M,), 4.0, device=dev, requires_grad=True)
    cq, cf = torch.randn(B, T, M, device=dev), torch.randn(B, T, d, device=dev)
    res = {}
    def chunked(*a_):
        saved, kernel.FAST_READ = kernel.FAST_READ, "chunked"
        try:
            return kernel.unified_memory(*a_)
        finally:
            kernel.FAST_READ = saved
    for name, fn in (("chunked", chunked), ("quadratic", quad_memory), ("quad-triton", quad_memory_triton)):
        q, fast = fn(r, v, g, w)
        loss = (q * cq).sum() + (fast.float() * cf).sum()
        grads = torch.autograd.grad(loss, (r, v, g, w))
        res[name] = (q.detach(), fast.detach().float(), [x.detach().float() for x in grads])

        def fb():
            q_, f_ = fn(r, v, g, w)
            torch.autograd.backward([q_, f_.float()], [cq, cf])
        for _ in range(3):
            fb()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            fb()
        torch.cuda.synchronize()
        res[name + "_ms"] = (time.time() - t0) / 10 * 1000
    rel = lambda x, y: ((x - y).norm() / y.norm().clamp_min(1e-30)).item()   # noqa: E731
    print(f"B={B} T={T} M={M} d={d}: " + ", ".join(f"{n} {res[n + '_ms']:.2f} ms" for n in ("chunked", "quadratic",
                                                                                         "quad-triton")) + " fwd+bwd")
    b_ = res["chunked"]
    for n in ("quadratic", "quad-triton"):
        a_ = res[n]
        print(f"relative difference {n} vs chunked: fast %.2e, dr %.2e, dv %.2e, dg %.2e, dw %.2e" % (
            rel(a_[1], b_[1]), rel(a_[2][0], b_[2][0]), rel(a_[2][1], b_[2][1]), rel(a_[2][2], b_[2][2]),
            rel(a_[2][3], b_[2][3])))


if __name__ == "__main__":
    _check_and_time(*[int(x) for x in sys.argv[1:]])
