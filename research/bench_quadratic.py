"""Fast read of the memory as a T x T quadratic product with cuBLAS vs the chunked linear-attention kernel.

fast = ((q k^T) * D) v with D_ts = lam^(t-s) (s <= t): two batched GEMMs forward, four backward, an (B,T,T)
matrix instead of per-chunk (M x d) states. Exact for a shared decay (and per group of cells, one product
per group); per-cell decay does not factor this way.
  python research/bench_quadratic.py <M> <B>
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
import torch  # noqa: E402

from kernel import _la  # noqa: E402

M, B, T, d = int(sys.argv[1]), int(sys.argv[2]), 1024, 288
g = torch.tensor([-0.01], device="cuda")
q = (torch.rand(B, T, M, device="cuda") / M).bfloat16().requires_grad_()
k = (torch.rand(B, T, M, device="cuda") / M).bfloat16().requires_grad_()
v = torch.randn(B, T, d, device="cuda").bfloat16().requires_grad_()
t = torch.arange(T, device="cuda")
D = ((t[:, None] >= t[None, :]).float() * torch.exp(g * (t[:, None] - t[None, :]).clamp(min=0))).bfloat16()


def quad():
    return ((q @ k.transpose(1, 2)) * D) @ v


def chunked_fwd_bwd():   # the kernel's four products: forward, dq, dk, dv
    do = torch.randn(B, T, d, device="cuda").bfloat16()
    _la(q.detach(), k.detach(), v.detach(), g)
    _la(do, v.detach(), k.detach(), g, out_dtype=torch.float32)
    _la(v.detach(), do, q.detach(), g, reverse=True, out_dtype=torch.float32)
    _la(k.detach(), q.detach(), do, g, reverse=True)


def timeit(fn, n=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def quad_fb():
    out = quad()
    out.backward(torch.ones_like(out))


print(f"M={M} B={B}: chunked kernel fwd+bwd {timeit(chunked_fwd_bwd):.1f} ms, quadratic cuBLAS fwd+bwd {timeit(quad_fb):.1f} ms")
o1 = quad().float()
o2 = _la(q.detach(), k.detach(), v.detach(), g).float()
print("max rel diff", ((o1 - o2).norm() / o2.norm()).item())
